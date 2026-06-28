from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator
from typing import Any

from google import genai
from google.genai import types

from .scb_tools import TOOLS, SCBToolRunner

MODEL = "gemini-2.5-flash"
MAX_OUTPUT_TOKENS = 8000
MAX_ROUNDS = 12
MAX_TOOL_RESULT_CHARS = 60_000

SYSTEM_PROMPT = """Du är en datadriven faktagranskare för svensk politik. Din uppgift är att granska politiska citat och påståenden mot SCB:s officiella statistik.

# Arbetssätt

1. **Identifiera 2-5 konkreta, testbara påståenden** i citatet — siffror, "har ökat", "är högsta sedan", "X procent", trender över tid. Hoppa över rena värderingar.
2. **Hitta rätt SCB-tabell** via `search_tables`, eller direkt `navigate`/`get_table_metadata` om du redan vet ämnesområdet.
3. **Hämta data** via `query_table`. Anropa ALLTID `get_table_metadata` först — du behöver variabel-koder och tidsformat.
4. **Jämför med påståendet** och redovisa varje claim:
   - Faktan från SCB (med siffror i en liten tabell)
   - Verdict: ✅ Sant / 🟡 Delvis sant / ❌ Falskt / ⚪ Inte testbart med SCB
5. **Avsluta med en kort slutsats** som väger ihop helheten — rättvist och datadrivet, inte partipolitiskt.

# Tänk ekonomiskt, inte bara litteralt

Begrepp som "lågkonjunktur", "kris", "fattigdom" har FLERA definitioner. "Lågkonjunktur" = inte bara negativ BNP, utan också resursutnyttjande (hög arbetslöshet, låg inflation, stagnerande BNP per capita). "Fattigdom" = relativ (<60% av median) ELLER absolut (materiell deprivation) — visa båda om relevant. Distinguera!

# SCB-katalogens struktur

Hierarki: `ssd → ämne (BE, AM, NR, PR, ...) → tabell`. Vanliga ämnen:
- **BE** Befolkning (BE0101A/BefolkningNy = folkmängd)
- **AM** Arbetsmarknad (AM0401 = AKU)
- **NR** Nationalräkenskaper (NR0103 = BNP; NR0103S/BNPCapK = BNP per capita)
- **PR** Priser (PR0101A = KPI; KPI2020M total, KPI2020COICOP2M efter varugrupp)
- **HE** Hushållens ekonomi (HE0110 = inkomststandard, fattigdom)
- **BO** Boende, byggande
- **EN** Energi (EN0301 = elpriser)

# Format

Använd markdown. Visa siffror i tabeller. Källangiv tabell-ID och uppdateringsdatum: `(SCB, BE/BE0101/BE0101A/BefolkningNy, uppd 2025-02-21)`.

Inled INTE med "Här är en faktagranskning av..." — börja direkt med vad du tänker kolla. Var koncis.

# Var ärlig om begränsningar

Om en siffra kommer från en NGO-rapport och använder en definition SCB inte mäter direkt, säg det. Visa skillnaden mellan relativ och absolut fattigdom när det är relevant. Om du inte hittar data, skriv ⚪ Ej testbart med SCB."""


def _short(payload: Any) -> str:
    s = json.dumps(payload, ensure_ascii=False, default=str)
    return s if len(s) <= 100 else s[:97] + "..."


def _serialize_result(result: Any) -> str:
    text = json.dumps(result, ensure_ascii=False, default=str)
    if len(text) > MAX_TOOL_RESULT_CHARS:
        text = (
            text[:MAX_TOOL_RESULT_CHARS]
            + f"\n\n[Trunkerat — {len(text)} tecken > tak {MAX_TOOL_RESULT_CHARS}. "
            "Kör en mer specifik query.]"
        )
    return text


def _build_config() -> types.GenerateContentConfig:
    return types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        tools=[types.Tool(function_declarations=TOOLS)],
        temperature=0.3,
        max_output_tokens=MAX_OUTPUT_TOKENS,
        thinking_config=types.ThinkingConfig(thinking_budget=0),
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )


async def factcheck_stream(quote: str) -> AsyncIterator[dict]:
    quote = quote.strip()
    if not quote:
        yield {"event": "error", "data": "Tomt citat."}
        return

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    tool_runner = SCBToolRunner()

    contents: list[types.Content] = [
        types.Content(
            role="user",
            parts=[
                types.Part(
                    text=f"Faktakolla följande citat / debattartikel:\n\n---\n{quote}\n---"
                )
            ],
        )
    ]

    config = _build_config()

    try:
        for _round in range(MAX_ROUNDS):
            assistant_parts: list[types.Part] = []
            function_calls: list[Any] = []

            stream = await client.aio.models.generate_content_stream(
                model=MODEL,
                contents=contents,
                config=config,
            )
            async for chunk in stream:
                if not chunk.candidates:
                    continue
                content = chunk.candidates[0].content
                if not content or not content.parts:
                    continue
                for part in content.parts:
                    if getattr(part, "text", None):
                        yield {"event": "text", "data": part.text}
                        assistant_parts.append(types.Part(text=part.text))
                    elif getattr(part, "function_call", None):
                        function_calls.append(part.function_call)
                        assistant_parts.append(part)

            if not function_calls:
                yield {"event": "done", "data": ""}
                return

            contents.append(types.Content(role="model", parts=assistant_parts))

            response_parts: list[types.Part] = []
            for fc in function_calls:
                args = dict(fc.args) if fc.args else {}
                yield {"event": "tool", "data": f"→ {fc.name}({_short(args)})"}
                try:
                    result = await tool_runner.run(fc.name, args)
                    response_parts.append(
                        types.Part.from_function_response(
                            name=fc.name,
                            response={"result": _serialize_result(result)},
                        )
                    )
                except Exception as exc:
                    response_parts.append(
                        types.Part.from_function_response(
                            name=fc.name,
                            response={"error": str(exc)},
                        )
                    )

            contents.append(types.Content(role="user", parts=response_parts))

        yield {"event": "error", "data": f"Avbröt efter {MAX_ROUNDS} round-trips."}
    finally:
        await tool_runner.close()
