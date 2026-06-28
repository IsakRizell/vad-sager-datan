from __future__ import annotations

from typing import Any

from scb_mcp.client import SCBClient

# Gemini function-declaration format: type names in UPPERCASE per OpenAPI 3.0.
TOOLS: list[dict] = [
    {
        "name": "search_tables",
        "description": (
            "Sök bland SCB:s ~5000 tabeller efter fritext. BFS genom katalogträdet, "
            "returnerar tabeller vars id eller text matchar keyword. "
            "Använd när du inte vet exakt vilken tabell du behöver."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "keyword": {"type": "STRING", "description": "Sökord (case-insensitive)"},
                "start_path": {
                    "type": "STRING",
                    "description": "Starta sökningen under specifik nod (t.ex. 'PR/PR0101'). Tom = roten.",
                },
                "max_results": {"type": "INTEGER", "description": "Default 30"},
                "max_depth": {"type": "INTEGER", "description": "Default 6"},
            },
            "required": ["keyword"],
        },
    },
    {
        "name": "navigate",
        "description": (
            "Lista barn-noder i SCB:s katalogträd. path='' ger 22 ämnesområden. "
            "Varje barn är typ 'l' (level, drilla djupare) eller 't' (tabell, queryable). "
            "Drilla genom att appenda barnets id till path."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "path": {"type": "STRING", "description": "T.ex. 'BE/BE0101' eller '' för roten."},
            },
            "required": ["path"],
        },
    },
    {
        "name": "get_table_metadata",
        "description": (
            "Hämta full metadata för en tabell: variabler, valueTexts, värdekoder, tidsdimension. "
            "Anropa ALLTID detta innan query_table — du behöver veta koderna."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "table_id": {
                    "type": "STRING",
                    "description": "Full slash-separerad path, t.ex. 'PR/PR0101/PR0101A/KPI2020M'",
                },
            },
            "required": ["table_id"],
        },
    },
    {
        "name": "query_table",
        "description": (
            "Kör en PxWebApi-query mot en SCB-tabell. query är en lista av "
            "{code, selection}-objekt, ett per variabel. selection.filter: 'item' "
            "(specifika värden), 'all' (alla), 'top' (topp N). Variabler du utelämnar "
            "får default-värden. SCB tar max ~150k celler per query."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "table_id": {"type": "STRING"},
                "query": {
                    "type": "ARRAY",
                    "description": "Lista av variabel-filter, ett per variabel att begränsa.",
                    "items": {
                        "type": "OBJECT",
                        "properties": {
                            "code": {
                                "type": "STRING",
                                "description": "Variabelkod (t.ex. 'Tid', 'Region')",
                            },
                            "selection": {
                                "type": "OBJECT",
                                "properties": {
                                    "filter": {
                                        "type": "STRING",
                                        "description": "'item' (specifika), 'all', eller 'top'",
                                    },
                                    "values": {
                                        "type": "ARRAY",
                                        "items": {"type": "STRING"},
                                        "description": "Lista av värdekoder att inkludera.",
                                    },
                                },
                                "required": ["filter", "values"],
                            },
                        },
                        "required": ["code", "selection"],
                    },
                },
            },
            "required": ["table_id", "query"],
        },
    },
]


class SCBToolRunner:
    def __init__(self) -> None:
        self._client = SCBClient(language="sv")

    async def close(self) -> None:
        await self._client.close()

    async def run(self, name: str, input_data: dict) -> Any:
        if name == "search_tables":
            return await self._search_tables(**input_data)
        if name == "navigate":
            return await self._client.get_node(input_data.get("path", ""))
        if name == "get_table_metadata":
            return await self._client.get_node(input_data["table_id"])
        if name == "query_table":
            body = {"query": input_data["query"], "response": {"format": "json"}}
            return await self._client.query_table(input_data["table_id"], body)
        raise ValueError(f"Okänt verktyg: {name}")

    async def _search_tables(
        self,
        keyword: str,
        start_path: str = "",
        max_results: int = 30,
        max_depth: int = 6,
    ) -> list[dict]:
        needle = keyword.lower()
        results: list[dict] = []
        queue: list[tuple[str, int]] = [(start_path, 0)]
        while queue and len(results) < max_results:
            path, depth = queue.pop(0)
            try:
                children = await self._client.get_node(path)
            except Exception:
                continue
            if not isinstance(children, list):
                continue
            for child in children:
                child_id = child.get("id", "")
                child_path = f"{path}/{child_id}".lstrip("/") if path else child_id
                text = child.get("text", "")
                if child.get("type") == "t":
                    if needle in text.lower() or needle in child_id.lower():
                        results.append({"id": child_id, "path": child_path, "text": text})
                        if len(results) >= max_results:
                            break
                elif child.get("type") == "l" and depth < max_depth:
                    queue.append((child_path, depth + 1))
        return results
