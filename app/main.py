from __future__ import annotations

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from .factcheck import factcheck_stream

load_dotenv()

if not os.getenv("GEMINI_API_KEY"):
    raise RuntimeError("GEMINI_API_KEY saknas — sätt i .env eller export.")

limiter = Limiter(key_func=get_remote_address)
app = FastAPI(title="Vad säger datan?")
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request, "index.html", {})


@app.post("/factcheck")
@limiter.limit("10/hour")
async def factcheck(request: Request):
    body = await request.json()
    quote = (body.get("quote") or "").strip()
    if not quote:
        raise HTTPException(status_code=400, detail="Tomt citat.")
    if len(quote) > 8000:
        raise HTTPException(status_code=400, detail="Citatet är för långt (max 8000 tecken).")

    async def event_stream():
        try:
            async for ev in factcheck_stream(quote):
                payload = json.dumps(ev["data"], ensure_ascii=False)
                yield f"event: {ev['event']}\ndata: {payload}\n\n"
        except Exception as exc:
            payload = json.dumps(str(exc), ensure_ascii=False)
            yield f"event: error\ndata: {payload}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
