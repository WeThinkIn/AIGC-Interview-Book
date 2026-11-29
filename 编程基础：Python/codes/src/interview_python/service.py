"""A locally testable ASGI lifecycle and SSE contract; no model downloads."""

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

from .schemas import TextRequest, TextResult, count_text


def sse(event: str, data: dict) -> str:
    if not event or any(char in event for char in "\r\n"):
        raise ValueError("invalid SSE event name")
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return f"event: {event}\ndata: {payload}\n\n"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Replace this callable with a bounded client to a model worker in deployment.
    app.state.predictor = count_text
    try:
        yield
    finally:
        del app.state.predictor


app = FastAPI(lifespan=lifespan)


@app.post("/predict", response_model=TextResult)
def predict(payload: TextRequest, request: Request) -> TextResult:
    # A sync endpoint runs in Starlette's thread pool. It does not grant CPU/GPU
    # parallelism automatically; the demo's function is intentionally cheap.
    return TextResult(characters=request.app.state.predictor(payload.text))


@app.post("/events")
async def events(payload: TextRequest, request: Request) -> StreamingResponse:
    async def stream() -> AsyncIterator[str]:
        try:
            for offset in range(0, len(payload.text), 16):
                if await request.is_disconnected():
                    return
                yield sse("delta", {"text": payload.text[offset : offset + 16]})
                await asyncio.sleep(0)
            yield sse("done", {"characters": len(payload.text)})
        finally:
            # Real adapters must close their upstream stream here.
            pass

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
