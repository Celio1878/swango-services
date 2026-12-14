"""Local Multi-Pass Analytical Reports (SSE stream, text/documents/graphs only — zero TTS/speech)."""

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from src.models.schemas import AnalyzeStreamRequest
from src.services.agent_research import stream_research_events

router = APIRouter(prefix="/v1/research", tags=["research"])


@router.post("/analyze")
async def analyze_ticker_stream(req: AnalyzeStreamRequest) -> StreamingResponse:
    return StreamingResponse(
        stream_research_events(req),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
