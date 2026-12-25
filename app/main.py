from __future__ import annotations

import asyncio
import secrets
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Response, status

from app.config import OPENAI_VOICE_ALIASES, settings
from app.engine import KokoroTTSEngine
from app.schemas import HealthResponse, SpeechRequest, VoicesResponse

_engine: KokoroTTSEngine | None = None
_semaphore: asyncio.Semaphore = asyncio.Semaphore(max(1, settings.max_concurrency))


@asynccontextmanager
async def lifespan(_: FastAPI):
    global _engine, _semaphore
    _semaphore = asyncio.Semaphore(max(1, settings.max_concurrency))
    _engine = KokoroTTSEngine(settings)
    yield
    _engine = None


app = FastAPI(
    title="Kokoro TTS API",
    version="1.0.0",
    description="OpenAI-compatible Kokoro-82M ONNX TTS service",
    lifespan=lifespan,
)


def verify_api_key(authorization: str | None = Header(default=None)) -> None:
    expected = settings.api_key.strip()
    if not expected:
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid Authorization Bearer header.",
        )
    provided = authorization.removeprefix("Bearer ").strip()
    if not secrets.compare_digest(provided, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key.",
        )


def get_engine() -> KokoroTTSEngine:
    if _engine is None:
        raise HTTPException(status_code=503, detail="TTS engine is not loaded yet.")
    return _engine


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    loaded = _engine is not None
    return HealthResponse(
        status="ok" if loaded else "starting",
        model_variant=settings.model_variant,
        default_voice=settings.default_voice,
        voices_count=_engine.voices_count if _engine else 0,
        loaded=loaded,
    )


@app.get("/v1/models", dependencies=[Depends(verify_api_key)])
async def list_models() -> dict:
    return {
        "object": "list",
        "data": [
            {"id": "kokoro", "object": "model", "owned_by": "local"},
            {"id": "tts-1", "object": "model", "owned_by": "local"},
            {"id": "tts-1-hd", "object": "model", "owned_by": "local"},
        ],
    }


@app.get("/v1/voices", response_model=VoicesResponse, dependencies=[Depends(verify_api_key)])
async def list_voices(engine: KokoroTTSEngine = Depends(get_engine)) -> VoicesResponse:
    voices = engine.list_voices()
    return VoicesResponse(voices=voices, aliases=OPENAI_VOICE_ALIASES, total=len(voices))


@app.post("/v1/audio/speech", dependencies=[Depends(verify_api_key)])
async def create_speech(
    req: SpeechRequest,
    engine: KokoroTTSEngine = Depends(get_engine),
) -> Response:
    try:
        async with _semaphore:
            audio_bytes, media_type, duration, elapsed, voice_used = await asyncio.to_thread(
                engine.synthesize,
                req.input,
                req.voice,
                req.speed,
                req.lang,
                req.response_format,
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    rtf = elapsed / duration if duration > 0 else 0.0
    headers = {
        "X-Audio-Duration": f"{duration:.3f}",
        "X-Generation-Seconds": f"{elapsed:.3f}",
        "X-RTF": f"{rtf:.3f}",
        "X-Voice-Used": voice_used,
        "Content-Disposition": f'inline; filename="speech.{req.response_format}"',
    }
    return Response(content=audio_bytes, media_type=media_type, headers=headers)
