from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ResponseFormat = Literal["wav", "pcm", "flac", "ogg", "mp3", "opus"]


class SpeechRequest(BaseModel):
    model: str = "kokoro"
    input: str = Field(..., min_length=1, max_length=100_000)
    voice: str = "am_michael"
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    response_format: ResponseFormat = "wav"
    lang: str | None = None


class VoiceInfo(BaseModel):
    id: str
    language: str
    language_name: str
    gender: str


class VoicesResponse(BaseModel):
    voices: list[VoiceInfo]
    aliases: dict[str, str]
    total: int


class HealthResponse(BaseModel):
    status: str
    model_variant: str
    default_voice: str
    voices_count: int
    loaded: bool
