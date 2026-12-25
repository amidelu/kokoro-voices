from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

MODEL_FILENAMES: dict[str, str] = {
    "int8": "kokoro-v1.0.int8.onnx",
    "fp16": "kokoro-v1.0.fp16.onnx",
    "fp32": "kokoro-v1.0.onnx",
}

VOICES_FILENAME = "voices-v1.0.bin"

VOICE_LANG_MAP: dict[str, str] = {
    "a": "en-us",
    "b": "en-gb",
    "e": "es",
    "f": "fr-fr",
    "h": "hi",
    "i": "it",
    "j": "ja",
    "p": "pt-br",
    "z": "cmn",
}

VOICE_LANG_LABELS: dict[str, str] = {
    "a": "American English",
    "b": "British English",
    "e": "Spanish",
    "f": "French",
    "h": "Hindi",
    "i": "Italian",
    "j": "Japanese",
    "p": "Brazilian Portuguese",
    "z": "Mandarin Chinese",
}

OPENAI_VOICE_ALIASES: dict[str, str] = {
    "alloy": "af_alloy",
    "echo": "am_echo",
    "fable": "bm_fable",
    "onyx": "am_onyx",
    "nova": "af_nova",
    "shimmer": "af_sky",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="KOKORO_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    host: str = "127.0.0.1"
    port: int = 8010
    api_key: str = ""

    model_variant: Literal["int8", "fp16", "fp32"] = "int8"
    models_dir: Path = Path("models")

    default_voice: str = "am_michael"
    default_speed: float = 1.0

    intra_threads: int = 2
    inter_threads: int = 1
    max_concurrency: int = 1

    max_chars_per_chunk: int = 400
    chunk_pause_sec: float = 0.08

    @property
    def model_path(self) -> Path:
        return self.models_dir / MODEL_FILENAMES[self.model_variant]

    @property
    def voices_path(self) -> Path:
        return self.models_dir / VOICES_FILENAME


settings = Settings()
