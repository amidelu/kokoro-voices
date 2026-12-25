from __future__ import annotations

import inspect
import io
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
from kokoro_onnx import Kokoro

from app.config import (
    OPENAI_VOICE_ALIASES,
    VOICE_LANG_LABELS,
    VOICE_LANG_MAP,
    Settings,
)
from app.schemas import VoiceInfo

SAMPLE_RATE = 24_000

MEDIA_TYPES: dict[str, str] = {
    "wav": "audio/wav",
    "pcm": "audio/pcm",
    "flac": "audio/flac",
    "ogg": "audio/ogg",
    "mp3": "audio/mpeg",
    "opus": "audio/ogg; codecs=opus",
}

_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n+")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def split_text(text: str, max_chars: int = 400) -> list[str]:
    """Split text into synthesis-friendly chunks on paragraph/sentence boundaries."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    chunks: list[str] = []
    for paragraph in _PARAGRAPH_SPLIT.split(cleaned):
        para = paragraph.strip()
        if not para:
            continue
        if len(para) <= max_chars:
            chunks.append(para)
            continue

        current = ""
        for sentence in _SENTENCE_SPLIT.split(para):
            sent = sentence.strip()
            if not sent:
                continue
            if len(sent) > max_chars:
                if current:
                    chunks.append(current)
                    current = ""
                chunks.extend(_split_long_sentence(sent, max_chars))
                continue
            candidate = f"{current} {sent}".strip() if current else sent
            if len(candidate) <= max_chars:
                current = candidate
            else:
                chunks.append(current)
                current = sent
        if current:
            chunks.append(current)

    return chunks


def _split_long_sentence(sentence: str, max_chars: int) -> list[str]:
    parts: list[str] = []
    current = ""
    for word in sentence.split():
        if len(word) > max_chars:
            if current:
                parts.append(current)
                current = ""
            parts.extend(word[i : i + max_chars] for i in range(0, len(word), max_chars))
            continue
        candidate = f"{current} {word}".strip() if current else word
        if len(candidate) <= max_chars:
            current = candidate
        else:
            parts.append(current)
            current = word
    if current:
        parts.append(current)
    return parts


class KokoroTTSEngine:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model_path: Path = settings.model_path
        self.voices_path: Path = settings.voices_path

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model file not found: {self.model_path}. "
                f"Run: python scripts/download_models.py --variant {settings.model_variant}"
            )
        if not self.voices_path.exists():
            raise FileNotFoundError(
                f"Voices file not found: {self.voices_path}. "
                f"Run: python scripts/download_models.py --variant {settings.model_variant}"
            )

        self._kokoro = self._load_model()
        self._voices: set[str] = set(self._kokoro.get_voices())

    def _load_model(self) -> Kokoro:
        from_session = getattr(Kokoro, "from_session", None)
        if callable(from_session):
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = max(1, self.settings.intra_threads)
            opts.inter_op_num_threads = max(1, self.settings.inter_threads)
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            session = ort.InferenceSession(
                str(self.model_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            sig = inspect.signature(from_session)
            if len(sig.parameters) >= 2:
                return from_session(session, str(self.voices_path))
        return Kokoro(str(self.model_path), str(self.voices_path))

    @property
    def voices_count(self) -> int:
        return len(self._voices)

    def list_voices(self) -> list[VoiceInfo]:
        items: list[VoiceInfo] = []
        for vid in sorted(self._voices):
            prefix = vid[0] if vid else ""
            gender_code = vid[1] if len(vid) > 1 else ""
            gender = "female" if gender_code == "f" else "male" if gender_code == "m" else "unknown"
            items.append(
                VoiceInfo(
                    id=vid,
                    language=VOICE_LANG_MAP.get(prefix, "en-us"),
                    language_name=VOICE_LANG_LABELS.get(prefix, "Unknown"),
                    gender=gender,
                )
            )
        return items

    def _parse_voice_spec(self, voice_spec: str) -> tuple[str | np.ndarray, str, str]:
        raw = (voice_spec or self.settings.default_voice).strip()
        if raw in OPENAI_VOICE_ALIASES:
            mapped = OPENAI_VOICE_ALIASES[raw]
            return mapped, mapped, mapped

        if "+" not in raw:
            if raw not in self._voices:
                raise ValueError(f"Unknown voice '{raw}'. Use GET /v1/voices for supported voices.")
            return raw, raw, raw

        components: list[tuple[str, float]] = []
        for token in raw.split("+"):
            part = token.strip()
            if not part:
                continue
            if ":" in part:
                name, weight_str = part.split(":", 1)
                name = OPENAI_VOICE_ALIASES.get(name.strip(), name.strip())
                try:
                    weight = float(weight_str.strip())
                except ValueError as exc:
                    raise ValueError(f"Invalid voice weight in '{part}'") from exc
                if weight <= 0:
                    raise ValueError(f"Voice weight must be > 0 in '{part}'")
            else:
                name = OPENAI_VOICE_ALIASES.get(part, part)
                weight = 1.0
            if name not in self._voices:
                raise ValueError(f"Unknown voice '{name}' in blend '{raw}'")
            components.append((name, weight))

        if not components:
            raise ValueError(f"Invalid voice specification '{raw}'")
        if len(components) == 1:
            name = components[0][0]
            return name, name, name

        total_weight = sum(w for _, w in components)
        blended: np.ndarray | None = None
        for name, weight in components:
            style = np.asarray(self._kokoro.get_voice_style(name), dtype=np.float32) * (weight / total_weight)
            blended = style if blended is None else blended + style

        assert blended is not None
        normalized_label = "+".join(f"{n}:{w / total_weight:.2f}" for n, w in components)
        return blended, components[0][0], normalized_label

    @staticmethod
    def infer_lang(voice_id: str) -> str:
        prefix = voice_id[0] if voice_id else "a"
        return VOICE_LANG_MAP.get(prefix, "en-us")

    def synthesize(
        self,
        text: str,
        voice: str | None = None,
        speed: float | None = None,
        lang: str | None = None,
        response_format: str = "wav",
    ) -> tuple[bytes, str, float, float, str]:
        if response_format not in MEDIA_TYPES:
            raise ValueError(f"Unsupported response_format '{response_format}'.")

        voice_arg, primary_voice_id, voice_label = self._parse_voice_spec(voice or self.settings.default_voice)
        use_speed = self.settings.default_speed if speed is None else float(speed)
        use_lang = lang or self.infer_lang(primary_voice_id)
        chunks = split_text(text, max_chars=self.settings.max_chars_per_chunk)
        if not chunks:
            raise ValueError("Input text is empty after trimming whitespace.")

        t0 = time.perf_counter()
        segments: list[np.ndarray] = []
        sample_rate = SAMPLE_RATE
        pause = (
            np.zeros(int(SAMPLE_RATE * self.settings.chunk_pause_sec), dtype=np.float32)
            if self.settings.chunk_pause_sec > 0
            else None
        )

        for idx, chunk in enumerate(chunks):
            samples, sr = self._kokoro.create(chunk, voice=voice_arg, speed=use_speed, lang=use_lang)
            sample_rate = sr
            arr = np.asarray(samples, dtype=np.float32)
            if arr.size > 0:
                segments.append(arr)
                if pause is not None and idx < len(chunks) - 1:
                    if pause.size != int(sample_rate * self.settings.chunk_pause_sec):
                        pause = np.zeros(int(sample_rate * self.settings.chunk_pause_sec), dtype=np.float32)
                    segments.append(pause)

        if not segments:
            raise RuntimeError("Kokoro returned empty audio.")

        combined = np.concatenate(segments)
        elapsed = time.perf_counter() - t0
        duration = float(combined.size) / float(sample_rate)
        audio_bytes = self._encode(combined, sample_rate, response_format)
        return audio_bytes, MEDIA_TYPES[response_format], duration, elapsed, voice_label

    @staticmethod
    def _encode(samples: np.ndarray, sample_rate: int, fmt: str) -> bytes:
        if fmt == "pcm":
            pcm16 = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
            return pcm16.tobytes()

        if fmt in {"wav", "flac", "ogg"}:
            buf = io.BytesIO()
            subtype = "PCM_16" if fmt == "wav" else None
            sf.write(buf, samples, sample_rate, format=fmt.upper(), subtype=subtype)
            return buf.getvalue()

        # mp3 / opus require ffmpeg
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise ValueError(
                f"Format '{fmt}' requires ffmpeg on the server PATH. "
                "Request 'wav', 'flac', 'ogg', or 'pcm', or install ffmpeg."
            )

        wav_buf = io.BytesIO()
        sf.write(wav_buf, samples, sample_rate, format="WAV", subtype="PCM_16")
        cmd = [ffmpeg, "-loglevel", "error", "-i", "pipe:0"]
        if fmt == "mp3":
            cmd.extend(["-codec:a", "libmp3lame", "-b:a", "128k", "-f", "mp3", "pipe:1"])
        else:
            cmd.extend(["-codec:a", "libopus", "-b:a", "64k", "-f", "ogg", "pipe:1"])

        proc = subprocess.run(cmd, input=wav_buf.getvalue(), capture_output=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg encoding failed for '{fmt}': {proc.stderr.decode(errors='ignore').strip()}")
        return proc.stdout
