#!/usr/bin/env python3
"""Verify Kokoro TTS locally (direct engine + live HTTP API + auth check)."""

from __future__ import annotations

import io
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import Settings
from app.engine import KokoroTTSEngine

OUT_DIR = ROOT / "test_output"

SAMPLES = [
    (
        "test_am_michael.wav",
        "am_michael",
        0.95,
        "Most people think saving money is about willpower. In reality, your brain is wired to reward spending today over waiting for tomorrow. Once you automate the decision, discipline becomes effortless.",
    ),
    (
        "test_bf_emma.wav",
        "bf_emma",
        1.0,
        "Welcome back. This audio was generated locally using Kokoro ONNX quantized to eight-bit precision, designed to run efficiently on a CPU-only server.",
    ),
    (
        "test_blended.wav",
        "am_michael:0.6+am_adam:0.4",
        0.95,
        "Blending two voice embeddings creates a custom narrator profile without training any new model weights.",
    ),
]


def verify_wav_bytes(data: bytes, label: str) -> tuple[float, int]:
    info = sf.info(io.BytesIO(data))
    assert info.duration > 0.5, f"{label}: duration too short ({info.duration:.2f}s)"
    assert info.samplerate == 24000, f"{label}: unexpected sample rate {info.samplerate}"
    return info.duration, info.samplerate


def run_direct_tests() -> None:
    print("=== Direct Engine Tests ===")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    settings = Settings(models_dir=ROOT / "models")
    t0 = time.perf_counter()
    engine = KokoroTTSEngine(settings)
    print(f"Loaded {settings.model_variant} model with {engine.voices_count} voices in {time.perf_counter() - t0:.2f}s")

    for filename, voice, speed, text in SAMPLES:
        audio_bytes, media_type, duration, elapsed, voice_used = engine.synthesize(
            text=text, voice=voice, speed=speed, response_format="wav"
        )
        out_path = OUT_DIR / filename
        out_path.write_bytes(audio_bytes)
        wav_dur, sr = verify_wav_bytes(audio_bytes, filename)
        rtf = elapsed / wav_dur if wav_dur > 0 else 0.0
        print(
            f"  OK {filename:22s} | voice={voice_used:28s} | {sr}Hz | "
            f"audio={wav_dur:5.2f}s | gen={elapsed:5.2f}s | RTF={rtf:.3f} | {len(audio_bytes)/1024:.0f} KB"
        )


def wait_for_server(url: str, timeout: float = 30.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = httpx.get(url, timeout=2.0)
            if r.status_code == 200 and r.json().get("loaded"):
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"Server did not become ready at {url}")


def run_http_tests() -> None:
    print("\n=== Live HTTP API Tests (with API key auth) ===")
    port = 18010
    api_key = "test-secret-token"
    env = os.environ.copy()
    env.update(
        {
            "KOKORO_API_KEY": api_key,
            "KOKORO_MODELS_DIR": str(ROOT / "models"),
        }
    )

    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    base = f"http://127.0.0.1:{port}"
    try:
        wait_for_server(f"{base}/health")
        health = httpx.get(f"{base}/health", timeout=5.0).json()
        print(f"  OK /health     -> {health}")

        # Auth rejection check
        r_unauth = httpx.get(f"{base}/v1/voices", timeout=5.0)
        assert r_unauth.status_code == 401, f"Expected 401 without token, got {r_unauth.status_code}"
        r_bad = httpx.get(f"{base}/v1/voices", headers={"Authorization": "Bearer wrong"}, timeout=5.0)
        assert r_bad.status_code == 401, f"Expected 401 with bad token, got {r_bad.status_code}"
        print("  OK auth guard  -> rejected missing/invalid Bearer tokens with 401")

        headers = {"Authorization": f"Bearer {api_key}"}

        models = httpx.get(f"{base}/v1/models", headers=headers, timeout=5.0)
        assert models.status_code == 200
        print(f"  OK /v1/models  -> {[m['id'] for m in models.json()['data']]}")

        voices = httpx.get(f"{base}/v1/voices", headers=headers, timeout=5.0)
        assert voices.status_code == 200
        total_voices = voices.json()["total"]
        print(f"  OK /v1/voices  -> {total_voices} voices available")

        speech = httpx.post(
            f"{base}/v1/audio/speech",
            headers=headers,
            json={
                "model": "kokoro",
                "input": "HTTP endpoint verification complete. Ready for deployment.",
                "voice": "am_michael",
                "speed": 1.0,
                "response_format": "wav",
            },
            timeout=60.0,
        )
        assert speech.status_code == 200, f"Speech failed: {speech.status_code} {speech.text}"
        wav_dur, sr = verify_wav_bytes(speech.content, "http_test.wav")
        (OUT_DIR / "test_http_am_michael.wav").write_bytes(speech.content)
        print(
            f"  OK /v1/audio/speech -> {sr}Hz | audio={wav_dur:.2f}s | "
            f"X-RTF={speech.headers.get('x-rtf')} | X-Voice-Used={speech.headers.get('x-voice-used')}"
        )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    run_direct_tests()
    run_http_tests()
    print(f"\nALL TESTS PASSED. Audio files saved in: {OUT_DIR}")
