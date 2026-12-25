# Kokoro TTS — Standalone OpenAI-Compatible Service

Lightweight, CPU-optimized **Kokoro-82M** text-to-speech HTTP API built with `kokoro-onnx`, FastAPI, and ONNX Runtime. Designed to run comfortably on low-RAM CPU-only VPS servers (e.g., 3 vCPU / 5.7 GiB RAM / 0 swap) and plug into any project via the OpenAI-compatible `POST /v1/audio/speech` endpoint.

## Why `kokoro-onnx` (INT8)

| Metric | `kokoro-onnx` (`int8`) | `kokoro-onnx` (`fp32`) | PyTorch `kokoro` |
|---|---|---|---|
| Model size | ~88 MB (+27 MB voices) | ~326 MB (+27 MB voices) | ~330 MB + ~2 GB torch |
| Typical RAM (RSS) | ~400–800 MB | ~800 MB–1.1 GB | ~1.0–1.5 GB+ |
| CPU speed (AVX2) | Fastest | Medium | Slowest |
| GPU required | No | No | No (recommended) |

---

## Project Structure

```text
kokoro-tts/
├── app/
│   ├── __init__.py
│   ├── config.py              # Pydantic Settings (KOKORO_* env vars) & voice/lang maps
│   ├── engine.py              # ONNX Runtime engine, chunking, voice blending, encoding
│   ├── main.py                # FastAPI app, Bearer auth, semaphore concurrency control
│   └── schemas.py             # Request/response schemas
├── deploy/
│   ├── ecosystem.config.cjs   # PM2 config tuned for 3-vCPU / 0-swap VPS
│   └── nginx.conf.example     # Reverse proxy config (600s timeout for long scripts)
├── models/                    # Downloaded weights (gitignored)
├── scripts/
│   ├── download_models.py     # Idempotent model downloader (int8 / fp16 / fp32)
│   └── test_tts.py            # Direct + live HTTP + auth verification script
├── .env.example
├── .gitignore
├── pyproject.toml
└── README.md
```

---

## Local Installation

Requires **Python 3.10–3.13** (3.12 recommended) and [`uv`](https://docs.astral.sh/uv/). `espeak-ng` is bundled via `espeakng-loader` — no system install required.

```bash
cd kokoro-tts

# 1. Create venv & install package
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e .

# 2. Download models (int8 recommended for CPU VPS)
.venv/bin/python scripts/download_models.py --variant int8

# 3. Copy environment config (optional for local dev)
cp .env.example .env

# 4. Run verification tests (generates WAV files in test_output/)
.venv/bin/python scripts/test_tts.py

# 5. Start the API server
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8010 --workers 1
```

Optional model variants:
```bash
.venv/bin/python scripts/download_models.py --variant fp16   # ~177 MB
.venv/bin/python scripts/download_models.py --variant fp32   # ~326 MB
```

---

## Configuration (`.env`)

All settings use the `KOKORO_` prefix and load automatically from `.env`.

| Variable | Default | VPS Recommendation | Description |
|---|---|---|---|
| `KOKORO_HOST` | `127.0.0.1` | `127.0.0.1` | Bind address (keep local behind Nginx) |
| `KOKORO_PORT` | `8010` | `8010` | HTTP port |
| `KOKORO_API_KEY` | `""` | Strong random token | Bearer token required on `/v1/*` (empty = auth disabled) |
| `KOKORO_MODEL_VARIANT` | `int8` | `int8` | Model precision: `int8`, `fp16`, or `fp32` |
| `KOKORO_MODELS_DIR` | `models` | `models` | Directory containing `.onnx` and `voices-v1.0.bin` |
| `KOKORO_DEFAULT_VOICE` | `am_michael` | `am_michael` | Default voice if omitted |
| `KOKORO_DEFAULT_SPEED` | `1.0` | `0.95` or `1.0` | Default speaking rate (`0.5`–`2.0`) |
| `KOKORO_INTRA_THREADS` | `2` | `2` | ONNX intra-op threads (leaves 1 vCPU free on 3-vCPU VPS) |
| `KOKORO_INTER_THREADS` | `1` | `1` | ONNX inter-op threads |
| `KOKORO_MAX_CONCURRENCY` | `1` | `1` | Max concurrent synthesis jobs (prevents RAM spikes) |
| `KOKORO_MAX_CHARS_PER_CHUNK` | `400` | `400` | Max characters per synthesis chunk (for long scripts) |
| `KOKORO_CHUNK_PAUSE_SEC` | `0.08` | `0.08` | Silence inserted between chunks (seconds) |

Generate a strong API key:
```bash
openssl rand -hex 32
```

---

## API Endpoints & Usage

| Method | Path | Auth | Description |
|---|---|---|---|
| `GET` | `/health` | No | Health, model variant, voice count, loaded state |
| `GET` | `/v1/models` | Bearer* | OpenAI-compatible model list (`kokoro`, `tts-1`, `tts-1-hd`) |
| `GET` | `/v1/voices` | Bearer* | All 54 voices with language/gender metadata & OpenAI aliases |
| `POST` | `/v1/audio/speech` | Bearer* | Synthesize text to `wav`, `pcm`, `flac`, `ogg`, `mp3`, or `opus` |

*\*Auth is enforced when `KOKORO_API_KEY` is non-empty.*

Response headers on `/v1/audio/speech`:
- `X-Audio-Duration`: generated audio length in seconds
- `X-Generation-Seconds`: wall-clock synthesis time in seconds
- `X-RTF`: Real-Time Factor (`gen / audio`; `< 1.0` means faster than real time)
- `X-Voice-Used`: resolved voice ID or normalized blend weights

> **Audio Formats:** `wav`, `flac`, `ogg`, and `pcm` (24 kHz 16-bit mono little-endian) are encoded natively via `soundfile`/`numpy`. `mp3` and `opus` require `ffmpeg` on the server `PATH`.

### `curl`

```bash
curl -X POST "http://127.0.0.1:8010/v1/audio/speech" \
  -H "Authorization: Bearer YOUR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "kokoro",
    "input": "Hello from Kokoro ONNX running on a CPU VPS.",
    "voice": "am_michael",
    "speed": 0.95,
    "response_format": "wav"
  }' \
  --output speech.wav
```

### Python (`requests` / `httpx`)

```python
import httpx

resp = httpx.post(
    "https://tts.yourdomain.com/v1/audio/speech",
    headers={"Authorization": "Bearer YOUR_API_KEY"},
    json={
        "model": "kokoro",
        "input": "Discipline becomes effortless once you automate the decision.",
        "voice": "am_michael:0.6+am_adam:0.4",
        "speed": 0.95,
        "response_format": "wav",
    },
    timeout=300.0,
)
resp.raise_for_status()
with open("narration.wav", "wb") as f:
    f.write(resp.content)
print("Duration:", resp.headers["x-audio-duration"], "RTF:", resp.headers["x-rtf"])
```

### Python (OpenAI SDK — drop-in)

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://tts.yourdomain.com/v1",
    api_key="YOUR_API_KEY",
)

with client.audio.speech.with_streaming_response.create(
    model="kokoro",
    voice="am_michael",  # or OpenAI alias like "onyx", "nova", "fable"
    input="Hooked directly into the OpenAI SDK.",
    response_format="wav",
    speed=0.95,
) as response:
    response.stream_to_file("output.wav")
```

### Hooking Into `mindink-studio` (or Any Other Pipeline)

Add a thin remote engine class using `KOKORO_API_URL` and `KOKORO_API_KEY`:

```python
import os
from pathlib import Path
import requests

class RemoteKokoroEngine:
    name = "kokoro-82m-remote"

    def __init__(self, voice: str = "am_michael", speed: float = 0.95):
        self.base_url = os.environ["KOKORO_API_URL"].rstrip("/")
        self.api_key = os.environ.get("KOKORO_API_KEY", "").strip()
        self.voice = voice
        self.speed = speed

    def synthesize(self, text: str, raw_out: Path) -> None:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        resp = requests.post(
            f"{self.base_url}/v1/audio/speech",
            headers=headers,
            json={
                "model": "kokoro",
                "input": text,
                "voice": self.voice,
                "speed": self.speed,
                "response_format": "wav",
            },
            timeout=600,
        )
        resp.raise_for_status()
        raw_out.write_bytes(resp.content)
```

---

## VPS Deployment (Ubuntu + `uv` + PM2 + Nginx)

```bash
# On VPS (e.g., ssh oxygen)
git clone <your-repo-url> ~/kokoro-tts   # or rsync/scp the folder (excluding .venv, models, test_output)
cd ~/kokoro-tts

uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e .
.venv/bin/python scripts/download_models.py --variant int8

cp .env.example .env
# Edit .env and set KOKORO_API_KEY=<output of openssl rand -hex 32>

# Start with PM2 (matches existing Node/Python PM2 setup)
pm2 start deploy/ecosystem.config.cjs
pm2 save

# Verify
curl http://127.0.0.1:8010/health
```

Reverse proxy with Nginx:
1. Copy `deploy/nginx.conf.example` to `/etc/nginx/sites-available/kokoro-tts` and update `server_name`.
2. Enable it: `sudo ln -s /etc/nginx/sites-available/kokoro-tts /etc/nginx/sites-enabled/`
3. Test & reload: `sudo nginx -t && sudo systemctl reload nginx`
4. Enable HTTPS: `sudo certbot --nginx -d tts.yourdomain.com`

---

## Complete Voice Configuration (`voices-v1.0.bin` — 54 Voices)

### Recommended Voices for Narration Videos

Copy and paste any preset below into your `.env` file to set the default voice and speed:

#### Male Narration (Documentary / Psychology / Money / Essays)

| Preset | Tone & Best Use | `.env` Copy-Paste |
|---|---|---|
| **Calm Documentary** *(US, Best All-Rounder)* | Steady, low-fatigue documentary cadence | `KOKORO_DEFAULT_VOICE=am_michael` / `KOKORO_DEFAULT_SPEED=0.95` |
| **Warm Authority** *(UK)* | Authoritative BBC/documentary feel for history & deep dives | `KOKORO_DEFAULT_VOICE=bm_george` / `KOKORO_DEFAULT_SPEED=0.95` |
| **Deep Dramatic** *(US)* | Heavier presence for dark psychology, thrillers, bold hooks | `KOKORO_DEFAULT_VOICE=am_fenrir` / `KOKORO_DEFAULT_SPEED=0.94` |
| **Expressive Storyteller** *(UK)* | Narrative stories and biopics | `KOKORO_DEFAULT_VOICE=bm_fable` / `KOKORO_DEFAULT_SPEED=0.95` |
| **Crisp Explainer** *(US)* | Classic YouTube essay/explainer tone | `KOKORO_DEFAULT_VOICE=am_adam` / `KOKORO_DEFAULT_SPEED=0.95` |

#### Female Narration (Warm / Editorial / Explainer)

| Preset | Tone & Best Use | `.env` Copy-Paste |
|---|---|---|
| **Flagship Natural** *(US)* | Highest warmth & naturalness; empathy, self-improvement | `KOKORO_DEFAULT_VOICE=af_heart` / `KOKORO_DEFAULT_SPEED=0.95` |
| **Smooth Conversational** *(US)* | Engaging, slightly brighter narrator | `KOKORO_DEFAULT_VOICE=af_bella` / `KOKORO_DEFAULT_SPEED=0.95` |
| **Editorial Documentary** *(UK)* | Clean, composed editorial narration | `KOKORO_DEFAULT_VOICE=bf_emma` / `KOKORO_DEFAULT_SPEED=0.95` |
| **Soft Intimate** *(US)* | Calm, late-night / ASMR-adjacent narration | `KOKORO_DEFAULT_VOICE=af_nicole` / `KOKORO_DEFAULT_SPEED=0.92` |

#### Recommended Blends (Custom Channel Voice)

```dotenv
# Warm Authority (US Male)
KOKORO_DEFAULT_VOICE=am_michael:0.65+am_fenrir:0.35
KOKORO_DEFAULT_SPEED=0.95

# Crisp Documentary (US Male)
KOKORO_DEFAULT_VOICE=am_michael:0.6+am_adam:0.4
KOKORO_DEFAULT_SPEED=0.95

# Refined Storyteller (US/UK Female — pass lang: "en-us" in requests if needed)
KOKORO_DEFAULT_VOICE=af_heart:0.7+bf_emma:0.3
KOKORO_DEFAULT_SPEED=0.95
```

All 54 voices below are verified directly inside `voices-v1.0.bin`. The language code (`lang`) is automatically inferred from the first character of the voice ID, or you can override it explicitly in the request payload.

### Language Prefix Reference

| Prefix | Language Code (`lang`) | Language Name | Count |
|---|---|---|---|
| `a` | `en-us` | American English | 20 |
| `b` | `en-gb` | British English | 8 |
| `e` | `es` | Spanish | 3 |
| `f` | `fr-fr` | French | 1 |
| `h` | `hi` | Hindi | 4 |
| `i` | `it` | Italian | 2 |
| `j` | `ja` | Japanese | 5 |
| `p` | `pt-br` | Brazilian Portuguese | 3 |
| `z` | `cmn` | Mandarin Chinese | 8 |

Gender code is the second character: `f` = female, `m` = male.

### American English (`en-us`) — 20 Voices

- **Female (`af_*`):** `af_alloy`, `af_aoede`, `af_bella`, `af_heart`, `af_jessica`, `af_kore`, `af_nicole`, `af_nova`, `af_river`, `af_sarah`, `af_sky`
- **Male (`am_*`):** `am_adam`, `am_echo`, `am_eric`, `am_fenrir`, `am_liam`, `am_michael`, `am_onyx`, `am_puck`, `am_santa`

### British English (`en-gb`) — 8 Voices

- **Female (`bf_*`):** `bf_alice`, `bf_emma`, `bf_isabella`, `bf_lily`
- **Male (`bm_*`):** `bm_daniel`, `bm_fable`, `bm_george`, `bm_lewis`

### Spanish (`es`) — 3 Voices

- **Female (`ef_*`):** `ef_dora`
- **Male (`em_*`):** `em_alex`, `em_santa`

### French (`fr-fr`) — 1 Voice

- **Female (`ff_*`):** `ff_siwis`

### Hindi (`hi`) — 4 Voices

- **Female (`hf_*`):** `hf_alpha`, `hf_beta`
- **Male (`hm_*`):** `hm_omega`, `hm_psi`

### Italian (`it`) — 2 Voices

- **Female (`if_*`):** `if_sara`
- **Male (`im_*`):** `im_nicola`

### Japanese (`ja`) — 5 Voices

- **Female (`jf_*`):** `jf_alpha`, `jf_gongitsune`, `jf_nezumi`, `jf_tebukuro`
- **Male (`jm_*`):** `jm_kumo`

### Brazilian Portuguese (`pt-br`) — 3 Voices

- **Female (`pf_*`):** `pf_dora`
- **Male (`pm_*`):** `pm_alex`, `pm_santa`

### Mandarin Chinese (`cmn`) — 8 Voices

- **Female (`zf_*`):** `zf_xiaobei`, `zf_xiaoni`, `zf_xiaoxiao`, `zf_xiaoyi`
- **Male (`zm_*`):** `zm_yunjian`, `zm_yunxi`, `zm_yunxia`, `zm_yunyang`

### OpenAI Voice Alias Mapping

For drop-in OpenAI SDK compatibility, these standard aliases are mapped automatically:

| OpenAI Alias | Kokoro Voice |
|---|---|
| `alloy` | `af_alloy` |
| `echo` | `am_echo` |
| `fable` | `bm_fable` |
| `onyx` | `am_onyx` |
| `nova` | `af_nova` |
| `shimmer` | `af_sky` |

### Voice Blending Syntax

Combine two or more voices dynamically by passing `+` separated IDs with optional weights (automatically normalized):

- Equal 50/50 blend: `"voice": "am_michael+am_adam"`
- Weighted 60/40 blend: `"voice": "af_bella:0.6+af_sarah:0.4"`
- Cross-accent blend: `"voice": "am_michael:0.7+bm_george:0.3"` (set `"lang": "en-us"` or `"en-gb"` as desired)
