#!/usr/bin/env python3
"""Download Kokoro v1.0 ONNX model weights and voices binary."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import httpx

BASE_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"

MODEL_FILES = {
    "int8": "kokoro-v1.0.int8.onnx",
    "fp16": "kokoro-v1.0.fp16.onnx",
    "fp32": "kokoro-v1.0.onnx",
}
VOICES_FILE = "voices-v1.0.bin"


def download_file(url: str, dest: Path, force: bool = False) -> None:
    if dest.exists() and dest.stat().st_size > 0 and not force:
        print(f"SKIP {dest.name} (already exists, {dest.stat().st_size / 1_048_576:.1f} MB)")
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")

    print(f"GET  {url}")
    with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        downloaded = 0
        last_pct = -1
        with tmp.open("wb") as fh:
            for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                fh.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = int(downloaded * 100 / total)
                    if pct != last_pct and (pct % 10 == 0 or pct == 100):
                        print(f"     {dest.name}: {pct}% ({downloaded / 1_048_576:.1f}/{total / 1_048_576:.1f} MB)")
                        last_pct = pct

    if tmp.stat().st_size == 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded file is empty: {url}")

    tmp.replace(dest)
    print(f"OK   {dest} ({dest.stat().st_size / 1_048_576:.1f} MB)")


def main() -> None:
    default_variant = os.environ.get("KOKORO_MODEL_VARIANT", "int8").strip().lower()
    if default_variant not in MODEL_FILES:
        default_variant = "int8"

    parser = argparse.ArgumentParser(description="Download Kokoro v1.0 ONNX model and voices.")
    parser.add_argument(
        "--variant",
        choices=sorted(MODEL_FILES.keys()),
        default=default_variant,
        help="Model precision variant (default: int8)",
    )
    parser.add_argument(
        "--dir",
        type=Path,
        default=Path(os.environ.get("KOKORO_MODELS_DIR", "models")),
        help="Destination directory (default: models)",
    )
    parser.add_argument("--force", action="store_true", help="Re-download existing files")
    args = parser.parse_args()

    model_filename = MODEL_FILES[args.variant]
    try:
        download_file(f"{BASE_URL}/{model_filename}", args.dir / model_filename, force=args.force)
        download_file(f"{BASE_URL}/{VOICES_FILE}", args.dir / VOICES_FILE, force=args.force)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
