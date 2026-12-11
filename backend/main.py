"""FastAPI API for the local Stable Audio 3 Small SFX model."""

from __future__ import annotations

import io
import os
import threading
import wave
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field


ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(os.getenv("STABLE_AUDIO_MODEL_PATH", ROOT_DIR / "stable-audio-3-small-sfx"))
MODEL_NAME = "stable-audio-3-small-sfx"
if not MODEL_DIR.is_absolute():
    MODEL_DIR = ROOT_DIR / MODEL_DIR
STEPS = int(os.getenv("STABLE_AUDIO_STEPS", "8"))
CFG_SCALE = float(os.getenv("STABLE_AUDIO_CFG_SCALE", "1.0"))

app = FastAPI(title="Sonic Forge API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:1212",
        "http://127.0.0.1:1212",
        "http://localhost:1213",
        "http://127.0.0.1:1213",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
        "https://vinic-mildred-unsociologically.ngrok-free.dev",
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=3, max_length=1000)
    duration: float = Field(default=7, ge=1, le=120)
    negative_prompt: str | None = Field(default=None, max_length=1000)
    steps: int = Field(default=STEPS, ge=1, le=64)
    cfg_scale: float = Field(default=CFG_SCALE, ge=0, le=20)
    seed: int = Field(default=-1, ge=-1, le=2147483647)
    sampler_type: str = Field(default="pingpong", pattern="^(pingpong|euler|rk4|dpmpp)$")
    chunked_decode: bool = True
    duration_padding_sec: float = Field(default=6, ge=0, le=20)
    apg_scale: float = Field(default=1, ge=0, le=2)


_model = None
_model_device: str | None = None
_model_error: str | None = None
_model_lock = threading.Lock()
_generation_lock = threading.Lock()


def _choose_device(torch):
    requested = os.getenv("STABLE_AUDIO_DEVICE", "auto").strip().lower()
    if requested == "cpu":
        return "cpu"
    if requested not in {"auto", "cuda"}:
        raise ValueError("STABLE_AUDIO_DEVICE must be auto, cpu, or cuda")
    if torch.cuda.is_available():
        if requested == "auto":
            try:
                free_bytes, _ = torch.cuda.mem_get_info()
                if free_bytes < 3 * 1024**3:
                    print("Stable Audio 3: less than 3 GiB VRAM is free; using CPU.")
                    return "cpu"
            except Exception as exc:
                print(f"Stable Audio 3: VRAM check failed ({exc}); using CPU.")
                return "cpu"
        return "cuda"
    return "cpu"


def _load_model():
    global _model, _model_device, _model_error
    if _model is not None:
        return _model

    with _model_lock:
        if _model is not None:
            return _model
        try:
            import torch

            from .stable_audio_runtime import StableAudio3Local

            device = _choose_device(torch)
            _model = StableAudio3Local(device=device)
            _model_device = device
            _model_error = None
            return _model
        except Exception as exc:
            _model_error = f"{type(exc).__name__}: {exc}"
            raise RuntimeError(_model_error) from exc


def _audio_to_float(audio):
    import numpy as np

    if hasattr(audio, "detach"):
        audio = audio.detach().float().cpu().numpy()
    audio = np.asarray(audio)
    if audio.ndim == 3:
        audio = audio[0]
    if audio.ndim == 1:
        audio = audio[None, :]
    audio = audio.astype(np.float32, copy=False)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 1.0:
        audio = audio / peak
    return np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0)


def _fit_duration(audio, duration: float, sample_rate: int):
    import numpy as np

    audio = _audio_to_float(audio)
    target_samples = max(1, round(duration * sample_rate))
    if audio.shape[-1] >= target_samples:
        return audio[:, :target_samples]
    return np.pad(audio, ((0, 0), (0, target_samples - audio.shape[-1])))


def _wav_bytes(audio, sample_rate: int) -> bytes:
    import numpy as np

    audio = np.clip(_audio_to_float(audio), -1, 1)
    pcm = (audio.T * 32767).astype(np.int16)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(pcm.shape[1])
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.tobytes())
    return buffer.getvalue()


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "model_loaded": _model is not None,
        "model": MODEL_NAME,
        "device": _model_device,
        "model_errors": {MODEL_NAME: _model_error} if _model_error else {},
        "model_path": str(MODEL_DIR),
    }


@app.post("/api/generate")
def generate(request: GenerateRequest):
    prompt = request.prompt.strip()
    if len(prompt) < 3:
        raise HTTPException(status_code=422, detail="Prompt must be at least 3 characters.")

    try:
        with _generation_lock:
            model = _load_model()
            audio = model.generate(
                prompt=prompt,
                negative_prompt=request.negative_prompt.strip() if request.negative_prompt else None,
                duration=request.duration,
                steps=request.steps,
                cfg_scale=request.cfg_scale,
                seed=request.seed,
                sampler_type=request.sampler_type,
                chunked_decode=request.chunked_decode,
                duration_padding_sec=request.duration_padding_sec,
                apg_scale=request.apg_scale,
            )
        audio = _fit_duration(audio, request.duration, model.sample_rate)
        return Response(
            content=_wav_bytes(audio, model.sample_rate),
            media_type="audio/wav",
            headers={
                "Content-Disposition": 'attachment; filename="sonic-forge.wav"',
                "X-Audio-Duration": str(request.duration),
                "X-Audio-Sample-Rate": str(model.sample_rate),
            },
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Audio generation failed for {MODEL_NAME}: {type(exc).__name__}: {exc}",
        ) from exc
