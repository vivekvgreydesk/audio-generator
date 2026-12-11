"""Local Stable Audio 3 Small SFX runtime."""

from __future__ import annotations

import json
import os
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(os.getenv("STABLE_AUDIO_MODEL_PATH", ROOT_DIR / "stable-audio-3-small-sfx"))
if not MODEL_DIR.is_absolute():
    MODEL_DIR = ROOT_DIR / MODEL_DIR


class StableAudio3Local:
    sample_rate = 44_100

    def __init__(self, device: str):
        from stable_audio_3.model import StableAudioModel
        from stable_audio_3.loading_utils import load_diffusion_cond

        config_path = MODEL_DIR / "model_config.json"
        checkpoint_path = MODEL_DIR / "model.safetensors"
        text_model_dir = MODEL_DIR / "t5gemma-b-b-ul2"
        required = [
            config_path,
            checkpoint_path,
            text_model_dir / "config.json",
            text_model_dir / "tokenizer.json",
            text_model_dir / "tokenizer_config.json",
            text_model_dir / "model.safetensors",
        ]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError(
                "Stable Audio 3 local files are missing: " + ", ".join(missing)
            )

        model_config = json.loads(config_path.read_text())
        for conditioner in model_config["model"]["conditioning"]["configs"]:
            if conditioner.get("type") == "t5gemma":
                conditioner_config = conditioner["config"]
                conditioner_config["repo_id"] = str(MODEL_DIR)
                conditioner_config["subfolder"] = "t5gemma-b-b-ul2"

        use_half = device == "cuda"
        diffusion_model = load_diffusion_cond(
            model_config,
            str(checkpoint_path),
            device=device,
            model_half=use_half,
        )
        self.model = StableAudioModel(
            diffusion_model,
            model_config,
            device,
            use_half,
        )
        self.device = device

    def generate(
        self,
        prompt: str,
        duration: float,
        steps: int = 8,
        cfg_scale: float = 1.0,
        negative_prompt: str | None = None,
        seed: int = -1,
        sampler_type: str = "pingpong",
        chunked_decode: bool = True,
        duration_padding_sec: float = 6.0,
        apg_scale: float = 1.0,
    ):
        return self.model.generate(
            prompt=prompt,
            negative_prompt=negative_prompt,
            duration=duration,
            steps=steps,
            cfg_scale=cfg_scale,
            seed=seed,
            batch_size=1,
            sampler_type=sampler_type,
            chunked_decode=chunked_decode,
            duration_padding_sec=duration_padding_sec,
            apg_scale=apg_scale,
        )[0]
