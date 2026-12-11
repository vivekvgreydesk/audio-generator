import json
import os
import subprocess
import sys
import traceback
from pathlib import Path


def ensure_runtime_package():
    """Install only the Stable Audio package code, not a second PyTorch."""
    try:
        import stable_audio_3  # noqa: F401
    except ImportError:
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--quiet",
                "--no-cache-dir",
                "--no-deps",
                "git+https://github.com/Stability-AI/stable-audio-3.git",
            ]
        )


ensure_runtime_package()

import gradio as gr
import numpy as np
import spaces
import torch
import torchaudio
from huggingface_hub import snapshot_download

try:
    import flash_attn
    from flash_attn import flash_attn_func  # noqa: F401
except Exception as exc:
    raise RuntimeError(
        "Stable Audio 3 Medium requires a compatible Flash Attention 2 runtime. "
        f"Flash Attention import failed: {exc}"
    ) from exc

print(
    f"Sonic Forge runtime: torch={torch.__version__}, torchaudio={torchaudio.__version__}",
    flush=True,
)
print(f"Flash Attention runtime: {flash_attn.__version__}", flush=True)


MODEL_REPO = "stabilityai/stable-audio-3-medium"
NEGATIVE_DEFAULT = (
    "music, melody, rhythm, singing, speech, human voice, synthetic tones, "
    "electronic artifacts, distortion, clipping, excessive reverb, unrelated sounds"
)


MODEL_DIR = Path(
    snapshot_download(
        repo_id=MODEL_REPO,
        token=os.environ.get("HF_TOKEN"),
    )
)


class StableAudioSpaceModel:
    sample_rate = 44_100

    def __init__(self):
        from stable_audio_3.loading_utils import load_diffusion_cond
        from stable_audio_3.model import StableAudioModel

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
            raise FileNotFoundError("Missing model files: " + ", ".join(missing))

        model_config = json.loads(config_path.read_text())
        for conditioner in model_config["model"]["conditioning"]["configs"]:
            if conditioner.get("type") == "t5gemma":
                conditioner_config = conditioner["config"]
                conditioner_config["repo_id"] = str(MODEL_DIR)
                conditioner_config["subfolder"] = "t5gemma-b-b-ul2"

        diffusion_model = load_diffusion_cond(
            model_config,
            str(checkpoint_path),
            device="cuda",
            model_half=True,
        )
        self.model = StableAudioModel(
            diffusion_model,
            model_config,
            "cuda",
            True,
        )

    def generate(
        self,
        prompt,
        negative_prompt,
        duration,
        steps,
        cfg_scale,
        seed,
        sampler_type,
        duration_padding_sec,
        apg_scale,
        chunked_decode,
    ):
        audio = self.model.generate(
            prompt=prompt.strip(),
            negative_prompt=negative_prompt.strip() or None,
            duration=float(duration),
            steps=int(steps),
            cfg_scale=float(cfg_scale),
            seed=int(seed),
            batch_size=1,
            sampler_type=sampler_type,
            duration_padding_sec=float(duration_padding_sec),
            apg_scale=float(apg_scale),
            chunked_decode=bool(chunked_decode),
        )[0]
        audio = audio.detach().float().cpu().numpy()
        audio = np.asarray(audio)
        if audio.ndim == 3:
            audio = audio[0]
        if audio.ndim == 1:
            audio = audio[None, :]
        audio = np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0)
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak > 1:
            audio = audio / peak
        return self.sample_rate, np.clip(audio.T, -1, 1)


MODEL = StableAudioSpaceModel()


# Stable Audio Medium requests normally finish within one minute. A shorter
# reservation keeps free ZeroGPU requests eligible as the daily quota declines.
@spaces.GPU(duration=60, size="large")
def generate_audio(
    prompt,
    negative_prompt,
    duration,
    steps,
    cfg_scale,
    seed,
    sampler_type,
    duration_padding_sec,
    apg_scale,
    chunked_decode,
):
    if not prompt or len(prompt.strip()) < 3:
        raise gr.Error("Enter a sound prompt first.")
    try:
        return MODEL.generate(
            prompt,
            negative_prompt,
            duration,
            steps,
            cfg_scale,
            seed,
            sampler_type,
            duration_padding_sec,
            apg_scale,
            chunked_decode,
        )
    except Exception as exc:
        traceback.print_exc()
        raise gr.Error(f"Audio generation failed: {type(exc).__name__}: {exc}") from exc


with gr.Blocks(title="Sonic Forge Medium") as demo:
    gr.Markdown("# Sonic Forge Medium\nGenerate audio with Stable Audio 3 Medium.")
    prompt = gr.Textbox(
        label="Sound prompt",
        placeholder="Realistic helicopter rotor blades and low engine hum, isolated recording, no music",
        lines=4,
    )
    negative_prompt = gr.Textbox(
        label="Negative prompt",
        value=NEGATIVE_DEFAULT,
        lines=2,
    )
    with gr.Row():
        duration = gr.Slider(1, 120, value=7, step=1, label="Duration (seconds)")
        steps = gr.Slider(1, 64, value=8, step=1, label="Steps")
        cfg_scale = gr.Slider(0, 20, value=1, step=0.1, label="CFG guidance")
    with gr.Row():
        seed = gr.Number(value=-1, precision=0, label="Seed (-1 = random)")
        sampler_type = gr.Dropdown(
            ["pingpong", "euler", "rk4", "dpmpp"],
            value="pingpong",
            label="Sampler",
        )
        duration_padding_sec = gr.Slider(0, 20, value=6, step=0.5, label="Duration padding")
        apg_scale = gr.Slider(0, 2, value=1, step=0.1, label="APG scale")
    chunked_decode = gr.Checkbox(value=True, label="Chunked decode (lower GPU memory)")
    generate_button = gr.Button("Generate sound", variant="primary")
    output_audio = gr.Audio(label="Generated audio", type="numpy")
    generate_button.click(
        generate_audio,
        inputs=[
            prompt,
            negative_prompt,
            duration,
            steps,
            cfg_scale,
            seed,
            sampler_type,
            duration_padding_sec,
            apg_scale,
            chunked_decode,
        ],
        outputs=output_audio,
    )


demo.launch(show_error=True)
