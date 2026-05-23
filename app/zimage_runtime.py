from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Optional

import torch

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor"
MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"

MODEL_PATH = MODELS / "diffusion_models" / "Z-image-6b-no-VAE.safetensors"
TEXT_ENCODER_PATH = MODELS / "text_encoders" / "qwen_3_4b.safetensors"
TOKENIZER_PATH = MODELS / "text_encoders" / "Z-Image-Turbo-tokenizer" / "tokenizer"

_PIPELINE = None
_PIPELINE_KEY = None


class ModelMissingError(RuntimeError):
    pass


def model_status() -> str:
    rows = [
        ("Model", MODEL_PATH),
        ("Text encoder", TEXT_ENCODER_PATH),
        ("Tokenizer config", TOKENIZER_PATH / "tokenizer_config.json"),
        ("Tokenizer JSON", TOKENIZER_PATH / "tokenizer.json"),
        ("Tokenizer merges", TOKENIZER_PATH / "merges.txt"),
        ("Tokenizer vocab", TOKENIZER_PATH / "vocab.json"),
    ]
    lines = []
    for label, path in rows:
        state = "OK" if path.exists() else "MISSING"
        lines.append(f"{state}: {label} - {path}")
    if torch.cuda.is_available():
        lines.append(f"CUDA: {torch.cuda.get_device_name(0)}")
    else:
        lines.append("CUDA: not available")
    return "\n".join(lines)


def validate_models() -> None:
    missing = []
    for path in [
        MODEL_PATH,
        TEXT_ENCODER_PATH,
        TOKENIZER_PATH / "tokenizer_config.json",
        TOKENIZER_PATH / "tokenizer.json",
        TOKENIZER_PATH / "merges.txt",
        TOKENIZER_PATH / "vocab.json",
    ]:
        if not path.exists():
            missing.append(str(path))
    if missing:
        raise ModelMissingError("Missing required files:\n" + "\n".join(missing))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. This app is intended for NVIDIA CUDA generation.")


def load_pipeline(dtype_name: str = "bf16", reload: bool = False):
    global _PIPELINE, _PIPELINE_KEY

    validate_models()

    import sys

    if str(VENDOR) not in sys.path:
        sys.path.insert(0, str(VENDOR))

    from diffsynth.pipelines.z_image_L2P import ModelConfig, ZImagePipeline

    torch_dtype = torch.bfloat16 if dtype_name == "bf16" else torch.float32
    key = (str(MODEL_PATH), str(TEXT_ENCODER_PATH), str(TOKENIZER_PATH), str(torch_dtype))

    if reload or _PIPELINE is None or _PIPELINE_KEY != key:
        torch.cuda.empty_cache()
        pipe = ZImagePipeline.from_pretrained(
            torch_dtype=torch_dtype,
            device="cuda",
            model_configs=[
                ModelConfig(path=str(MODEL_PATH)),
                ModelConfig(path=str(TEXT_ENCODER_PATH)),
            ],
            tokenizer_config=ModelConfig(path=str(TOKENIZER_PATH)),
        )
        pipe.offload_text_encoder = True
        _PIPELINE = pipe
        _PIPELINE_KEY = key

    return _PIPELINE


def generate_image(
    prompt: str,
    negative_prompt: str,
    width: int,
    height: int,
    steps: int,
    cfg_scale: float,
    seed: int,
    randomize_seed: bool,
    dtype_name: str,
) -> tuple[str, str]:
    if not prompt.strip():
        raise ValueError("Prompt is required.")

    if randomize_seed:
        seed = random.randint(0, 2**31 - 1)

    pipe = load_pipeline(dtype_name=dtype_name)

    started = time.time()
    image = pipe(
        prompt=prompt.strip(),
        negative_prompt=negative_prompt or "",
        cfg_scale=float(cfg_scale),
        height=int(height),
        width=int(width),
        seed=int(seed),
        rand_device="cuda",
        num_inference_steps=int(steps),
    ).convert("RGB")

    OUTPUTS.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_path = OUTPUTS / f"zimage6b-l2p-{stamp}-seed-{seed}.png"
    image.save(out_path)

    elapsed = time.time() - started
    status = f"Saved: {out_path}\nSeed: {seed}\nTime: {elapsed:.1f}s"
    return str(out_path), status


def unload_pipeline() -> str:
    global _PIPELINE, _PIPELINE_KEY
    _PIPELINE = None
    _PIPELINE_KEY = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return "Pipeline unloaded and CUDA cache cleared."
