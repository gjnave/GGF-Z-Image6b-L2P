# GGF Z-Image 6B L2P

![GGF banner](assets/yout.jpg)

[Download the Quick Installer at: https://www.patreon.com/posts/159035976]

Standalone local CUDA app for the experimental no-VAE pixel-space Z-Image 6B / L2P setup.

This app does not require ComfyUI.

## What It Is

This is a standalone Gradio app built around the experimental Z-Image 6B / L2P-style pixel-space pipeline. It runs locally on an NVIDIA GPU with CUDA and saves outputs to the local `outputs\` folder.

## Requirements

- Windows
- NVIDIA GPU with CUDA
- Python 3.10
- Enough disk space for the model files

## Project Layout

```text
app/
  app.py
  zimage_runtime.py
assets/
  yout.jpg
models/
  diffusion_models/
  text_encoders/
outputs/
vendor/
  diffsynth/
```

## Manual Setup

1. Open Command Prompt in the repo root.
2. Create a virtual environment:

```bat
py -3.10 -m venv .venv-cuda
```

3. Activate it:

```bat
.venv-cuda\Scripts\activate
```

4. Upgrade `pip`:

```bat
python -m pip install --upgrade pip
```

5. Install CUDA PyTorch:

```bat
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision torchaudio
```

6. Install the app requirements:

```bat
python -m pip install -r requirements.txt
```

7. Create the model folders if they do not already exist:

```bat
mkdir models\diffusion_models
mkdir models\text_encoders
mkdir models\text_encoders\Z-Image-Turbo-tokenizer\tokenizer
mkdir outputs
```

## Required Model Files

Put these files in these exact locations:

```text
models/
  diffusion_models/
    Z-image-6b-no-VAE.safetensors
  text_encoders/
    qwen_3_4b.safetensors
    Z-Image-Turbo-tokenizer/
      tokenizer/
        merges.txt
        tokenizer.json
        tokenizer_config.json
        vocab.json
```

## Run The App

1. Activate the virtual environment:

```bat
.venv-cuda\Scripts\activate
```

2. Launch the app:

```bat
python app\app.py
```

3. Open your browser to:

```text
http://127.0.0.1:7866
```

## Notes

- CUDA is required.
- First generation will be slower because the model has to load.
- Outputs are saved to `outputs\`.
- This is experimental and unofficial.
