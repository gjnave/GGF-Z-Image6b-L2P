from __future__ import annotations

import argparse
import os
from pathlib import Path

import gradio as gr

from zimage_runtime import generate_image, model_status, unload_pipeline

ROOT = Path(__file__).resolve().parents[1]

CSS = """
:root {
    --ggf-ink: #14120f;
    --ggf-paper: #fff9ed;
    --ggf-cream: #f4ead7;
    --ggf-red: #d83b2a;
    --ggf-blue: #174c62;
    --ggf-gold: #d99b2b;
    --ggf-line: #d8d0c3;
    --ggf-muted: #665f52;
}
body, .gradio-container {
    background:
        linear-gradient(135deg, rgba(216, 59, 42, 0.07), transparent 34%),
        linear-gradient(315deg, rgba(23, 76, 98, 0.12), transparent 42%),
        #fbf6eb !important;
    color: var(--ggf-ink);
    font-family: "Segoe UI", Arial, sans-serif;
}
.gradio-container {
    max-width: 1260px !important;
}
.brand-hero {
    border: 1px solid rgba(20, 18, 15, 0.12);
    border-radius: 8px;
    padding: 26px 30px;
    background:
        linear-gradient(120deg, rgba(20, 18, 15, 0.94), rgba(23, 76, 98, 0.9)),
        repeating-linear-gradient(90deg, rgba(255,255,255,0.07) 0, rgba(255,255,255,0.07) 1px, transparent 1px, transparent 18px);
    color: #fff8ec;
    box-shadow: 0 18px 44px rgba(20, 18, 15, 0.16);
}
.brand-lockup {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 12px;
}
.brand-badge {
    display: inline-flex;
    width: 44px;
    height: 44px;
    align-items: center;
    justify-content: center;
    border-radius: 8px;
    background: var(--ggf-red);
    color: #fff8ec;
    font-weight: 900;
    box-shadow: inset 0 -4px 0 rgba(0, 0, 0, 0.18);
}
.brand-kicker {
    color: #f5c35d;
    font-weight: 800;
    margin: 0;
}
.brand-hero h1 {
    margin: 0;
    font-size: 40px;
    line-height: 1.02;
    color: #fff8ec !important;
}
.brand-copy {
    max-width: 840px;
    color: #f4ead7;
    font-size: 16px;
    margin: 14px 0 12px;
}
.brand-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 14px;
}
.brand-chip {
    border: 1px solid rgba(255, 248, 236, 0.22);
    border-radius: 999px;
    padding: 6px 10px;
    color: #fff8ec;
    background: rgba(255, 248, 236, 0.08);
    font-size: 13px;
}
.panel {
    border: 1px solid var(--ggf-line);
    border-radius: 8px;
    padding: 16px;
    background: rgba(255, 252, 245, 0.9);
}
.generate-button button, .generate-button, button.primary, .gradio-button.primary {
    background: linear-gradient(180deg, #e24a38, var(--ggf-red)) !important;
    border-color: #b92f22 !important;
    color: #fff8ec !important;
    font-weight: 900 !important;
    box-shadow: 0 12px 22px rgba(216, 59, 42, 0.22) !important;
}
.utility-button button, .utility-button {
    border: 1px solid #cfc3af !important;
    background: #fffaf0 !important;
    color: var(--ggf-ink) !important;
    font-weight: 800 !important;
}
.status-box textarea {
    font-family: Consolas, monospace !important;
    font-size: 12px !important;
}
"""

DEFAULT_PROMPT = (
    "A bright, playful mystery-adventure cartoon scene inside an old mansion. "
    "A curious young detective kneels with a magnifying glass, inspecting softly glowing footprints "
    "across a dusty wooden floor. Cinematic lighting, expressive characters, crisp linework, high detail."
)


def build_app() -> gr.Blocks:
    with gr.Blocks(
        title="GGF Z-Image 6B",
        analytics_enabled=False,
    ) as app:
        gr.HTML(
            "<div class='brand-hero'>"
            "<div class='brand-lockup'><div class='brand-badge'>GGF</div>"
            "<p class='brand-kicker'>GET GOING FAST</p></div>"
            "<h1>Z-Image 6B L2P Studio</h1>"
            "<p class='brand-copy'>Standalone local CUDA image generation for the experimental "
            "no-VAE pixel-space Z-Image 6B / L2P setup. No ComfyUI required after install.</p>"
            "<div class='brand-chips'>"
            "<span class='brand-chip'>CUDA required</span>"
            "<span class='brand-chip'>Local model files</span>"
            "<span class='brand-chip'>Pixel-space output</span>"
            "<span class='brand-chip'>Experimental workflow</span>"
            "</div>"
            "</div>"
        )

        with gr.Row():
            with gr.Column(scale=6):
                with gr.Group(elem_classes=["panel"]):
                    prompt = gr.Textbox(
                        label="Prompt",
                        value=DEFAULT_PROMPT,
                        lines=7,
                        max_lines=14,
                    )
                    negative_prompt = gr.Textbox(
                        label="Negative prompt",
                        value="bad quality, low quality, blurry, artifacts",
                        lines=2,
                    )
                    with gr.Row():
                        width = gr.Slider(256, 1536, value=1024, step=16, label="Width")
                        height = gr.Slider(256, 1536, value=1024, step=16, label="Height")
                    with gr.Row():
                        steps = gr.Slider(1, 60, value=30, step=1, label="Steps")
                        cfg_scale = gr.Slider(0.1, 10.0, value=2.0, step=0.1, label="CFG scale")
                    with gr.Row():
                        seed = gr.Number(value=0, precision=0, label="Seed")
                        randomize_seed = gr.Checkbox(value=True, label="Randomize seed")
                        dtype_name = gr.Dropdown(["bf16", "fp32"], value="bf16", label="Dtype")
                    with gr.Row():
                        generate_btn = gr.Button("Generate", variant="primary", size="lg", elem_classes=["generate-button"])
                        unload_btn = gr.Button("Unload model", elem_classes=["utility-button"])
                        refresh_btn = gr.Button("Refresh status", elem_classes=["utility-button"])

            with gr.Column(scale=5):
                output = gr.Image(label="Output", type="filepath", height=620)
                status = gr.Textbox(label="Status", value=model_status(), lines=9, elem_classes=["status-box"])

        generate_btn.click(
            fn=generate_image,
            inputs=[prompt, negative_prompt, width, height, steps, cfg_scale, seed, randomize_seed, dtype_name],
            outputs=[output, status],
        )
        refresh_btn.click(fn=model_status, inputs=[], outputs=[status])
        unload_btn.click(fn=unload_pipeline, inputs=[], outputs=[status])

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="GGF Z-Image 6B standalone app")
    parser.add_argument("--host", default=os.environ.get("GGF_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("GGF_PORT", "7866")))
    args = parser.parse_args()

    ROOT.joinpath("outputs").mkdir(exist_ok=True)
    build_app().queue(default_concurrency_limit=1).launch(
        server_name=args.host,
        server_port=args.port,
        inbrowser=True,
        theme=gr.themes.Soft(primary_hue="red", neutral_hue="stone"),
        css=CSS,
        footer_links=[],
    )


if __name__ == "__main__":
    main()
