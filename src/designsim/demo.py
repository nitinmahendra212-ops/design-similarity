"""Gradio demo for the design check.

Upload a photo, get the closest catalogue items, detected logos drawn on the
photo, the review level with its reasons, and a Grad-CAM view of the top
match. Launched with ``scripts/demo.py``; the processing lives in
:func:`run_check` so it can be tested without Gradio.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from designsim.check import DesignChecker, Logo
from designsim.explain import explain_matches, resolve_image

LEVEL_TEXT = {
    "high": "High similarity: send for review",
    "medium": "Medium similarity: worth a look",
    "low": "Low similarity",
}


@dataclass
class DemoOutput:
    """Everything the demo shows for one photo; ``summary`` is JSON-friendly."""

    summary: dict[str, Any]
    matches: list[tuple[Image.Image, str]]
    annotated: Image.Image
    explanation: Image.Image | None


def draw_logos(image: Image.Image, logos: Sequence[Logo], color: str = "#e4572e") -> Image.Image:
    """Copy of ``image`` with logo boxes and labels drawn on it."""
    out = image.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    width = max(2, round(min(out.size) / 150))
    for logo in logos:
        x1, y1, x2, y2 = logo.box
        draw.rectangle((x1, y1, x2, y2), outline=color, width=width)
        draw.text((x1 + width, max(0, y1 - 12)), f"{logo.label} {logo.confidence:.2f}", fill=color)
    return out


def side_by_side(left: Image.Image, right: Image.Image, gap: int = 8) -> Image.Image:
    """Paste two images next to each other on a white canvas."""
    h = max(left.height, right.height)
    canvas = Image.new("RGB", (left.width + right.width + gap, h), "white")
    canvas.paste(left, (0, 0))
    canvas.paste(right, (left.width + gap, 0))
    return canvas


def run_check(
    image: Image.Image,
    checker: DesignChecker,
    image_root: str | Path | None = None,
    explain: bool = True,
    method: str = "gradcam",
) -> DemoOutput:
    """Design check for one photo plus thumbnails, logo overlay and an optional Grad-CAM view of the top match."""
    image = image.convert("RGB")
    result = checker.check(image)
    matches = []
    for m in result.matches:
        path = resolve_image(m.path, image_root)
        thumb = Image.open(path).convert("RGB") if path.exists() else Image.new("RGB", (64, 64), "lightgray")
        thumb.thumbnail((256, 256))
        matches.append((thumb, f"{m.item_id}  {m.similarity:.3f}"))
    explanation = None
    if explain and result.matches:
        top = explain_matches(checker, image, image_root, n=1, method=method)
        if top:
            explanation = side_by_side(top[0].query_overlay, top[0].match_overlay)
    summary = {
        "level": result.level,
        "verdict": LEVEL_TEXT[result.level],
        "similarity": result.similarity,
        "needs_review": result.needs_review,
        "reasons": result.reasons,
        "matches": [{"item_id": m.item_id, "similarity": m.similarity} for m in result.matches],
        "logos": [{"label": lg.label, "confidence": lg.confidence, "box": list(lg.box)} for lg in result.logos],
    }
    return DemoOutput(summary, matches, draw_logos(image, result.logos), explanation)


def build_demo(checker: DesignChecker, image_root: str | Path | None = None, method: str = "gradcam") -> Any:
    """Gradio Blocks app around ``run_check``."""
    import gradio as gr

    def predict(image: Image.Image | None, explain: bool) -> tuple[Any, ...]:
        if image is None:
            raise gr.Error("upload a photo first")
        out = run_check(image, checker, image_root, explain=explain, method=method)
        return out.summary, out.matches, out.annotated, out.explanation

    with gr.Blocks(title="Design similarity check") as demo:
        gr.Markdown(
            "## Design similarity check\n"
            "Closest catalogue designs and detected logos for a reference photo. "
            "The result is for a person to review, not an automatic decision."
        )
        with gr.Row():
            with gr.Column(scale=1):
                photo = gr.Image(type="pil", label="Reference photo")
                explain = gr.Checkbox(value=True, label="Explain top match (Grad-CAM)")
                button = gr.Button("Check", variant="primary")
            with gr.Column(scale=1):
                summary = gr.JSON(label="Result")
                annotated = gr.Image(type="pil", label="Detected logos")
        gallery = gr.Gallery(label="Closest designs", columns=5, height="auto")
        heatmap = gr.Image(type="pil", label="What drives the top match (query | match)")
        button.click(predict, inputs=[photo, explain], outputs=[summary, gallery, annotated, heatmap])
    return demo
