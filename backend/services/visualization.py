from __future__ import annotations

import base64
import io
from typing import Iterable

from PIL import Image, ImageDraw, ImageFont

from backend.services.box_ops import RawDetection


def render_detections(image: Image.Image, detections: Iterable[RawDetection]) -> str:
    canvas = image.copy().convert("RGB")
    draw = ImageDraw.Draw(canvas, "RGBA")
    font = ImageFont.load_default()
    palette = [
        (255, 64, 64, 255),
        (0, 170, 255, 255),
        (255, 170, 0, 255),
    ]

    for index, detection in enumerate(detections, start=1):
        x1, y1, x2, y2 = detection.bbox
        color = palette[(index - 1) % len(palette)]
        fill_color = (color[0], color[1], color[2], 52)
        label_text = f"No.{index} {detection.label} {detection.score:.2f}"

        draw.rectangle((x1, y1, x2, y2), outline=color, width=6)
        draw.rectangle((x1, y1, x2, y2), fill=fill_color)

        text_bbox = draw.textbbox((0, 0), label_text, font=font)
        text_width = text_bbox[2] - text_bbox[0]
        text_height = text_bbox[3] - text_bbox[1]
        label_left = max(0, x1)
        label_top = max(0, y1 - text_height - 12)
        label_right = min(canvas.width, label_left + text_width + 14)
        label_bottom = label_top + text_height + 10

        draw.rounded_rectangle(
            (label_left, label_top, label_right, label_bottom),
            radius=8,
            fill=(24, 24, 28, 220),
            outline=color,
            width=2,
        )
        draw.text((label_left + 7, label_top + 5), label_text, fill=(255, 255, 255, 255), font=font)

    buffer = io.BytesIO()
    canvas.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")
