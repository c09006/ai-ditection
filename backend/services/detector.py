from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List

import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from backend.config import settings
from backend.services.box_ops import RawDetection, merge_overlapping_detections
from backend.services.tiling import enumerate_tiles

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DetectionResult:
    detections: list[RawDetection]
    width: int
    height: int


class GroundingDinoDetector:
    def __init__(self) -> None:
        self._processor = None
        self._model = None
        self._device = self._resolve_device()

    def _resolve_device(self) -> str:
        if settings.device == "cuda" and torch.cuda.is_available():
            return "cuda"
        return "cpu"

    def _load(self) -> None:
        if self._processor is not None and self._model is not None:
            return

        logger.info("Loading GroundingDINO model: %s", settings.model_id)
        self._processor = AutoProcessor.from_pretrained(settings.model_id)
        self._model = AutoModelForZeroShotObjectDetection.from_pretrained(settings.model_id).to(self._device)
        self._model.eval()

    def detect(self, image: Image.Image, text_query: str, tile_grid: int) -> DetectionResult:
        self._load()

        prompt = _build_prompt(text_query)
        raw_detections: list[RawDetection] = []

        for tile in enumerate_tiles(image, tile_grid):
            logger.info("Running detection for tile=%s size=%sx%s", tile.tile_id, tile.width, tile.height)
            inputs = self._processor(images=tile.image, text=[[prompt]], return_tensors="pt").to(self._device)

            with torch.no_grad():
                outputs = self._model(**inputs)

            results = self._processor.post_process_grounded_object_detection(
                outputs,
                inputs["input_ids"],
                threshold=settings.box_threshold,
                text_threshold=settings.text_threshold,
                target_sizes=[tile.image.size[::-1]],
                text_labels=[[prompt]],
            )

            raw_detections.extend(_convert_tile_results(results[0], tile.offset_x, tile.offset_y, tile.tile_id))

        merged = merge_overlapping_detections(raw_detections, settings.merge_iou_threshold)
        ranked = sorted(merged, key=lambda item: item.score, reverse=True)[: settings.max_results]
        return DetectionResult(detections=ranked, width=image.width, height=image.height)


def _build_prompt(text_query: str) -> str:
    text_query = text_query.strip().rstrip(".")
    if not text_query.startswith("a ") and not text_query.startswith("an "):
        return f"a {text_query}"
    return text_query


def _convert_tile_results(result: dict, offset_x: int, offset_y: int, tile_id: str) -> List[RawDetection]:
    detections: list[RawDetection] = []
    boxes = result.get("boxes", [])
    scores = result.get("scores", [])
    labels = result.get("labels", [])

    for box, score, label in zip(boxes, scores, labels):
        x1, y1, x2, y2 = [float(value) for value in box.tolist()]
        detections.append(
            RawDetection(
                label=str(label),
                score=float(score.item()),
                bbox=[x1 + offset_x, y1 + offset_y, x2 + offset_x, y2 + offset_y],
                source_tile=tile_id,
            )
        )

    return detections
