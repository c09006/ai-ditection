from __future__ import annotations

import logging

import numpy as np
import torch
from PIL import Image
from transformers import SamModel, SamProcessor

from backend.config import settings

logger = logging.getLogger(__name__)


class SamSegmenter:
    def __init__(self) -> None:
        self._processor: SamProcessor | None = None
        self._model: SamModel | None = None
        self._device = self._resolve_device()

    def _resolve_device(self) -> str:
        if settings.device == "cuda" and torch.cuda.is_available():
            return "cuda"
        return "cpu"

    def _load(self) -> None:
        if self._processor is not None and self._model is not None:
            return

        logger.info("Loading SAM model: %s", settings.sam_model_id)
        self._processor = SamProcessor.from_pretrained(settings.sam_model_id)
        self._model = SamModel.from_pretrained(settings.sam_model_id).to(self._device)
        self._model.eval()

    def segment_boxes(self, image: Image.Image, boxes: list[list[float]]) -> list[np.ndarray]:
        """Return one boolean mask (H, W) per input box, in original image coordinates."""
        if not boxes:
            return []

        self._load()

        inputs = self._processor(image, input_boxes=[boxes], return_tensors="pt").to(self._device)

        with torch.no_grad():
            outputs = self._model(**inputs, multimask_output=False)

        masks = self._processor.image_processor.post_process_masks(
            outputs.pred_masks.cpu(),
            inputs["original_sizes"].cpu(),
            inputs["reshaped_input_sizes"].cpu(),
        )[0]

        # masks: (num_boxes, num_masks_per_box, H, W); we asked for a single mask per box.
        return [mask[0].numpy() for mask in masks]
