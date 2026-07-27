from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    app_name: str = os.getenv("APP_NAME", "Object Finder")
    model_id: str = os.getenv("GROUNDING_DINO_MODEL_ID", "IDEA-Research/grounding-dino-tiny")
    box_threshold: float = float(os.getenv("BOX_THRESHOLD", "0.28"))
    text_threshold: float = float(os.getenv("TEXT_THRESHOLD", "0.2"))
    tile_grids: tuple[int, ...] = (1, 2, 3, 4)
    default_tile_grid: int = int(os.getenv("DEFAULT_TILE_GRID", "2"))
    max_results: int = int(os.getenv("MAX_RESULTS", "3"))
    merge_iou_threshold: float = float(os.getenv("MERGE_IOU_THRESHOLD", "0.45"))
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "12"))
    device: str = os.getenv("MODEL_DEVICE", "cuda")
    enable_sam: bool = os.getenv("ENABLE_SAM", "false").lower() == "true"
    sam_model_id: str = os.getenv("SAM_MODEL_ID", "facebook/sam-vit-base")
    mask_alpha: int = int(os.getenv("MASK_ALPHA", "110"))


settings = Settings()
