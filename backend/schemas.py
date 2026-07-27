from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    x1: float = Field(..., description="Left")
    y1: float = Field(..., description="Top")
    x2: float = Field(..., description="Right")
    y2: float = Field(..., description="Bottom")


class DetectionCandidate(BaseModel):
    label: str
    score: float
    bbox: BoundingBox
    source_tile: str


class QueryInfo(BaseModel):
    original: str
    normalized: str
    language: str


class DetectionResponse(BaseModel):
    query: QueryInfo
    tile_grid: int
    width: int
    height: int
    candidates: List[DetectionCandidate]
    result_image_base64: str
    mask_enabled: bool


class HealthResponse(BaseModel):
    status: str
    model_id: str
    sam_enabled: bool
    sam_model_id: str | None = None
