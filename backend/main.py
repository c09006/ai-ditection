from __future__ import annotations

import io
import logging
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from backend.config import settings
from backend.schemas import BoundingBox, DetectionCandidate, DetectionResponse, HealthResponse, QueryInfo
from backend.services.detector import GroundingDinoDetector
from backend.services.query_normalizer import normalize_query
from backend.services.segmenter import SamSegmenter
from backend.services.visualization import render_detections

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title=settings.app_name)
detector = GroundingDinoDetector()
segmenter = SamSegmenter() if settings.enable_sam else None
frontend_dir = Path(__file__).resolve().parent.parent / "frontend"

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=frontend_dir), name="static")


@app.get("/", include_in_schema=False)
def read_index() -> FileResponse:
    return FileResponse(frontend_dir / "index.html")


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        model_id=settings.model_id,
        sam_enabled=settings.enable_sam,
        sam_model_id=settings.sam_model_id if settings.enable_sam else None,
    )


@app.post("/api/detect", response_model=DetectionResponse)
async def detect_object(
    image: UploadFile = File(...),
    query: str = Form(...),
    tile_grid: int = Form(settings.default_tile_grid),
) -> DetectionResponse:
    if tile_grid not in settings.tile_grids:
        raise HTTPException(status_code=400, detail=f"tile_grid must be one of {settings.tile_grids}.")

    content = await image.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")

    if len(content) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(status_code=400, detail=f"Image size must be <= {settings.max_upload_mb}MB.")

    try:
        normalized = normalize_query(query)
        pil_image = Image.open(io.BytesIO(content)).convert("RGB")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except UnidentifiedImageError as exc:
        raise HTTPException(status_code=400, detail="Could not decode the image. Try PNG or JPEG.") from exc

    try:
        logger.info("Received detection request query=%s normalized=%s tile_grid=%s", query, normalized.normalized, tile_grid)
        result = detector.detect(pil_image, normalized.normalized, tile_grid)

        masks = None
        if segmenter is not None and result.detections:
            masks = segmenter.segment_boxes(pil_image, [item.bbox for item in result.detections])

        rendered = render_detections(pil_image, result.detections, masks)
    except Exception as exc:
        logger.exception("Detection failed")
        raise HTTPException(
            status_code=500,
            detail="Detection failed. Check model download, memory usage, and installed dependencies.",
        ) from exc

    return DetectionResponse(
        query=QueryInfo(original=normalized.original, normalized=normalized.normalized, language=normalized.language),
        tile_grid=tile_grid,
        width=result.width,
        height=result.height,
        candidates=[
            DetectionCandidate(
                label=item.label,
                score=item.score,
                bbox=BoundingBox(x1=item.bbox[0], y1=item.bbox[1], x2=item.bbox[2], y2=item.bbox[3]),
                source_tile=item.source_tile,
            )
            for item in result.detections
        ],
        result_image_base64=rendered,
        mask_enabled=masks is not None,
    )
