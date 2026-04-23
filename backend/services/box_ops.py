from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List


@dataclass
class RawDetection:
    label: str
    score: float
    bbox: list[float]
    source_tile: str


def iou(box_a: list[float], box_b: list[float]) -> float:
    x_left = max(box_a[0], box_b[0])
    y_top = max(box_a[1], box_b[1])
    x_right = min(box_a[2], box_b[2])
    y_bottom = min(box_a[3], box_b[3])

    if x_right <= x_left or y_bottom <= y_top:
        return 0.0

    intersection = (x_right - x_left) * (y_bottom - y_top)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - intersection
    if union <= 0:
        return 0.0
    return intersection / union


def merge_overlapping_detections(
    detections: Iterable[RawDetection], iou_threshold: float
) -> List[RawDetection]:
    ordered = sorted(detections, key=lambda item: item.score, reverse=True)
    merged: list[RawDetection] = []

    while ordered:
        seed = ordered.pop(0)
        cluster = [seed]
        remaining: list[RawDetection] = []

        for candidate in ordered:
            if candidate.label == seed.label and iou(candidate.bbox, seed.bbox) >= iou_threshold:
                cluster.append(candidate)
            else:
                remaining.append(candidate)

        ordered = remaining
        merged.append(_merge_cluster(cluster))

    return merged


def _merge_cluster(cluster: list[RawDetection]) -> RawDetection:
    if len(cluster) == 1:
        return cluster[0]

    total = sum(item.score for item in cluster)
    weighted_bbox = [0.0, 0.0, 0.0, 0.0]
    for item in cluster:
        for index in range(4):
            weighted_bbox[index] += item.bbox[index] * item.score

    merged_bbox = [value / total for value in weighted_bbox]
    best = max(cluster, key=lambda item: item.score)
    return RawDetection(
        label=best.label,
        score=best.score,
        bbox=merged_bbox,
        source_tile=",".join(item.source_tile for item in cluster),
    )
