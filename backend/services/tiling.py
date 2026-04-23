from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List

from PIL import Image


@dataclass(frozen=True)
class Tile:
    tile_id: str
    image: Image.Image
    offset_x: int
    offset_y: int
    width: int
    height: int


def split_image(image: Image.Image, grid_size: int) -> List[Tile]:
    if grid_size <= 0:
        raise ValueError("grid_size must be positive.")

    width, height = image.size
    tile_width = width // grid_size
    tile_height = height // grid_size
    tiles: list[Tile] = []

    for row in range(grid_size):
        for col in range(grid_size):
            left = col * tile_width
            top = row * tile_height
            right = width if col == grid_size - 1 else (col + 1) * tile_width
            bottom = height if row == grid_size - 1 else (row + 1) * tile_height
            cropped = image.crop((left, top, right, bottom))
            tiles.append(
                Tile(
                    tile_id=f"{row},{col}",
                    image=cropped,
                    offset_x=left,
                    offset_y=top,
                    width=right - left,
                    height=bottom - top,
                )
            )

    return tiles


def enumerate_tiles(image: Image.Image, grid_size: int) -> Iterable[Tile]:
    if grid_size == 1:
        width, height = image.size
        yield Tile("0,0", image, 0, 0, width, height)
        return

    yield from split_image(image, grid_size)
