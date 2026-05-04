"""
Wall and floor textures.
Loads from assets/ if present, falls back to procedural.

  assets/wall.png      — used for all wall types
  assets/wall_1.png    — overrides wall type 1 only (etc.)
  assets/floor.png     — textured floor (else solid colour)
"""
import os
import random
import pygame
import numpy as np
from settings import TEXTURE_SIZE

T          = TEXTURE_SIZE
ASSETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'assets')


def _load_image(filename: str):
    """Load from assets/, scale to (T,T), return (T,T,3) ndarray or None."""
    path = os.path.join(ASSETS_DIR, filename)
    if not os.path.exists(path):
        return None
    surf = pygame.image.load(path).convert()
    surf = pygame.transform.scale(surf, (T, T))
    return pygame.surfarray.array3d(surf)


def _brick() -> pygame.Surface:
    surf = pygame.Surface((T, T))
    surf.fill((160, 90, 65))
    for row in range(T // 8):
        y = row * 8
        pygame.draw.line(surf, (100, 55, 38), (0, y), (T, y), 1)
        offset = (row % 2) * (T // 4)
        for bx in range(-T // 4, T + T // 4, T // 2):
            pygame.draw.line(surf, (100, 55, 38), (bx + offset, y), (bx + offset, y + 8), 1)
    return surf


def _stone() -> pygame.Surface:
    surf = pygame.Surface((T, T))
    surf.fill((110, 110, 110))
    step = T // 4
    for y in range(0, T, step):
        pygame.draw.line(surf, (70, 70, 70), (0, y), (T, y), 2)
    for x in range(0, T, step):
        pygame.draw.line(surf, (70, 70, 70), (x, 0), (x, T), 2)
    rng = random.Random(42)
    for _ in range(300):
        px, py = rng.randint(0, T - 1), rng.randint(0, T - 1)
        v = rng.randint(-18, 18)
        r, g, b, _ = surf.get_at((px, py))
        surf.set_at((px, py), (
            max(0, min(255, r + v)),
            max(0, min(255, g + v)),
            max(0, min(255, b + v)),
        ))
    return surf


def _metal() -> pygame.Surface:
    surf = pygame.Surface((T, T))
    surf.fill((85, 95, 108))
    for y in range(0, T, 4):
        shade = 65 + (y % 8) * 7
        pygame.draw.line(surf, (shade, shade + 10, shade + 20), (0, y), (T, y), 2)
    for x in range(0, T, T // 4):
        pygame.draw.line(surf, (50, 58, 68), (x, 0), (x, T), 1)
    return surf


def load_textures() -> dict:
    """
    Returns {wall_type: np.array(T,T,3)} for each wall type.
    Adds 'floor' key (np.array) if assets/floor.png exists.
    """
    wall_img = _load_image('wall.png')
    makers   = {1: _brick, 2: _stone, 3: _metal}
    textures = {}

    for k, fn in makers.items():
        per = _load_image(f'wall_{k}.png')
        if per is not None:
            textures[k] = per
        elif wall_img is not None:
            textures[k] = wall_img
        else:
            textures[k] = pygame.surfarray.array3d(fn())

    floor_img = _load_image('floor.png')
    if floor_img is not None:
        textures['floor'] = floor_img

    wall_src  = 'image' if wall_img  is not None else 'procedural'
    floor_src = 'image' if floor_img is not None else 'solid colour'
    print(f'[Textures] Walls: {wall_src} | Floor: {floor_src}')
    return textures
