"""
Wall and floor textures.
Loads from assets/ if present, falls back to procedural.

  assets/wall.png      — used for all wall types
  assets/wall_1.png    — overrides wall type 1 only (etc.)
  assets/floor.png     — textured floor (else solid colour)
  assets/sky.png       — panoramic sky (else procedural)
"""
import os
import random
import pygame
import numpy as np
from settings import TEXTURE_SIZE, HEIGHT

T          = TEXTURE_SIZE
SKY_W      = 2048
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


def _sky_panorama(width: int, height: int) -> np.ndarray:
    """Procedural panoramic sky: vertical gradient + stars + a moon. Returns (H, W, 3) uint8."""
    # Gradient: deep blue at top → warmer near horizon
    t = np.linspace(0.0, 1.0, height, dtype=np.float32).reshape(-1, 1, 1)
    base = np.array([15, 15, 40], dtype=np.float32)
    horizon = np.array([55, 43, 70], dtype=np.float32)
    sky = (base + t * (horizon - base)).astype(np.uint8)
    sky = np.broadcast_to(sky, (height, width, 3)).copy()

    # Stars (sparser near horizon)
    rng = np.random.default_rng(7)
    n   = 280
    sx  = rng.integers(0, width, n)
    sy  = (rng.random(n) ** 1.7 * (height * 0.85)).astype(np.int32)
    val = rng.integers(140, 256, n).astype(np.uint8)
    sky[sy, sx, 0] = val
    sky[sy, sx, 1] = val
    sky[sy, sx, 2] = np.minimum(255, val.astype(np.int16) + 10).astype(np.uint8)

    # Moon with soft glow
    mx, my = int(width * 0.30), int(height * 0.32)
    rad    = max(10, height // 22)
    yy, xx = np.mgrid[-rad:rad+1, -rad:rad+1]
    d      = np.sqrt(xx*xx + yy*yy)
    glow   = np.clip(1.0 - d / rad, 0.0, 1.0)
    disk   = d <= rad * 0.75

    y0 = max(0, my - rad); y1 = min(height, my + rad + 1)
    x0 = max(0, mx - rad); x1 = min(width, mx + rad + 1)
    sy0 = y0 - (my - rad); sy1 = sy0 + (y1 - y0)
    sx0 = x0 - (mx - rad); sx1 = sx0 + (x1 - x0)
    g_sub = glow[sy0:sy1, sx0:sx1]
    d_sub = disk[sy0:sy1, sx0:sx1]

    region = sky[y0:y1, x0:x1].astype(np.int16)
    region += (g_sub[..., None] * 55).astype(np.int16)
    sky[y0:y1, x0:x1] = np.clip(region, 0, 255).astype(np.uint8)
    sky[y0:y1, x0:x1][d_sub] = (220, 220, 195)

    return sky


def _load_sky(width: int, height: int) -> np.ndarray:
    """Load assets/sky.png (scaled to width × height) or build procedurally. Returns (H, W, 3)."""
    path = os.path.join(ASSETS_DIR, 'sky.png')
    if os.path.exists(path):
        surf = pygame.image.load(path).convert()
        surf = pygame.transform.scale(surf, (width, height))
        return pygame.surfarray.array3d(surf).swapaxes(0, 1)
    return _sky_panorama(width, height)


def load_textures() -> dict:
    """
    Returns {wall_type: np.array(T,T,3)} for each wall type.
    Adds 'floor' key if assets/floor.png exists, and 'sky' key (always — procedural fallback).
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

    sky_height       = HEIGHT // 2
    textures['sky']  = _load_sky(SKY_W, sky_height)

    wall_src  = 'image' if wall_img  is not None else 'procedural'
    floor_src = 'image' if floor_img is not None else 'solid colour'
    sky_src   = 'image' if os.path.exists(os.path.join(ASSETS_DIR, 'sky.png')) else 'procedural'
    print(f'[Textures] Walls: {wall_src} | Floor: {floor_src} | Sky: {sky_src}')
    return textures
