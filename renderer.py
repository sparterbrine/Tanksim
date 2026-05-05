"""
Draws floor, ceiling, and textured walls from raycaster output into a
pre-allocated NumPy pixel buffer, then blits it to a pygame Surface.
"""
import math
import numpy as np
import pygame
from settings import TEXTURE_SIZE, SKY_COLOR, FLOOR_COLOR, PLANE_LEN

T       = TEXTURE_SIZE
TWO_PI  = 2.0 * math.pi


class Renderer:
    def __init__(self, sw: int, sh: int, textures: dict):
        self.sw        = sw
        self.sh        = sh
        self.textures  = textures          # {int: np.array(T, T, 3)}
        self._buf      = np.zeros((sh, sw, 3), dtype=np.uint8)
        self._sky      = np.array(SKY_COLOR,   dtype=np.uint8)
        self._floor    = np.array(FLOOR_COLOR, dtype=np.uint8)
        self._floor_tex = textures.get('floor')  # (T,T,3) or None
        self._sky_tex   = textures.get('sky')    # (sh//2, sky_w, 3) or None

        # Per-column view-angle offset (matches raycaster's projection plane mapping)
        camera_x         = 2.0 * np.arange(sw, dtype=np.float32) / sw - 1.0
        self._col_angles = np.arctan(camera_x * PLANE_LEN)

        # Precompute column index array for floor casting
        self._cols = np.arange(sw, dtype=np.float32).reshape(1, -1)

    def draw(self, surface: pygame.Surface,
             wall_h, wall_t, wall_wx, wall_side, z_buf,
             px: float = 0.0, py: float = 0.0, pa: float = 0.0):
        buf = self._buf
        hh  = self.sh // 2

        # --- sky ---
        if self._sky_tex is not None:
            sky_w = self._sky_tex.shape[1]
            angles = pa + self._col_angles
            sky_x  = (angles * (sky_w / TWO_PI)).astype(np.int32) % sky_w
            buf[:hh, :] = self._sky_tex[:hh, sky_x]
        else:
            buf[:hh, :] = self._sky

        # --- floor ---
        if self._floor_tex is not None:
            dir_x   =  math.cos(pa)
            dir_y   =  math.sin(pa)
            plane_x = -dir_y * PLANE_LEN
            plane_y =  dir_x * PLANE_LEN

            rows     = np.arange(hh + 1, self.sh, dtype=np.float32)
            row_dist = (self.sh / (2.0 * rows - self.sh)).reshape(-1, 1)

            fx = px + row_dist * ((dir_x - plane_x) + self._cols * (2.0 * plane_x / self.sw))
            fy = py + row_dist * ((dir_y - plane_y) + self._cols * (2.0 * plane_y / self.sw))

            tx = (fx * T).astype(np.int32) % T
            ty = (fy * T).astype(np.int32) % T

            buf[hh, :]    = self._floor          # horizon row — solid fallback
            buf[hh + 1:, :] = self._floor_tex[tx, ty]
        else:
            buf[hh:, :] = self._floor

        # --- walls (column-by-column, inner work vectorised) ---
        for col in range(self.sw):
            lh = int(wall_h[col])
            if lh == 0:
                continue
            wtype = int(wall_t[col])
            if wtype not in self.textures:
                continue

            ds = max(0, hh - lh // 2)
            de = min(self.sh, hh + lh // 2)
            n  = de - ds
            if n <= 0:
                continue

            tex = self.textures[wtype]            # (T, T, 3)
            tx  = int(wall_wx[col] * T) % T

            # Map each screen row in [ds, de) to a texture row
            y_screen = np.arange(n, dtype=np.float32) + ds
            ty       = ((y_screen - (hh - lh / 2)) * T / lh).astype(np.int32)
            ty       = np.clip(ty, 0, T - 1)

            colors = tex[tx, ty].copy()           # (n, 3)

            # Darken east/west walls for depth cue
            if int(wall_side[col]) == 1:
                colors = (colors * 0.55).astype(np.uint8)

            buf[ds:de, col] = colors

        # blit_array wants (width, height, 3)
        pygame.surfarray.blit_array(surface, buf.swapaxes(0, 1))
