"""
CUDA-accelerated DDA raycaster using Numba.
Falls back to a vectorised NumPy CPU path when CUDA is unavailable.
"""
import math
import numpy as np
from settings import FOV, NUM_RAYS, HEIGHT, MAX_STEPS

# ---------------------------------------------------------------------------
# CUDA setup
# ---------------------------------------------------------------------------
CUDA_AVAILABLE = False

try:
    from numba import cuda
    cuda.detect()          # raises if no CUDA device / driver found

    @cuda.jit
    def _cast_kernel(wall_h, wall_t, wall_wx, wall_side, z_buf,
                     map_grid, mw, mh,
                     px, py, pa, fov, nrays, sh):
        col = cuda.grid(1)
        if col >= nrays:
            return

        ray_a = pa - fov * 0.5 + col * (fov / nrays)
        rdx = math.cos(ray_a)
        rdy = math.sin(ray_a)

        mx = int(px)
        my = int(py)

        ddx = 1e30 if abs(rdx) < 1e-15 else abs(1.0 / rdx)
        ddy = 1e30 if abs(rdy) < 1e-15 else abs(1.0 / rdy)

        if rdx < 0:
            sx  = -1
            sdx = (px - mx) * ddx
        else:
            sx  = 1
            sdx = (mx + 1.0 - px) * ddx

        if rdy < 0:
            sy  = -1
            sdy = (py - my) * ddy
        else:
            sy  = 1
            sdy = (my + 1.0 - py) * ddy

        hit   = 0
        side  = 0
        wtype = 0

        for _ in range(64):
            if sdx < sdy:
                sdx += ddx
                mx  += sx
                side = 0
            else:
                sdy += ddy
                my  += sy
                side = 1
            if mx < 0 or mx >= mw or my < 0 or my >= mh:
                break
            wtype = map_grid[my, mx]
            if wtype > 0:
                hit = 1
                break

        if hit:
            perp = (sdx - ddx) if side == 0 else (sdy - ddy)
            if perp < 0.001:
                perp = 0.001
            lh = int(sh / perp)
            wx = (py + perp * rdy) if side == 0 else (px + perp * rdx)
            wx = wx - math.floor(wx)
            wall_h[col]    = lh
            wall_t[col]    = wtype
            wall_wx[col]   = wx
            wall_side[col] = side
            z_buf[col]     = perp
        else:
            wall_h[col]    = 0
            wall_t[col]    = 0
            wall_wx[col]   = 0.0
            wall_side[col] = 0
            z_buf[col]     = 1e30

    CUDA_AVAILABLE = True   # only set after kernel compiles successfully

except Exception:
    pass


# ---------------------------------------------------------------------------
# CPU fallback (vectorised per-column with NumPy)
# ---------------------------------------------------------------------------
def _cast_cpu(map_np, mw, mh, px, py, pa, fov, nrays, sh):
    wall_h    = np.zeros(nrays, dtype=np.int32)
    wall_t    = np.zeros(nrays, dtype=np.int32)
    wall_wx   = np.zeros(nrays, dtype=np.float32)
    wall_side = np.zeros(nrays, dtype=np.int32)
    z_buf     = np.full(nrays, 1e30, dtype=np.float32)

    for col in range(nrays):
        ra  = pa - fov * 0.5 + col * (fov / nrays)
        rdx = math.cos(ra)
        rdy = math.sin(ra)

        mx, my = int(px), int(py)

        ddx = 1e30 if abs(rdx) < 1e-15 else abs(1.0 / rdx)
        ddy = 1e30 if abs(rdy) < 1e-15 else abs(1.0 / rdy)

        if rdx < 0:
            sx, sdx = -1, (px - mx) * ddx
        else:
            sx, sdx = 1, (mx + 1.0 - px) * ddx
        if rdy < 0:
            sy, sdy = -1, (py - my) * ddy
        else:
            sy, sdy = 1, (my + 1.0 - py) * ddy

        hit = False; side = 0; wtype = 0
        for _ in range(MAX_STEPS):
            if sdx < sdy:
                sdx += ddx; mx += sx; side = 0
            else:
                sdy += ddy; my += sy; side = 1
            if not (0 <= mx < mw and 0 <= my < mh):
                break
            wtype = int(map_np[my, mx])
            if wtype > 0:
                hit = True; break

        if hit:
            perp = (sdx - ddx) if side == 0 else (sdy - ddy)
            perp = max(perp, 0.001)
            lh   = int(sh / perp)
            wx   = (py + perp * rdy) if side == 0 else (px + perp * rdx)
            wx  -= math.floor(wx)
            wall_h[col]    = lh
            wall_t[col]    = wtype
            wall_wx[col]   = wx
            wall_side[col] = side
            z_buf[col]     = perp

    return wall_h, wall_t, wall_wx, wall_side, z_buf


# ---------------------------------------------------------------------------
# Public class
# ---------------------------------------------------------------------------
class Raycaster:
    def __init__(self, map_np: np.ndarray, sw: int, sh: int):
        self.map_np    = map_np
        self.mw        = map_np.shape[1]
        self.mh        = map_np.shape[0]
        self.sw        = sw
        self.sh        = sh
        self.use_cuda  = CUDA_AVAILABLE

        if self.use_cuda:
            from numba import cuda as _cuda
            self._cuda      = _cuda
            self._d_map     = _cuda.to_device(map_np)
            self._d_wh      = _cuda.device_array(sw, dtype=np.int32)
            self._d_wt      = _cuda.device_array(sw, dtype=np.int32)
            self._d_wx      = _cuda.device_array(sw, dtype=np.float32)
            self._d_ws      = _cuda.device_array(sw, dtype=np.int32)
            self._d_zb      = _cuda.device_array(sw, dtype=np.float32)
            tpb             = 64
            self._blocks    = (sw + tpb - 1) // tpb
            self._tpb       = tpb
            print("[Raycaster] CUDA enabled")
        else:
            print("[Raycaster] CPU mode (no CUDA device found)")

    def update_map(self, map_np: np.ndarray):
        self.map_np = map_np
        self.mw     = map_np.shape[1]
        self.mh     = map_np.shape[0]
        if self.use_cuda:
            self._d_map = self._cuda.to_device(map_np)

    def cast(self, px: float, py: float, pa: float):
        """
        Returns (wall_h, wall_t, wall_wx, wall_side, z_buf) — one entry per column.
        """
        if self.use_cuda:
            try:
                _cast_kernel[self._blocks, self._tpb](
                    self._d_wh, self._d_wt, self._d_wx, self._d_ws, self._d_zb,
                    self._d_map, self.mw, self.mh,
                    float(px), float(py), float(pa),
                    float(FOV), self.sw, self.sh,
                )
                self._cuda.synchronize()
                return (
                    self._d_wh.copy_to_host(),
                    self._d_wt.copy_to_host(),
                    self._d_wx.copy_to_host(),
                    self._d_ws.copy_to_host(),
                    self._d_zb.copy_to_host(),
                )
            except Exception as e:
                print(f"[Raycaster] CUDA kernel failed ({e.__class__.__name__}) — falling back to CPU")
                self.use_cuda = False

        return _cast_cpu(
            self.map_np, self.mw, self.mh,
            px, py, pa, FOV, self.sw, self.sh,
        )
