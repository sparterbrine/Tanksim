# TankSim – Jetson Orin Nano Environment Setup

Agent instructions for preparing the Jetson to run TankSim with CUDA acceleration.
Work through every numbered section in order. Each verification step must pass before continuing.

---

## 0. Assumptions

| Item | Expected value |
|------|---------------|
| OS | Ubuntu 20.04 or 22.04 (JetPack 5.x / 6.x) |
| CUDA toolkit | Pre-installed by JetPack at `/usr/local/cuda` |
| Python | 3.8 – 3.11 (`python3` on `$PATH`) |
| Repo location | `~/tanksim` (adjust paths below if different) |
| Display | HDMI monitor attached **or** X forwarding active (`DISPLAY` set) |

> **Do not** `pip install cudatoolkit` or the `nvidia-cuda-*-cu12` wheels.
> JetPack already provides the full CUDA toolkit; pointing Numba at it is all that is needed.

---

## 1. Verify CUDA installation

```bash
ls /usr/local/cuda/nvvm/lib64/libnvvm.so   # must exist
nvcc --version                              # confirm version matches JetPack
```

If `nvcc` is missing, run:
```bash
sudo apt-get install -y cuda-nvcc-$(dpkg -l | grep cuda-toolkit | awk '{print $3}' | head -1 | cut -d. -f1-2 | tr '.' '-')
```

---

## 2. Install system SDL2 / audio libraries

Pygame needs SDL2 and ALSA/PulseAudio headers.

```bash
sudo apt-get update
sudo apt-get install -y \
    libsdl2-dev libsdl2-image-dev libsdl2-mixer-dev libsdl2-ttf-dev \
    libasound2-dev libpulse-dev \
    python3-dev python3-venv
```

---

## 3. Create the virtual environment

`.venv` is in `.gitignore` — create it inside the repo root.

```bash
cd ~/tanksim
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip wheel
```

Verify:
```bash
which python   # should print …/tanksim/.venv/bin/python
```

---

## 4. Install Python dependencies

```bash
pip install pygame>=2.1.0 numpy>=1.21.0 numba>=0.56.0
# Optional: only needed for UART physical-controls mode
pip install pyserial
```

Expected final line: `Successfully installed …` with no errors.

---

## 5. Configure CUDA environment variables for Numba

Add the following to the **bottom** of `~/.bashrc` (or `~/.bash_profile`):

```bash
# ---- TankSim / Numba CUDA ----
export CUDA_HOME=/usr/local/cuda
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$CUDA_HOME/nvvm/lib64:$LD_LIBRARY_PATH
```

Reload the shell:
```bash
source ~/.bashrc
```

Verify the NVVM library is discoverable:
```bash
python -c "from numba import cuda; cuda.detect()"
```

Expected output contains `Found 1 CUDA devices` (or more). If it prints `CUDA driver library cannot be found` or `libnvvm` errors, double-check `LD_LIBRARY_PATH` includes `/usr/local/cuda/nvvm/lib64`.

---

## 6. Verify full Numba CUDA JIT

Run this one-liner to confirm the kernel compiler works end-to-end:

```bash
python - <<'EOF'
import numpy as np
from numba import cuda

@cuda.jit
def _add(a, b, c):
    i = cuda.grid(1)
    if i < c.size:
        c[i] = a[i] + b[i]

a = cuda.to_device(np.ones(32, dtype=np.float32))
b = cuda.to_device(np.ones(32, dtype=np.float32))
c = cuda.device_array(32, dtype=np.float32)
_add[1, 32](a, b, c)
cuda.synchronize()
assert c.copy_to_host()[0] == 2.0
print("Numba CUDA OK")
EOF
```

Must print `Numba CUDA OK`.

---

## 7. Verify Pygame display

```bash
python -c "import pygame; pygame.init(); s=pygame.display.set_mode((200,200)); print('Pygame display OK'); pygame.quit()"
```

If running over SSH without X forwarding you will see `No available video device`. Either:
- Connect via SSH with `-X` flag, **or**
- Run with a physical monitor attached and set `export DISPLAY=:0` before launching.

---

## 8. Launch the game

**Keyboard mode (default):**
```bash
cd ~/tanksim
source .venv/bin/activate
python Game.py
```

**UART physical-controls mode:**
```bash
python Game.py --uart /dev/ttyTHS0 --baud 115200
```

Replace `/dev/ttyTHS0` with the correct UART device. Your user may need to be in the `dialout` group:
```bash
sudo usermod -aG dialout $USER   # log out and back in for it to take effect
```

---

## 9. Persistent launch script (optional)

Create `~/tanksim/run.sh`:

```bash
#!/usr/bin/env bash
set -e
export CUDA_HOME=/usr/local/cuda
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$CUDA_HOME/nvvm/lib64:$LD_LIBRARY_PATH

cd "$(dirname "$0")"
source .venv/bin/activate
exec python Game.py "$@"
```

```bash
chmod +x ~/tanksim/run.sh
```

Then start the game with:
```bash
~/tanksim/run.sh                          # keyboard
~/tanksim/run.sh --uart /dev/ttyTHS0     # UART
```

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---------|-------------|-----|
| `libnvvm cannot be found` | NVVM path missing from `LD_LIBRARY_PATH` | Add `/usr/local/cuda/nvvm/lib64` |
| `No CUDA device found` | Permissions or driver not loaded | `sudo modprobe nvidia` or reboot |
| `No available video device` | No display / DISPLAY not set | SSH with `-X`, or `export DISPLAY=:0` |
| `pygame.error: No such device` (audio) | No audio output | Set `export SDL_AUDIODRIVER=dummy` to silence without crashing |
| CUDA kernel error at first shot | Version mismatch; game auto-falls back to CPU | Check `nvcc --version` matches JetPack |
| `ModuleNotFoundError: serial` | pyserial not installed | `pip install pyserial` |

---

## Dependency versions (reference)

| Package | Minimum | Notes |
|---------|---------|-------|
| Python | 3.8 | 3.10+ recommended |
| pygame | 2.1.0 | Needs SDL2 system libs (step 2) |
| numpy | 1.21.0 | |
| numba | 0.56.0 | Must be installed **inside** the venv |
| pyserial | 3.5 | UART mode only |
| CUDA toolkit | 11.4 (JetPack 5) / 12.x (JetPack 6) | System-wide, not pip |
