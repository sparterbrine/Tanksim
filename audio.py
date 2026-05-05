import os
import numpy as np
import pygame

_DIR = os.path.dirname(os.path.abspath(__file__))


def _abs(filepath: str) -> str:
    if os.path.isabs(filepath):
        return filepath
    return os.path.join(_DIR, filepath)


# ---------------------------------------------------------------------------
# Procedural sound synthesis
# ---------------------------------------------------------------------------

def _to_sound(sig: np.ndarray, volume: float = 1.0) -> pygame.mixer.Sound:
    """Convert a float32 mono signal (-1..1) to a pygame Sound at the given volume."""
    _, _, channels = pygame.mixer.get_init()
    sig = np.clip(sig, -1.0, 1.0)
    s16 = (sig * 32767).astype(np.int16)
    if channels == 2:
        s16 = np.ascontiguousarray(np.column_stack([s16, s16]))
    snd = pygame.sndarray.make_sound(s16)
    snd.set_volume(volume)
    return snd


def _gen_shoot(rate: int) -> np.ndarray:
    """Short cannon crack: downward chirp + noise burst."""
    dur = 0.06
    t   = np.linspace(0, dur, int(rate * dur), endpoint=False)
    rng = np.random.default_rng(1)
    freq  = np.linspace(1400, 250, len(t))
    phase = np.cumsum(freq / rate * 2 * np.pi)
    chirp = np.sin(phase) * np.exp(-t * 55)
    noise = rng.standard_normal(len(t)) * np.exp(-t * 80) * 0.4
    return (chirp * 0.6 + noise) * 0.5


def _gen_hit_enemy(rate: int) -> np.ndarray:
    """Metallic clang + low thud."""
    dur = 0.30
    t   = np.linspace(0, dur, int(rate * dur), endpoint=False)
    rng = np.random.default_rng(2)
    ring  = np.sin(2 * np.pi * 900 * t) * np.exp(-t * 18)
    ring += np.sin(2 * np.pi * 1400 * t) * np.exp(-t * 25) * 0.4
    thud  = np.sin(2 * np.pi * 65 * t) * np.exp(-t * 22)
    noise = rng.standard_normal(len(t)) * np.exp(-t * 60) * 0.5
    return np.clip(ring * 0.45 + thud * 0.55 + noise * 0.25, -1, 1)


def _gen_enemy_destroyed(rate: int) -> np.ndarray:
    """Explosion: sharp crack → low rumble decay."""
    dur = 1.0
    t   = np.linspace(0, dur, int(rate * dur), endpoint=False)
    rng = np.random.default_rng(3)
    noise    = rng.standard_normal(len(t))
    # Low-frequency filtered rumble via simple smoothing
    rumble   = np.convolve(noise, np.ones(64) / 64, mode='same')
    # Initial crack: short high noise burst
    crack    = noise * np.exp(-t * 35)
    # Sweep tone 120 → 30 Hz
    freq     = np.linspace(120, 30, len(t))
    phase    = np.cumsum(freq / rate * 2 * np.pi)
    sweep    = np.sin(phase) * np.exp(-t * 5)
    envelope = np.exp(-t * 3.5)
    sig      = (crack * 0.35 + rumble * 0.55 + sweep * 0.4) * envelope
    return np.clip(sig / (np.max(np.abs(sig)) + 1e-6) * 0.9, -1, 1)


def _gen_player_hit(rate: int) -> np.ndarray:
    """Heavy low thud + distorted impact noise."""
    dur = 0.40
    t   = np.linspace(0, dur, int(rate * dur), endpoint=False)
    rng = np.random.default_rng(4)
    bass  = np.sin(2 * np.pi * 48 * t) * np.exp(-t * 9)
    mid   = np.sin(2 * np.pi * 180 * t) * np.exp(-t * 20) * 0.5
    noise = rng.standard_normal(len(t)) * np.exp(-t * 28) * 0.45
    sig   = bass * 0.65 + mid + noise
    return np.clip(sig / (np.max(np.abs(sig)) + 1e-6) * 0.92, -1, 1)


# ---------------------------------------------------------------------------
# Public classes
# ---------------------------------------------------------------------------

class MusicPlayer:
    def __init__(self):
        # mixer already initialized by pygame.init() in main
        pygame.mixer.music.set_volume(1.0)

    def play_background(self, filepath="assets/combat_bgm.wav"):
        path = _abs(filepath)
        if not os.path.exists(path):
            print(f"[Audio] Warning: '{path}' not found — no background music.")
            return
        try:
            pygame.mixer.music.load(path)
            pygame.mixer.music.play(-1)
            print(f"[Audio] Playing background: {os.path.basename(path)}")
        except pygame.error as e:
            print(f"[Audio] Error loading '{path}': {e}")

    def play_event_music(self, filepath, loop=0):
        path = _abs(filepath)
        if not os.path.exists(path):
            print(f"[Audio] Warning: '{path}' not found — skipping event music.")
            return
        try:
            pygame.mixer.music.load(path)
            pygame.mixer.music.play(loop)
        except pygame.error as e:
            print(f"[Audio] Error loading '{path}': {e}")

    def stop(self):
        pygame.mixer.music.stop()


class SoundEffects:
    def __init__(self):
        rate = pygame.mixer.get_init()[0]
        self._shoot   = _to_sound(_gen_shoot(rate),          volume=0.18)
        self._hit_e   = _to_sound(_gen_hit_enemy(rate),      volume=0.75)
        self._destroy = _to_sound(_gen_enemy_destroyed(rate), volume=0.90)
        self._hit_p   = _to_sound(_gen_player_hit(rate),     volume=0.85)
        print("[Audio] Sound effects ready (procedural)")

    def shoot(self):           self._shoot.play()
    def hit_enemy(self):       self._hit_e.play()
    def enemy_destroyed(self): self._destroy.play()
    def player_hit(self):      self._hit_p.play()
