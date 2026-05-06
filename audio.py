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
    """Heavy cannon shot: sharp crack + deep boom + sub-bass thump."""
    dur = 0.22
    t   = np.linspace(0, dur, int(rate * dur), endpoint=False)
    rng = np.random.default_rng(1)
    crack = rng.standard_normal(len(t)) * np.exp(-t * 110) * 0.5
    freq  = np.linspace(200, 38, len(t))
    phase = np.cumsum(freq / rate * 2 * np.pi)
    boom  = np.sin(phase) * np.exp(-t * 16)
    sub   = np.sin(2 * np.pi * 52 * t) * np.exp(-t * 22)
    sig   = crack * 0.30 + boom * 0.55 + sub * 0.40
    return np.clip(sig / (np.max(np.abs(sig)) + 1e-6) * 0.95, -1, 1)


def _gen_hit_enemy(rate: int) -> np.ndarray:
    """Deep metallic clang + heavy thud."""
    dur = 0.55
    t   = np.linspace(0, dur, int(rate * dur), endpoint=False)
    rng = np.random.default_rng(2)
    ring  = np.sin(2 * np.pi * 320 * t) * np.exp(-t * 9)
    ring += np.sin(2 * np.pi * 600 * t) * np.exp(-t * 14) * 0.45
    ring += np.sin(2 * np.pi * 1050 * t) * np.exp(-t * 22) * 0.15
    thud  = np.sin(2 * np.pi * 44 * t) * np.exp(-t * 12)
    noise = rng.standard_normal(len(t)) * np.exp(-t * 35) * 0.28
    sig   = ring * 0.40 + thud * 0.52 + noise * 0.20
    return np.clip(sig / (np.max(np.abs(sig)) + 1e-6) * 0.93, -1, 1)


def _gen_enemy_destroyed(rate: int) -> np.ndarray:
    """Large tank explosion: massive low rumble + brown-noise body."""
    dur = 2.0
    t   = np.linspace(0, dur, int(rate * dur), endpoint=False)
    rng = np.random.default_rng(3)
    noise = rng.standard_normal(len(t))
    brown = np.cumsum(rng.standard_normal(len(t)))
    brown = brown / (np.max(np.abs(brown)) + 1e-6)
    crack = noise * np.exp(-t * 28)
    freq  = np.linspace(75, 18, len(t))
    phase = np.cumsum(freq / rate * 2 * np.pi)
    sweep = np.sin(phase) * np.exp(-t * 2.8)
    sub   = np.sin(2 * np.pi * 32 * t) * np.exp(-t * 2.2)
    sig   = (crack * 0.22 + brown * 0.38 + sweep * 0.30 + sub * 0.35) * np.exp(-t * 1.8)
    return np.clip(sig / (np.max(np.abs(sig)) + 1e-6) * 0.96, -1, 1)


def _gen_player_hit(rate: int) -> np.ndarray:
    """Bone-rattling impact: sub-bass slam + mid crunch."""
    dur = 0.65
    t   = np.linspace(0, dur, int(rate * dur), endpoint=False)
    rng = np.random.default_rng(4)
    sub   = np.sin(2 * np.pi * 33 * t) * np.exp(-t * 5.5)
    bass  = np.sin(2 * np.pi * 68 * t) * np.exp(-t * 9) * 0.55
    mid   = np.sin(2 * np.pi * 145 * t) * np.exp(-t * 16) * 0.28
    noise = rng.standard_normal(len(t)) * np.exp(-t * 18) * 0.32
    sig   = sub * 0.65 + bass + mid + noise
    return np.clip(sig / (np.max(np.abs(sig)) + 1e-6) * 0.96, -1, 1)


# ---------------------------------------------------------------------------
# Public classes
# ---------------------------------------------------------------------------

class MusicPlayer:
    def __init__(self):
        # mixer already initialized by pygame.init() in main
        pygame.mixer.music.set_volume(1.0)

    def play_background(self, filepath="assets/combat_bgm.ogg", start=0.0):
        path = _abs(filepath)
        if not os.path.exists(path):
            print(f"[Audio] Warning: '{path}' not found — no background music.")
            return
        try:
            pygame.mixer.music.load(path)
            pygame.mixer.music.play(-1, start)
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
