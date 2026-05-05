"""
Unified input abstraction — keyboard or UART physical controls.

KeyboardInput maps:
  WASD / arrows  – tank treads (differential drive)
  Q / E          – periscope rotate left / right
  Z / X          – aim crosshair left / right
  C / V          – aim crosshair up / down
  SPACE          – fire
  R              – restart  (only when game_over / victory)
  ESC            – quit

UARTInput binary packet (13 bytes, sent by the Jetson companion MCU):
  [0]     0xFF           sync byte
  [1:3]   int16 BE       left_tread   (-32767..32767  →  -1.0..1.0)
  [3:5]   int16 BE       right_tread
  [5:7]   int16 BE       peri_delta   encoder clicks this packet (+CW / -CCW)
  [7:9]   int16 BE       aim_x_delta  encoder clicks
  [9:11]  int16 BE       aim_y_delta  encoder clicks
  [11]    uint8          buttons      bit 0 = fire,  bit 1 = restart
  [12]    uint8          XOR checksum of bytes [0..11]
"""
import math
import struct
import pygame
from dataclasses import dataclass

from settings import PERI_ROT_SPEED, AIM_STEP

# Radians and pixels per UART encoder click
_UART_PERI_RAD = math.radians(2.0)
_UART_AIM_PX   = AIM_STEP


@dataclass
class InputState:
    # Tank tread speeds — each -1.0 (full reverse) to 1.0 (full forward)
    left_tread:  float = 0.0
    right_tread: float = 0.0
    # Periscope / aim — applied as deltas to the accumulated state in Game.py
    peri_delta:  float = 0.0   # radians to add to periscope angle this frame
    aim_x_delta: int   = 0     # pixels to shift horizontal aim
    aim_y_delta: int   = 0     # pixels to shift vertical aim
    # One-shot buttons
    fire:    bool = False
    restart: bool = False
    quit:    bool = False


class KeyboardInput:
    """Maps keyboard state to InputState every frame."""

    def poll(self, events) -> InputState:
        state = InputState()

        for ev in events:
            if ev.type == pygame.QUIT:
                state.quit = True
            if ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    state.quit = True
                if ev.key == pygame.K_r:
                    state.restart = True
                if ev.key == pygame.K_SPACE:
                    state.fire = True

        keys = pygame.key.get_pressed()

        # Differential-drive tread values from WASD / arrows
        fwd = (int(keys[pygame.K_w] or keys[pygame.K_UP])
             - int(keys[pygame.K_s] or keys[pygame.K_DOWN]))
        rot = (int(keys[pygame.K_d] or keys[pygame.K_RIGHT])
             - int(keys[pygame.K_a] or keys[pygame.K_LEFT]))

        state.left_tread  = max(-1.0, min(1.0, float(fwd - rot)))
        state.right_tread = max(-1.0, min(1.0, float(fwd + rot)))

        # Periscope rotation
        if keys[pygame.K_q]:
            state.peri_delta = -PERI_ROT_SPEED
        elif keys[pygame.K_e]:
            state.peri_delta =  PERI_ROT_SPEED

        # Aim offsets
        if keys[pygame.K_z]:
            state.aim_x_delta = -AIM_STEP
        elif keys[pygame.K_x]:
            state.aim_x_delta =  AIM_STEP

        if keys[pygame.K_c]:
            state.aim_y_delta = -AIM_STEP
        elif keys[pygame.K_v]:
            state.aim_y_delta =  AIM_STEP

        return state


class UARTInput:
    """
    Reads binary packets from a UART serial port (non-blocking).
    Incomplete or corrupt packets are silently discarded.
    Encoder deltas accumulate between game frames so no clicks are lost.
    """
    _PACKET_LEN = 13
    _SYNC       = 0xFF

    def __init__(self, port: str, baud: int = 115200):
        try:
            import serial
        except ImportError:
            raise SystemExit(
                "[Input] pyserial not installed — run: pip install pyserial"
            )
        self._ser  = serial.Serial(port, baud, timeout=0)
        self._buf  = bytearray()
        # Accumulated deltas (cleared after each poll)
        self._left_tread  = 0.0
        self._right_tread = 0.0
        self._peri_acc    = 0.0
        self._aim_x_acc   = 0
        self._aim_y_acc   = 0
        self._fire        = False
        self._restart     = False
        print(f"[Input] UART mode — {port} @ {baud} baud")

    def poll(self, events) -> InputState:
        state = InputState()

        # Keyboard still handles quit / restart in UART mode (convenience)
        for ev in events:
            if ev.type == pygame.QUIT:
                state.quit = True
            if ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    state.quit = True
                if ev.key == pygame.K_r:
                    state.restart = True

        # Drain serial buffer
        raw = self._ser.read(256)
        if raw:
            self._buf.extend(raw)

        # Parse all complete packets
        while len(self._buf) >= self._PACKET_LEN:
            if self._buf[0] != self._SYNC:
                self._buf.pop(0)
                continue

            pkt = self._buf[:self._PACKET_LEN]
            chk = 0
            for b in pkt[:12]:
                chk ^= b
            if chk != pkt[12]:
                self._buf.pop(0)   # bad checksum — skip and re-sync
                continue

            self._buf = self._buf[self._PACKET_LEN:]

            lt, rt, pd, ax, ay = struct.unpack_from('>hhhhh', pkt, 1)
            buttons = pkt[11]

            # Tread speeds are absolute (take latest packet)
            self._left_tread  = max(-1.0, min(1.0, lt / 32767.0))
            self._right_tread = max(-1.0, min(1.0, rt / 32767.0))
            # Encoder deltas accumulate so clicks aren't lost between frames
            self._peri_acc  += pd * _UART_PERI_RAD
            self._aim_x_acc += ax * _UART_AIM_PX
            self._aim_y_acc += ay * _UART_AIM_PX
            if buttons & 0x01:
                self._fire    = True
            if buttons & 0x02:
                self._restart = True

        # Build result and clear one-shot fields
        state.left_tread  = self._left_tread
        state.right_tread = self._right_tread
        state.peri_delta  = self._peri_acc
        state.aim_x_delta = self._aim_x_acc
        state.aim_y_delta = self._aim_y_acc
        state.fire        = state.fire or self._fire
        state.restart     = state.restart or self._restart

        self._peri_acc  = 0.0
        self._aim_x_acc = 0
        self._aim_y_acc = 0
        self._fire      = False
        self._restart   = False

        return state
