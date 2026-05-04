import math
import random
from settings import (ENEMY_SPEED, ENEMY_MAX_HP, ENEMY_SHOOT_RANGE,
                      ENEMY_DETECTION_RANGE, ENEMY_SHOOT_COOLDOWN,
                      ENEMY_TURN_SPEED, ENEMY_SHOT_SPREAD,
                      BULLET_DAMAGE, BULLET_HIT_RADIUS)
from map_data import is_wall
from player import Bullet


class Enemy:
    def __init__(self, x: float, y: float):
        self.x     = x
        self.y     = y
        self.angle = random.uniform(0, math.tau)
        self.hp    = ENEMY_MAX_HP
        self.alive = True
        self._cd   = random.uniform(0, ENEMY_SHOOT_COOLDOWN)   # stagger spawns

    def get_dist(self, px: float, py: float) -> float:
        return math.hypot(self.x - px, self.y - py)

    def update(self, px: float, py: float, dt: float, bullets: list):
        """
        Returns a new enemy Bullet if the enemy fires this frame, else None.
        Also handles incoming player-bullet hits.
        """
        if not self.alive:
            return None

        dx   = px - self.x
        dy   = py - self.y
        dist = math.hypot(dx, dy)
        if dist < 0.01:
            return None

        # Gradually rotate toward player rather than snapping
        target = math.atan2(dy, dx)
        delta  = (target - self.angle + math.pi) % math.tau - math.pi
        max_turn = ENEMY_TURN_SPEED * dt
        self.angle += math.copysign(min(abs(delta), max_turn), delta)

        # Check whether any player bullet hits this enemy
        for b in bullets:
            if b.is_player and b.alive:
                if math.hypot(b.x - self.x, b.y - self.y) < BULLET_HIT_RADIUS:
                    self.hp -= BULLET_DAMAGE
                    b.alive  = False
                    if self.hp <= 0:
                        self.alive = False
                        return None

        if dist > ENEMY_DETECTION_RANGE:
            return None

        # Drive forward in current facing direction — creates arc movement.
        # Speed scales with alignment so the tank slows while turning.
        if dist > 1.2:
            alignment = math.cos(delta)   # 1 = facing player, 0 = sideways, <0 = facing away
            if alignment > 0:
                spd = ENEMY_SPEED * alignment
                mx  = math.cos(self.angle) * spd
                my  = math.sin(self.angle) * spd
                if not is_wall(self.x + mx, self.y):
                    self.x += mx
                if not is_wall(self.x, self.y + my):
                    self.y += my

        # Shoot — only when front-facing sprite is shown (same ±35° band)
        self._cd = max(0.0, self._cd - dt)
        if self._cd <= 0.0 and dist < ENEMY_SHOOT_RANGE and abs(delta) < math.radians(35):
            self._cd = ENEMY_SHOOT_COOLDOWN
            fire_angle = self.angle + random.uniform(-ENEMY_SHOT_SPREAD, ENEMY_SHOT_SPREAD)
            return Bullet(self.x, self.y, fire_angle, is_player=False)

        return None
