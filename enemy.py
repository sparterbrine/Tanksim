import math
import random
from settings import (ENEMY_SPEED, ENEMY_MAX_HP, ENEMY_SHOOT_RANGE,
                      ENEMY_DETECTION_RANGE, ENEMY_SHOOT_COOLDOWN,
                      ENEMY_TURN_SPEED, ENEMY_SHOT_SPREAD)
from map_data import is_wall
from player import Bullet


class Enemy:
    def __init__(self, x: float, y: float):
        self.x     = x
        self.y     = y
        self.angle = random.uniform(0, math.tau)
        self.hp          = ENEMY_MAX_HP
        self.alive       = True
        self._cd         = random.uniform(0, ENEMY_SHOOT_COOLDOWN)
        self.smoke_puffs = []
        self._wander_angle = self.angle
        self._wander_timer = random.uniform(1.5, 3.5)

    def get_dist(self, px: float, py: float) -> float:
        return math.hypot(self.x - px, self.y - py)

    def update(self, px: float, py: float, dt: float):
        """Returns a new enemy Bullet if the enemy fires this frame, else None."""
        if not self.alive:
            return None

        dx   = px - self.x
        dy   = py - self.y
        dist = math.hypot(dx, dy)
        if dist < 0.01:
            return None

        if dist > ENEMY_DETECTION_RANGE:
            # ---- wander ----
            self._wander_timer -= dt
            if self._wander_timer <= 0:
                self._wander_angle = random.uniform(0, math.tau)
                self._wander_timer = random.uniform(1.5, 3.5)

            wdelta = (self._wander_angle - self.angle + math.pi) % math.tau - math.pi
            self.angle += math.copysign(min(abs(wdelta), ENEMY_TURN_SPEED * dt), wdelta)

            spd = ENEMY_SPEED * 0.6
            mx  = math.cos(self.angle) * spd
            my  = math.sin(self.angle) * spd
            if not is_wall(self.x + mx, self.y):
                self.x += mx
            else:
                self._wander_angle = self.angle + random.uniform(math.pi * 0.5, math.pi * 1.5)
                self._wander_timer = random.uniform(1.0, 2.5)
            if not is_wall(self.x, self.y + my):
                self.y += my
            else:
                self._wander_angle = self.angle + random.uniform(math.pi * 0.5, math.pi * 1.5)
                self._wander_timer = random.uniform(1.0, 2.5)

            return None

        # ---- chase + shoot ----
        target = math.atan2(dy, dx)
        delta  = (target - self.angle + math.pi) % math.tau - math.pi
        self.angle += math.copysign(min(abs(delta), ENEMY_TURN_SPEED * dt), delta)

        if dist > 1.2:
            alignment = math.cos(delta)
            if alignment > 0:
                spd = ENEMY_SPEED * alignment
                mx  = math.cos(self.angle) * spd
                my  = math.sin(self.angle) * spd
                if not is_wall(self.x + mx, self.y):
                    self.x += mx
                if not is_wall(self.x, self.y + my):
                    self.y += my

        self._cd = max(0.0, self._cd - dt)
        if self._cd <= 0.0 and dist < ENEMY_SHOOT_RANGE and abs(delta) < math.radians(35):
            self._cd = ENEMY_SHOOT_COOLDOWN
            fire_angle = self.angle + random.uniform(-ENEMY_SHOT_SPREAD, ENEMY_SHOT_SPREAD)
            return Bullet(self.x, self.y, fire_angle, is_player=False)

        return None
