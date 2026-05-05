import math
import pygame
from settings import (PLAYER_SPEED, PLAYER_ROT_SPEED, PLAYER_MAX_HP,
                      SHOOT_COOLDOWN, BULLET_SPEED)
from map_data import is_wall


class Bullet:
    def __init__(self, x: float, y: float, angle: float, is_player: bool):
        self.x         = x
        self.y         = y
        self.is_player = is_player
        self.alive     = True
        self._dx       = math.cos(angle) * BULLET_SPEED
        self._dy       = math.sin(angle) * BULLET_SPEED

    def update(self):
        self.x += self._dx
        self.y += self._dy
        if is_wall(self.x, self.y):
            self.alive = False


class Player:
    def __init__(self, x: float, y: float, angle: float):
        self.x     = x
        self.y     = y
        self.angle = angle
        self.hp    = PLAYER_MAX_HP
        self._cd   = 0.0          # shoot cooldown timer

    @property
    def alive(self) -> bool:
        return self.hp > 0

    def update(self, keys, dt: float):
        # Rotation
        if keys[pygame.K_LEFT]  or keys[pygame.K_a]:
            self.angle -= PLAYER_ROT_SPEED
        if keys[pygame.K_RIGHT] or keys[pygame.K_d]:
            self.angle += PLAYER_ROT_SPEED

        # Forward / backward with wall-sliding collision
        spd = PLAYER_SPEED
        dx  = math.cos(self.angle) * spd
        dy  = math.sin(self.angle) * spd

        if keys[pygame.K_UP] or keys[pygame.K_w]:
            if not is_wall(self.x + dx, self.y):
                self.x += dx
            if not is_wall(self.x, self.y + dy):
                self.y += dy

        if keys[pygame.K_DOWN] or keys[pygame.K_s]:
            if not is_wall(self.x - dx, self.y):
                self.x -= dx
            if not is_wall(self.x, self.y - dy):
                self.y -= dy

        self._cd = max(0.0, self._cd - dt)

    def update_differential(self, left_tread: float, right_tread: float, dt: float):
        """Differential-drive update from physical tread inputs (-1..1 each)."""
        # angular: positive = turn right, matching (right - left) convention
        angular = (right_tread - left_tread) / 2.0
        self.angle += angular * PLAYER_ROT_SPEED

        fwd = (left_tread + right_tread) / 2.0
        dx  = math.cos(self.angle) * PLAYER_SPEED * fwd
        dy  = math.sin(self.angle) * PLAYER_SPEED * fwd
        if not is_wall(self.x + dx, self.y):
            self.x += dx
        if not is_wall(self.x, self.y + dy):
            self.y += dy

        self._cd = max(0.0, self._cd - dt)

    def shoot(self, angle: float = None):
        """Fire a bullet. Uses the given angle (periscope aim) or self.angle."""
        if self._cd <= 0.0:
            self._cd = SHOOT_COOLDOWN
            return Bullet(self.x, self.y,
                          self.angle if angle is None else angle,
                          is_player=True)
        return None

    def take_damage(self, dmg: int):
        self.hp = max(0, self.hp - dmg)
