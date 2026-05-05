"""
TankSim – DOOM-style first-person tank game with CUDA-accelerated raycasting.

Controls:
  W / Up     – drive forward
  S / Down   – drive backward
  A / Left   – rotate left
  D / Right  – rotate right
  SPACE      – fire
  R          – restart
  ESC        – quit
"""
import sys
import math
import pygame

from settings import (WIDTH, HEIGHT, FPS, TITLE,
                      MINIMAP_SCALE, MINIMAP_MARGIN,
                      PLANE_LEN, PLAYER_MAX_HP, BULLET_DAMAGE, BULLET_HIT_RADIUS)
from map_data  import MAP, MAP_W, MAP_H, MAP_NP, PLAYER_SPAWN, PLAYER_SPAWN_ANGLE, ENEMY_SPAWNS
from textures  import load_textures
from raycaster import Raycaster, CUDA_AVAILABLE
from renderer  import Renderer
from player    import Player
from enemy     import Enemy
from sprites   import SpriteRenderer
from audio     import MusicPlayer, SoundEffects


def _cam_project(ox, oy, px, py, pa):
    """Return camera-space (tx, tz) for a world point. tz > 0 means in front."""
    dx, dy   = ox - px, oy - py
    dir_x, dir_y   = math.cos(pa), math.sin(pa)
    plane_x, plane_y = -dir_y * PLANE_LEN, dir_x * PLANE_LEN
    inv_det  = 1.0 / (plane_x * dir_y - dir_x * plane_y)
    tx = inv_det * ( dir_y   * dx - dir_x   * dy)
    tz = inv_det * (-plane_y * dx + plane_x * dy)
    return tx, tz


# ---------------------------------------------------------------------------
# HUD helpers
# ---------------------------------------------------------------------------

def draw_minimap(surface, player, enemies):
    scale  = MINIMAP_SCALE
    margin = MINIMAP_MARGIN
    mw     = MAP_W * scale
    mh     = MAP_H * scale

    mm = pygame.Surface((mw, mh), pygame.SRCALPHA)
    mm.fill((0, 0, 0, 160))

    for y in range(MAP_H):
        for x in range(MAP_W):
            if MAP[y][x] > 0:
                pygame.draw.rect(mm, (160, 160, 160),
                                 (x * scale, y * scale, scale, scale))

    # Player dot + direction arrow
    px = int(player.x * scale)
    py = int(player.y * scale)
    pygame.draw.circle(mm, (0, 240, 0), (px, py), max(2, scale // 2))
    ax = int(px + math.cos(player.angle) * scale * 1.5)
    ay = int(py + math.sin(player.angle) * scale * 1.5)
    pygame.draw.line(mm, (0, 240, 0), (px, py), (ax, ay), 1)

    # Enemy dots
    for e in enemies:
        if e.alive:
            ex = int(e.x * scale)
            ey = int(e.y * scale)
            pygame.draw.circle(mm, (240, 50, 50), (ex, ey), max(2, scale // 2))

    surface.blit(mm, (margin, margin))


def draw_hud(surface, player, n_enemies, small_font, font):
    sw, sh = surface.get_size()

    # --- health bar ---
    bw, bh = 200, 18
    bx, by = 20, sh - 42
    ratio  = player.hp / PLAYER_MAX_HP
    bar_col = (
        (0, 200, 0) if ratio > 0.5 else
        (220, 140, 0) if ratio > 0.25 else
        (220, 30, 30)
    )
    pygame.draw.rect(surface, (60, 0, 0),  (bx, by, bw, bh), border_radius=4)
    pygame.draw.rect(surface, bar_col,     (bx, by, int(bw * ratio), bh), border_radius=4)
    pygame.draw.rect(surface, (200, 200, 200), (bx, by, bw, bh), 1, border_radius=4)
    surface.blit(small_font.render(f"HP  {player.hp}", True, (255, 255, 255)), (bx + 6, by + 2))

    # --- enemy counter ---
    surface.blit(font.render(f"Tanks: {n_enemies}", True, (255, 210, 60)),
                 (sw - 150, sh - 42))

    # --- CUDA badge ---
    mode  = "CUDA" if CUDA_AVAILABLE else "CPU"
    color = (50, 220, 100) if CUDA_AVAILABLE else (220, 160, 50)
    surface.blit(small_font.render(mode, True, color), (sw - 60, 10))


def draw_crosshair(surface):
    sw, sh = surface.get_size()
    cx, cy = sw // 2, sh // 2
    size, gap, thick = 10, 4, 2
    col = (200, 200, 200)
    pygame.draw.rect(surface, col, (cx - size - gap, cy - thick // 2, size, thick))
    pygame.draw.rect(surface, col, (cx + gap,         cy - thick // 2, size, thick))
    pygame.draw.rect(surface, col, (cx - thick // 2,  cy - size - gap, thick, size))
    pygame.draw.rect(surface, col, (cx - thick // 2,  cy + gap,        thick, size))


def draw_muzzle_flash(surface, alpha: float):
    """alpha 0.0–1.0; draws a bright flash at the bottom centre."""
    sw, sh = surface.get_size()
    fw, fh = 120, 80
    flash = pygame.Surface((fw, fh), pygame.SRCALPHA)
    a = int(200 * alpha)
    for r, col in [(fh, (255, 140, 0, a // 3)),
                   (fh // 2, (255, 200, 50, a // 2)),
                   (fh // 4, (255, 255, 200, a))]:
        pygame.draw.ellipse(flash, col, (fw // 2 - r // 2, 0, r, fh))
    surface.blit(flash, (sw // 2 - fw // 2, sh - fh - 20))


def draw_overlay(surface, line1, line2, font, color=(255, 255, 255)):
    sw, sh = surface.get_size()
    veil   = pygame.Surface((sw, sh), pygame.SRCALPHA)
    veil.fill((0, 0, 0, 160))
    surface.blit(veil, (0, 0))

    t1 = font.render(line1, True, color)
    t2 = font.render(line2, True, (180, 180, 180))
    surface.blit(t1, (sw // 2 - t1.get_width() // 2, sh // 2 - 30))
    surface.blit(t2, (sw // 2 - t2.get_width() // 2, sh // 2 + 20))


# ---------------------------------------------------------------------------
# Game state factory
# ---------------------------------------------------------------------------

def new_game():
    player  = Player(*PLAYER_SPAWN, PLAYER_SPAWN_ANGLE)
    enemies = [Enemy(x, y) for x, y in ENEMY_SPAWNS]
    bullets = []
    return player, enemies, bullets


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption(TITLE)
    clock  = pygame.time.Clock()

    font       = pygame.font.SysFont("monospace", 28, bold=True)
    small_font = pygame.font.SysFont("monospace", 16)

    textures       = load_textures()
    raycaster      = Raycaster(MAP_NP, WIDTH, HEIGHT)
    renderer       = Renderer(WIDTH, HEIGHT, textures)
    sprite_rend    = SpriteRenderer(WIDTH, HEIGHT)

    # --- NEW AUDIO INITIALIZATION ---
    music_player = MusicPlayer()
    music_player.play_background("assets/combat_bgm.ogg")
    music_changed_for_end = False
    sfx = SoundEffects()

    player, enemies, bullets = new_game()
    game_over     = False
    victory       = False
    gun_flash_t   = 0.0       # muzzle flash timer

    while True:
        dt = clock.tick(FPS) / 1000.0

        # ---- events --------------------------------------------------------
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    pygame.quit(); sys.exit()
                if event.key == pygame.K_r:
                    # --- RESTART GAME & MUSIC ---
                    player, enemies, bullets = new_game()
                    game_over = False
                    victory   = False
                    music_changed_for_end = False
                    music_player.play_background("assets/combat_bgm.wav")
                if event.key == pygame.K_SPACE and not game_over and not victory:
                    b = player.shoot()
                    if b:
                        bullets.append(b)
                        gun_flash_t = 0.12
                        sfx.shoot()

        # ---- update --------------------------------------------------------
        if not game_over and not victory:
            keys = pygame.key.get_pressed()
            player.update(keys, dt)

            # Move and expire bullets
            for b in bullets[:]:
                b.update()
                if not b.alive:
                    bullets.remove(b)

            # Enemy bullet → player collision
            for b in bullets[:]:
                if not b.is_player and b.alive:
                    if math.hypot(b.x - player.x, b.y - player.y) < BULLET_HIT_RADIUS:
                        player.take_damage(BULLET_DAMAGE)
                        b.alive = False
                        sfx.player_hit()

            # Update enemies
            for e in enemies[:]:
                if not e.alive:
                    enemies.remove(e)
                    continue
                new_b = e.update(player.x, player.y, dt)
                if new_b:
                    bullets.append(new_b)

            # Player bullet → enemy: screen-space visual hit
            # A hit registers when the bullet's screen column overlaps the enemy
            # sprite's column range — naturally scales with distance.
            for b in bullets[:]:
                if not b.is_player or not b.alive:
                    continue
                tx_b, tz_b = _cam_project(b.x, b.y, player.x, player.y, player.angle)
                if tz_b <= 0:
                    continue
                for e in enemies:
                    if not e.alive:
                        continue
                    tx_e, tz_e = _cam_project(e.x, e.y, player.x, player.y, player.angle)
                    if tz_e <= 0:
                        continue
                    # Bullet must be within ±0.5 world units of the enemy's depth
                    if not (tz_e - 0.5 <= tz_b <= tz_e + 0.5):
                        continue
                    bsx = (WIDTH  / 2) * (1 + tx_b / tz_b)
                    esx = (WIDTH  / 2) * (1 + tx_e / tz_e)
                    half_px = (HEIGHT / tz_e) * 0.325   # sprite visual half-width
                    if abs(bsx - esx) < half_px:
                        e.hp -= BULLET_DAMAGE
                        b.alive = False
                        if e.hp <= 0:
                            e.alive = False
                            sfx.enemy_destroyed()
                        else:
                            sfx.hit_enemy()
                        break

            if not player.alive:
                game_over = True
            elif len(enemies) == 0:
                victory = True

        # --- NEW MUSIC STATE HANDLING ---
        if (game_over or victory) and not music_changed_for_end:
            if game_over:
                music_player.play_event_music("assets/defeat.ogg", loop=0)
            elif victory:
                music_player.play_event_music("assets/victory.ogg", loop=0)
            music_changed_for_end = True

        # ---- render --------------------------------------------------------
        wh, wt, wx, ws, zb = raycaster.cast(player.x, player.y, player.angle)

        renderer.draw(screen, wh, wt, wx, ws, zb, player.x, player.y, player.angle)
        sprite_rend.render(screen, enemies, bullets,
                           player.x, player.y, player.angle, zb, dt)


        gun_flash_t = max(0.0, gun_flash_t - dt)
        if gun_flash_t > 0:
            draw_muzzle_flash(screen, gun_flash_t / 0.12)
        draw_crosshair(screen)
        draw_minimap(screen, player, enemies)
        draw_hud(screen, player, len(enemies), small_font, font)

        fps_txt = small_font.render(f"{clock.get_fps():.0f} FPS", True, (200, 200, 200))
        screen.blit(fps_txt, (WIDTH - 80, HEIGHT - 22))

        if game_over:
            draw_overlay(screen,
                         "YOU WERE DESTROYED",
                         "R to restart  |  ESC to quit",
                         font, (255, 70, 70))
        elif victory:
            draw_overlay(screen,
                         "ALL ENEMIES ELIMINATED",
                         "R to restart  |  ESC to quit",
                         font, (70, 255, 120))

        pygame.display.flip()


if __name__ == "__main__":
    main()
