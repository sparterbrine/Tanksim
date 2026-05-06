"""
TankSim – DOOM-style first-person tank game with CUDA-accelerated raycasting.

Keyboard controls (default):
  W / Up        – both treads forward
  S / Down      – both treads backward
  A / Left      – spin left
  D / Right     – spin right
  Q / E         – rotate periscope left / right
  Z / X         – aim crosshair left / right
  C / V         – aim crosshair up / down
  SPACE         – fire (in periscope direction)
  R             – restart
  ESC           – quit

CLI:
  python Game.py                        keyboard mode (default)
  python Game.py --uart /dev/ttyTHS0    UART physical-controls mode
  python Game.py --uart /dev/ttyTHS0 --baud 115200
"""
import sys
import math
import argparse
import pygame

from settings import (WIDTH, HEIGHT, FPS, TITLE,
                      FOV, PLANE_LEN,
                      PLAYER_MAX_HP, BULLET_DAMAGE, BULLET_HIT_RADIUS,
                      PERI_W, PERI_H, PERI_MARGIN, AIM_MAX_X, AIM_STEP,
                      ZOOM_MIN, ZOOM_MAX, ZOOM_STEP)
import map_data
from textures       import load_textures
from raycaster      import Raycaster, CUDA_AVAILABLE
from renderer       import Renderer
from player         import Player
from enemy          import Enemy
from sprites        import SpriteRenderer, Explosion
from audio          import MusicPlayer, SoundEffects
from input_handler  import InputState, KeyboardInput, UARTInput


# ---------------------------------------------------------------------------
# Camera projection helper (used for bullet → enemy hit detection)
# ---------------------------------------------------------------------------

def _cam_project(ox, oy, px, py, pa):
    """Camera-space (tx, tz) for a world point.  tz > 0 → in front of camera."""
    dx, dy     = ox - px, oy - py
    dir_x, dir_y     = math.cos(pa), math.sin(pa)
    plane_x, plane_y = -dir_y * PLANE_LEN, dir_x * PLANE_LEN
    inv_det    = 1.0 / (plane_x * dir_y - dir_x * plane_y)
    tx = inv_det * ( dir_y   * dx - dir_x   * dy)
    tz = inv_det * (-plane_y * dx + plane_x * dy)
    return tx, tz


# ---------------------------------------------------------------------------
# HUD helpers
# ---------------------------------------------------------------------------

def draw_periscope(surface, peri_surf, scan_overlay,
                   peri_raycaster, peri_renderer, peri_sprites,
                   px, py, peri_angle, player_angle,
                   aim_x, zoom, enemies, bullets, explosions, dt, small_font):
    PAD = 4

    # --- 3-D view (walls, floor, sky) ---
    wh, wt, wx, ws, zb = peri_raycaster.cast(px, py, peri_angle)
    peri_renderer.draw(peri_surf, wh, wt, wx, ws, zb, px, py, peri_angle)

    # --- sprites (enemies + bullets) ---
    peri_sprites.render(peri_surf, enemies, bullets,
                        px, py, peri_angle, zb, dt, explosions=explosions)

    # --- digital zoom: crop centre and upscale ---
    if zoom > 1.0:
        crop_w = max(1, int(PERI_W / zoom))
        crop_h = max(1, int(PERI_H / zoom))
        ox = (PERI_W - crop_w) // 2
        oy = (PERI_H - crop_h) // 2
        cropped = peri_surf.subsurface((ox, oy, crop_w, crop_h)).copy()
        scaled  = pygame.transform.scale(cropped, (PERI_W, PERI_H))
        peri_surf.blit(scaled, (0, 0))

    # --- CRT scanlines ---
    peri_surf.blit(scan_overlay, (0, 0))

    # --- zoom readout (inside viewport, bottom-right) ---
    GREEN = (0, 220, 80)
    zoom_lbl = small_font.render(f"ZOOM  {zoom:.1f}x", True, GREEN)
    peri_surf.blit(zoom_lbl, (PERI_W - zoom_lbl.get_width() - 4,
                               PERI_H - zoom_lbl.get_height() - 4))

    # --- aim reticle (horizontal offset only; vertically centred) ---
    cx = PERI_W // 2 + aim_x
    cy = PERI_H // 2
    GREEN_DIM = (0, 80, 30)

    if aim_x != 0:
        pygame.draw.circle(peri_surf, GREEN_DIM, (PERI_W // 2, cy), 3, 1)
        pygame.draw.line(peri_surf, GREEN_DIM, (PERI_W // 2, cy), (cx, cy), 1)

    r, gap, lw = 14, 6, 2
    pygame.draw.circle(peri_surf, GREEN, (cx, cy), r, lw)
    pygame.draw.line(peri_surf, GREEN, (cx - r - gap, cy), (cx - gap,     cy), lw)
    pygame.draw.line(peri_surf, GREEN, (cx + gap,     cy), (cx + r + gap, cy), lw)
    pygame.draw.line(peri_surf, GREEN, (cx, cy - r - gap), (cx, cy - gap    ), lw)
    pygame.draw.line(peri_surf, GREEN, (cx, cy + gap    ), (cx, cy + r + gap), lw)

    # --- blit to screen with border ---
    bx, by = PERI_MARGIN, PERI_MARGIN
    outer = pygame.Rect(bx - PAD, by - PAD, PERI_W + PAD * 2, PERI_H + PAD * 2)
    pygame.draw.rect(surface, (0, 40, 15), outer)
    surface.blit(peri_surf, (bx, by))
    pygame.draw.rect(surface, (0, 180, 60), outer, 2)

    # --- labels below the viewport ---
    label_y = by + PERI_H + PAD + 2
    surface.blit(small_font.render("PERISCOPE", True, (0, 180, 60)),
                 (bx, label_y))

    rel_deg = math.degrees(peri_angle - player_angle) % 360
    if rel_deg > 180:
        rel_deg -= 360
    azi = small_font.render(f"{rel_deg:+.0f}°", True, (0, 180, 60))
    surface.blit(azi, (bx + PERI_W - azi.get_width(), label_y))


def draw_hud(surface, player, n_enemies, small_font, font):
    sw, sh = surface.get_size()

    bw, bh = 200, 18
    bx, by = 20, sh - 42
    ratio   = player.hp / PLAYER_MAX_HP
    bar_col = (
        (0, 200, 0)    if ratio > 0.50 else
        (220, 140, 0)  if ratio > 0.25 else
        (220, 30,  30)
    )
    pygame.draw.rect(surface, (60, 0, 0),      (bx, by, bw, bh), border_radius=4)
    pygame.draw.rect(surface, bar_col,         (bx, by, int(bw * ratio), bh), border_radius=4)
    pygame.draw.rect(surface, (200, 200, 200), (bx, by, bw, bh), 1, border_radius=4)
    surface.blit(small_font.render(f"HP  {player.hp}", True, (255, 255, 255)),
                 (bx + 6, by + 2))

    surface.blit(font.render(f"Tanks: {n_enemies}", True, (255, 210, 60)),
                 (sw - 150, sh - 42))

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
    sw, sh = surface.get_size()
    fw, fh = 120, 80
    flash  = pygame.Surface((fw, fh), pygame.SRCALPHA)
    a      = int(200 * alpha)
    for r, col in [(fh,      (255, 140,   0, a // 3)),
                   (fh // 2, (255, 200,  50, a // 2)),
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


def draw_title_screen(surface, title_font, font, small_font, ticks: int):
    sw, sh = surface.get_size()
    surface.fill((8, 8, 12))

    # Draw a tank silhouette using basic rects (top-down view, barrel facing up)
    cx, cy = sw // 2, sh // 2 - 60
    hull_col  = (40, 65, 35)
    track_col = (28, 42, 22)
    pygame.draw.rect(surface, track_col, (cx - 54, cy - 22, 16, 44), border_radius=4)
    pygame.draw.rect(surface, track_col, (cx + 38, cy - 22, 16, 44), border_radius=4)
    pygame.draw.rect(surface, hull_col,  (cx - 38, cy - 18, 76, 36), border_radius=6)
    pygame.draw.rect(surface, (50, 80, 42), (cx - 20, cy - 12, 40, 24), border_radius=4)
    pygame.draw.rect(surface, (55, 88, 46), (cx - 3,  cy - 46,  6, 34), border_radius=3)

    # Title
    shadow = title_font.render("TANKSIM", True, (18, 38, 12))
    title  = title_font.render("TANKSIM", True, (72, 172, 58))
    tx = sw // 2 - title.get_width() // 2
    ty = sh // 5
    surface.blit(shadow, (tx + 5, ty + 5))
    surface.blit(title,  (tx,     ty))

    # Separator lines
    lw = 260
    ly = ty + title.get_height() + 14
    pygame.draw.line(surface, (45, 100, 38), (sw // 2 - lw, ly), (sw // 2 + lw, ly), 1)

    sub = small_font.render("DOOM-STYLE TANK COMBAT SIMULATOR", True, (75, 140, 65))
    surface.blit(sub, (sw // 2 - sub.get_width() // 2, ly + 8))

    # Blinking start prompt (toggle every 600 ms)
    if (ticks // 600) % 2 == 0:
        prompt = font.render("[ PRESS ENTER TO START ]", True, (130, 210, 90))
        surface.blit(prompt, (sw // 2 - prompt.get_width() // 2, sh * 3 // 4 - 18))

    quit_t = small_font.render("ESC — QUIT", True, (85, 85, 85))
    surface.blit(quit_t, (sw // 2 - quit_t.get_width() // 2, sh * 3 // 4 + 26))

    ctrl = small_font.render(
        "WASD — MOVE    Q/E — PERISCOPE    Z/X — AIM    SPACE — FIRE    F11 — FULLSCREEN",
        True, (55, 90, 50)
    )
    surface.blit(ctrl, (sw // 2 - ctrl.get_width() // 2, sh - 30))


# ---------------------------------------------------------------------------
# Game state factory
# ---------------------------------------------------------------------------

def new_game(raycaster, peri_raycaster):
    map_np, spawn, angle, enemy_spawns = map_data.pick_random()
    raycaster.update_map(map_np)
    peri_raycaster.update_map(map_np)
    player  = Player(*spawn, angle)
    enemies = [Enemy(x, y) for x, y in enemy_spawns]
    return player, enemies, [], angle


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # --- CLI ---
    ap = argparse.ArgumentParser(description="TankSim")
    ap.add_argument("--uart", metavar="PORT",
                    help="Use UART physical controls (e.g. /dev/ttyTHS0)")
    ap.add_argument("--baud", type=int, default=115200,
                    help="UART baud rate (default 115200)")
    ap.add_argument("-f", "--fullscreen", action="store_true",
                    help="Start in fullscreen mode (toggle with F11)")
    args = ap.parse_args()

    # --- pygame ---
    pygame.init()
    is_fullscreen = args.fullscreen
    _init_flags  = pygame.SCALED | (pygame.FULLSCREEN if is_fullscreen else 0)
    screen = pygame.display.set_mode((WIDTH, HEIGHT), _init_flags)
    pygame.display.set_caption(TITLE)
    clock  = pygame.time.Clock()

    font       = pygame.font.SysFont("monospace", 28, bold=True)
    small_font = pygame.font.SysFont("monospace", 16)
    title_font = pygame.font.SysFont("monospace", 90, bold=True)

    # --- main-view rendering ---
    textures    = load_textures()
    raycaster   = Raycaster(map_data.MAP_NP, WIDTH, HEIGHT)
    renderer    = Renderer(WIDTH, HEIGHT, textures)
    sprite_rend = SpriteRenderer(WIDTH, HEIGHT)

    # --- periscope rendering ---
    peri_raycaster = Raycaster(map_data.MAP_NP, PERI_W, PERI_H)
    peri_renderer  = Renderer(PERI_W, PERI_H, textures)
    peri_sprites   = SpriteRenderer(PERI_W, PERI_H)
    peri_surf      = pygame.Surface((PERI_W, PERI_H))

    # Pre-bake CRT scanline overlay (even rows darkened)
    scan_overlay = pygame.Surface((PERI_W, PERI_H), pygame.SRCALPHA)
    for y in range(0, PERI_H, 2):
        pygame.draw.line(scan_overlay, (0, 0, 0, 55), (0, y), (PERI_W, y))

    # --- input ---
    if args.uart:
        input_handler = UARTInput(args.uart, args.baud)
        print(f"[Game] UART input mode — {args.uart}")
    else:
        input_handler = KeyboardInput()
        print("[Game] Keyboard input mode")

    # --- audio ---
    music_player          = MusicPlayer()
    music_changed_for_end = False
    sfx                   = SoundEffects()

    # --- game state ---
    player, enemies, bullets, spawn_angle = new_game(raycaster, peri_raycaster)
    game_over   = False
    victory     = False
    gun_flash_t = 0.0
    on_title             = True
    title_music_started  = False

    explosions = []

    # Periscope state (independent of tank heading)
    peri_angle = spawn_angle
    peri_aim_x = 0       # pixels from viewport centre
    peri_zoom  = ZOOM_MIN

    while True:
        dt = clock.tick(FPS) / 1000.0

        # ---- input ----------------------------------------------------------
        events      = pygame.event.get()
        inp: InputState = input_handler.poll(events)

        if inp.quit:
            pygame.quit(); sys.exit()

        for ev in events:
            if ev.type == pygame.KEYDOWN and ev.key == pygame.K_F11:
                is_fullscreen = not is_fullscreen
                pygame.display.toggle_fullscreen()

        if on_title:
            if not title_music_started:
                music_player.play_background("assets/title_bgm.ogg", start=8.0)
                title_music_started = True
            if any(ev.type == pygame.KEYDOWN and ev.key in (pygame.K_RETURN, pygame.K_KP_ENTER)
                   for ev in events):
                on_title              = False
                player, enemies, bullets, spawn_angle = new_game(raycaster, peri_raycaster)
                game_over             = False
                victory               = False
                music_changed_for_end = False
                explosions            = []
                peri_angle = spawn_angle
                peri_aim_x = 0
                peri_zoom  = ZOOM_MIN
                music_player.play_background("assets/combat_bgm.ogg")
            draw_title_screen(screen, title_font, font, small_font,
                              pygame.time.get_ticks())
            pygame.display.flip()
            continue

        if inp.restart:
            on_title            = True
            title_music_started = False

        # Periscope + aim state update
        peri_angle = (peri_angle + inp.peri_delta) % math.tau
        peri_aim_x = max(-AIM_MAX_X, min(AIM_MAX_X, peri_aim_x + inp.aim_x_delta))
        peri_zoom  = max(ZOOM_MIN, min(ZOOM_MAX,
                         peri_zoom - inp.aim_y_delta * ZOOM_STEP / AIM_STEP))

        # Fire in the direction the periscope + aim crosshair is pointing
        if inp.fire and not game_over and not victory:
            fire_angle = peri_angle + math.atan(
                peri_aim_x / peri_zoom * 2.0 * PLANE_LEN / PERI_W
            )
            b = player.shoot(fire_angle)
            if b:
                bullets.append(b)
                gun_flash_t = 0.12
                sfx.shoot()

        # ---- update ---------------------------------------------------------
        if not game_over and not victory:
            prev_angle = player.angle
            player.update_differential(inp.left_tread, inp.right_tread, dt)
            peri_angle += player.angle - prev_angle

            for b in bullets[:]:
                b.update()
                if not b.alive:
                    bullets.remove(b)

            for b in bullets[:]:
                if not b.is_player and b.alive:
                    if math.hypot(b.x - player.x, b.y - player.y) < BULLET_HIT_RADIUS:
                        player.take_damage(BULLET_DAMAGE)
                        b.alive = False
                        sfx.player_hit()

            for e in enemies[:]:
                if not e.alive:
                    enemies.remove(e)
                    continue
                new_b = e.update(player.x, player.y, dt)
                if new_b:
                    bullets.append(new_b)
                    sfx.shoot()

            # Player bullet → enemy: screen-space visual hit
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
                    if not (tz_e - 0.5 <= tz_b <= tz_e + 0.5):
                        continue
                    bsx     = (WIDTH  / 2) * (1 + tx_b / tz_b)
                    esx     = (WIDTH  / 2) * (1 + tx_e / tz_e)
                    half_px = (HEIGHT / tz_e) * 0.325
                    if abs(bsx - esx) < half_px:
                        e.hp -= BULLET_DAMAGE
                        b.alive = False
                        if e.hp <= 0:
                            e.alive = False
                            explosions.append(Explosion(e.x, e.y))
                            sfx.enemy_destroyed()
                        else:
                            sfx.hit_enemy()
                        break

            explosions = [ex for ex in explosions if ex.alive]

            if not player.alive:
                game_over = True
            elif not enemies:
                victory = True

        # End-game music swap (once)
        if (game_over or victory) and not music_changed_for_end:
            music_player.play_event_music(
                "assets/defeat.ogg" if game_over else "assets/victory.ogg",
                loop=0,
            )
            music_changed_for_end = True

        # ---- render ---------------------------------------------------------
        wh, wt, wx, ws, zb = raycaster.cast(player.x, player.y, player.angle)
        renderer.draw(screen, wh, wt, wx, ws, zb, player.x, player.y, player.angle)
        sprite_rend.render(screen, enemies, bullets,
                           player.x, player.y, player.angle, zb, dt,
                           explosions=explosions)

        gun_flash_t = max(0.0, gun_flash_t - dt)
        if gun_flash_t > 0:
            draw_muzzle_flash(screen, gun_flash_t / 0.12)

        draw_crosshair(screen)

        # Periscope replaces minimap
        draw_periscope(screen, peri_surf, scan_overlay,
                       peri_raycaster, peri_renderer, peri_sprites,
                       player.x, player.y, peri_angle, player.angle,
                       peri_aim_x, peri_zoom, enemies, bullets, explosions, dt, small_font)

        draw_hud(screen, player, len(enemies), small_font, font)

        screen.blit(
            small_font.render(f"{clock.get_fps():.0f} FPS", True, (200, 200, 200)),
            (WIDTH - 80, HEIGHT - 22),
        )

        if game_over:
            draw_overlay(screen, "YOU WERE DESTROYED",
                         "R to restart  |  ESC to quit", font, (255, 70, 70))
        elif victory:
            draw_overlay(screen, "ALL ENEMIES ELIMINATED",
                         "R to restart  |  ESC to quit", font, (70, 255, 120))

        pygame.display.flip()


if __name__ == "__main__":
    main()
