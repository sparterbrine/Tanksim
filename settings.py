import math

WIDTH  = 1280
HEIGHT = 720
HALF_W = WIDTH  // 2
HALF_H = HEIGHT // 2
FPS    = 60
TITLE  = "TankSim – CUDA Raycaster"

# Raycasting
FOV       = math.radians(66)
HALF_FOV  = FOV / 2
NUM_RAYS  = WIDTH
PLANE_LEN = math.tan(HALF_FOV)   # camera-plane half-width
MAX_STEPS = 64                    # DDA iteration cap

# Player
PLAYER_SPEED     = 0.06
PLAYER_ROT_SPEED = 0.035
PLAYER_MAX_HP    = 100
SHOOT_COOLDOWN   = 0.5            # seconds between shots

# Bullets
BULLET_SPEED      = 0.20
BULLET_DAMAGE     = 25
BULLET_HIT_RADIUS = .3

# Enemies
ENEMY_SPEED          = 0.05
ENEMY_MAX_HP         = 100
ENEMY_DETECTION_RANGE = 25.0
ENEMY_SHOOT_RANGE    = 15.0
ENEMY_SHOOT_COOLDOWN = 2.5
ENEMY_TURN_SPEED     = 0.5   # radians/second (limits how fast enemy tracks player)
ENEMY_SHOT_SPREAD    = 0.35  # ±radians (~20°) of random aim error

# Textures
TEXTURE_SIZE = 64

# Colours
SKY_COLOR   = (30,  30,  55)
FLOOR_COLOR = (65,  58,  45)

# Minimap (kept for reference; replaced by periscope in gameplay)
MINIMAP_SCALE  = 6
MINIMAP_MARGIN = 10

# Periscope viewport
PERI_W         = 320          # pixels wide
PERI_H         = 200          # pixels tall
PERI_MARGIN    = 10           # screen margin from top-left
PERI_ROT_SPEED = 0.030        # radians per keyboard hold-frame
AIM_STEP       = 4            # pixels per key-hold-frame (keyboard) or encoder click (UART)
AIM_MAX_X      = 120          # max horizontal aim offset from center (px)
AIM_MAX_Y      = 75           # kept for UART input clamping (encoder used for zoom)

ZOOM_MIN  = 1.0
ZOOM_MAX  = 4.0
ZOOM_STEP = 0.1               # zoom change per AIM_STEP unit of input
