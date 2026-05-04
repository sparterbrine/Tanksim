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
BULLET_HIT_RADIUS = 1.5

# Enemies
ENEMY_SPEED          = 0.025
ENEMY_MAX_HP         = 100
ENEMY_DETECTION_RANGE = 15.0
ENEMY_SHOOT_RANGE    = 8.0
ENEMY_SHOOT_COOLDOWN = 2.5
ENEMY_TURN_SPEED     = 0.1   # radians/second (limits how fast enemy tracks player)
ENEMY_SHOT_SPREAD    = 0.35  # ±radians (~20°) of random aim error

# Textures
TEXTURE_SIZE = 64

# Colours
SKY_COLOR   = (30,  30,  55)
FLOOR_COLOR = (65,  58,  45)

# Minimap
MINIMAP_SCALE  = 6
MINIMAP_MARGIN = 10
