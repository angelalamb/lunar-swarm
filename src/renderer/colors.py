"""
colors.py

Color palette and alpha constants for the LunarSwarm-RL renderer.

Lunar dark aesthetic: dark charcoal surface, near-black craters,
blue drones, orange blueprint/blocks, yellow comm links.
"""

# Terrain — gray lunar surface
C_BG            = (40,  40,  45)   # window background, a bit lighter gray
C_TERRAIN_PASS  = (70,  74,  80)   # slightly darker passable cell
C_TERRAIN_GRID  = (55,  58,  63)   # grid line (slightly darker than cell)
C_TERRAIN_CRAT  = (0,   0,   0)    # black impassable crater
C_WARN_A        = (90,  40,  10)   # crater warning pulse A (dark amber)
C_WARN_B        = (55,  20,  5)    # crater warning pulse B (darker amber)

# Hazards
C_SOLAR         = (255, 60,  0)    # solar overlay base colour
SOLAR_ALPHA     = 60               # keep drones visible through it

# Blueprint — orange accent only on target cells
C_BP_UNBUILT    = (255, 140, 0)    # unbuilt target cell faint fill
C_BP_BUILT      = (255, 140, 0)    # built cell solid fill
BP_UNBUILT_ALPHA = 55              # subtle — should not dominate

# Drones
C_DRONE         = (74,  144, 217)  # active drone blue
C_DRONE_DIM     = (35,  65,  100)  # disabled drone dimmed blue
C_BLOCK         = (255, 140, 0)    # carried block orange

# Communication
C_COMM          = (255, 215, 0)    # comm link yellow

# Depot
C_DEPOT         = (220, 220, 220)  # depot light gray square
C_DEPOT_TEXT    = (10,  10,  12)   # depot label text

# HUD
C_HUD_BG        = (14,  14,  16)   # HUD panel background
C_HUD_TEXT      = (180, 180, 185)  # HUD label text
C_HUD_ACCENT    = (255, 140, 0)    # HUD highlight orange
C_HUD_DIVIDER   = (40,  40,  45)   # HUD divider line

# Misc
C_WHITE         = (255, 255, 255)
C_BLACK         = (0,   0,   0)

# Layout
HUD_WIDTH       = 200
