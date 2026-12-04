"""Meter-scale kitchen in world axes. RViz and the collision grid share these solids."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Part:
    name: str
    center: tuple
    size: tuple
    color: tuple
    cylinder: bool = False
    collision: bool = True


OAK = (0.69, 0.44, 0.25)
CREAM = (0.89, 0.86, 0.78)
SAGE = (0.29, 0.47, 0.44)
STEEL = (0.63, 0.69, 0.71)
DARK = (0.12, 0.16, 0.17)
GLASS = (0.17, 0.24, 0.27)
STONE = (0.94, 0.92, 0.86)


def kitchen():
    parts = []

    def box(name, center, size, color, **opts):
        parts.append(Part(name, center, size, color, **opts))

    # Floor finish is the support plane for the mobile base.
    box("floor", (0, 0, -0.025), (3.7, 3.7, 0.04), (0.42, 0.39, 0.35), collision=False)
    for i in range(7):
        for j in range(7):
            shade = 0.71 + 0.022 * ((i + 2 * j) % 3)
            box(
                "floor_tile",
                (-1.56 + 0.52 * i, -1.56 + 0.52 * j, -0.007),
                (0.512, 0.512, 0.012),
                (shade, shade * 0.94, shade * 0.85),
                collision=False,
            )
    box("back_wall", (0, -1.81, 1.02), (3.68, 0.08, 2.04), CREAM)
    box("left_wall", (-1.81, 0, 1.02), (0.08, 3.68, 2.04), CREAM)
    for row in range(4):
        for col in range(11):
            box(
                "backsplash",
                (-1.62 + col * 0.32, -1.761, 1.00 + row * 0.14),
                (0.315, 0.018, 0.135),
                (0.74, 0.81, 0.79),
            )

    # Continuous back run with a recessed sink and a built-in oven.
    box("plinth", (0, -1.49, 0.06), (3.44, 0.47, 0.12), DARK)
    box("base_cabinets", (0, -1.49, 0.42), (3.44, 0.55, 0.68), SAGE)
    for x in (-1.385, -0.80, -0.215, 0.955, 1.48):
        width = 0.45 if x == 1.48 else 0.57
        box("drawer", (x, -1.199, 0.734), (width, 0.034, 0.185), SAGE)
        box("cupboard", (x, -1.199, 0.375), (width, 0.034, 0.505), SAGE)
        box("drawer_pull", (x, -1.16, 0.75), (0.17, 0.042, 0.021), STEEL)
    # Four slab pieces leave the sink aperture open. Basin and faucet are solid.
    for lo, hi in ((-1.74, -0.99), (-0.52, 1.74)):
        box("worktop", ((lo + hi) / 2, -1.46, 0.865), (hi - lo, 0.62, 0.07), STONE)
    for y in (-1.713, -1.207):
        box("sink_rim", (-0.755, y, 0.865), (0.47, 0.114, 0.07), STONE)
    box("sink_bowl", (-0.755, -1.46, 0.77), (0.47, 0.40, 0.022), STEEL)
    for x in (-0.982, -0.528):
        box("basin_side", (x, -1.46, 0.826), (0.017, 0.4, 0.112), STEEL)
    for y in (-1.65, -1.27):
        box("basin_side", (-0.755, y, 0.826), (0.47, 0.02, 0.112), STEEL)
    box("tap", (-0.75, -1.70, 1.03), (0.042, 0.042, 0.27), STEEL)
    box("tap_spout", (-0.75, -1.61, 1.15), (0.042, 0.195, 0.037), STEEL)
    box("hob", (0.36, -1.45, 0.915), (0.54, 0.47, 0.029), GLASS)
    for x in (0.23, 0.49):
        for y in (-1.56, -1.34):
            box("burner_ring", (x, y, 0.936), (0.176, 0.176, 0.014), STEEL, cylinder=True)
            box("burner", (x, y, 0.945), (0.145, 0.145, 0.012), DARK, cylinder=True)
    box("oven", (0.37, -1.197, 0.477), (0.57, 0.054, 0.70), STEEL)
    box("oven_glass", (0.37, -1.164, 0.435), (0.49, 0.016, 0.44), GLASS)
    box("oven_handle", (0.37, -1.134, 0.69), (0.41, 0.059, 0.029), DARK)
    for x in (0.17, 0.57):
        box("oven_knob", (x, -1.151, 0.77), (0.052, 0.039, 0.05), DARK)
    box("range_hood", (0.36, -1.53, 1.54), (0.70, 0.46, 0.095), STEEL)
    box("hood_flue", (0.36, -1.65, 1.80), (0.23, 0.20, 0.44), STEEL)
    for x in (-1.34, -0.84, -0.34, 1.14, 1.55):
        box("upper_cabinet", (x, -1.62, 1.70), (0.394 if x > 1 else 0.49, 0.30, 0.58), OAK)
        box("upper_pull", (x, -1.452, 1.47), (0.122, 0.035, 0.018), DARK)
    # Left return with full-height refrigerator, freezer drawer and side counter.
    box("fridge", (-1.49, -0.72, 0.94), (0.55, 0.77, 1.88), DARK)
    for z, h in ((0.365, 0.67), (1.295, 1.15)):
        box("fridge_door", (-1.188, -0.72, z), (0.061, 0.755, h), STEEL)
        box("fridge_handle", (-1.136, -0.45, z), (0.05, 0.035, 0.41), DARK)
    box("side_cabinet", (-1.49, 0.34, 0.43), (0.55, 1.31, 0.86), SAGE)
    box("side_worktop", (-1.46, 0.34, 0.875), (0.62, 1.35, 0.05), STONE)
    for y in (-0.14, 0.19, 0.52, 0.85):
        box("side_door", (-1.198, y, 0.47), (0.035, 0.314, 0.72), OAK)
        box("side_pull", (-1.164, y, 0.76), (0.037, 0.12, 0.018), DARK)
    box("chopping_board", (-1.43, 0.54, 0.915), (0.32, 0.40, 0.03), OAK)
    for y, h, glass in ((0.13, 0.16, (0.66, 0.42, 0.22)), (-0.02, 0.20, (0.70, 0.60, 0.36))):
        box("storage_jar", (-1.63, y, 0.90 + h / 2), (0.105, 0.105, h), glass, cylinder=True)
        box("jar_lid", (-1.63, y, 0.91 + h), (0.111, 0.111, 0.023), STEEL, cylinder=True)
    # Freestanding prep table at the open end of the room.
    tx, ty = 0.12, 1.45
    box("table_top", (tx, ty, 0.735), (1.16, 0.64, 0.05), (0.83, 0.64, 0.41))
    for dx in (-0.51, 0.51):
        for dy in (-0.25, 0.25):
            box("table_leg", (tx + dx, ty + dy, 0.355), (0.055, 0.055, 0.71), DARK)
    for dy in (-0.25, 0.25):
        box("table_apron", (tx, ty + dy, 0.68), (0.97, 0.035, 0.06), DARK)

    # Open three-tier rack faces the aisle from the end of the left counter.
    rx, ry = -1.50, 1.42
    for dx in (-0.205, 0.205):
        for dy in (-0.33, 0.33):
            box("rack_upright", (rx + dx, ry + dy, 0.74), (0.04, 0.04, 1.48), DARK)
    for z in (0.25, 0.80, 1.35):
        box("rack_shelf", (rx, ry, z), (0.45, 0.70, 0.04), STEEL)
        box("rack_front_rail", (rx + 0.2175, ry, z - 0.025), (0.015, 0.70, 0.03), (0.76, 0.36, 0.13))
    return parts


CART_START = (0.93, 0.52)
# Aisle limits for the cart center, allowing for its footprint and the furniture.
CART_MIN = (-0.82, -0.88)
CART_MAX = (1.52, 1.57)
HANDLE_Z = 0.68


def cart():
    parts = [
        Part("butcher_block", (0, 0, 0.66), (0.47, 0.37, 0.054), OAK),
        Part("cart_body", (0, 0, 0.42), (0.425, 0.325, 0.43), (0.26, 0.53, 0.80)),
        Part("lower_shelf", (0, 0, 0.15), (0.435, 0.335, 0.035), OAK),
        Part("cart_drawer", (0.004, 0.171, 0.54), (0.39, 0.025, 0.15), CREAM),
        Part("cart_pull", (0, 0.197, 0.55), (0.13, 0.035, 0.018), DARK),
    ]
    for x in (-0.173, 0.173):
        for y in (-0.128, 0.128):
            parts.append(Part("leg", (x, y, 0.148), (0.036, 0.036, 0.17), STEEL))
            parts.append(Part("caster", (x, y, 0.051), (0.073, 0.061, 0.102), DARK))
    return parts


def cart_drag_obstacles(furniture, cart_parts):
    """Aisle regions a cart center cannot enter, expanded by its footprint."""
    cart_low = np.min([np.array(p.center) - np.array(p.size) / 2 for p in cart_parts], axis=0)
    cart_high = np.max([np.array(p.center) + np.array(p.size) / 2 for p in cart_parts], axis=0)
    blocked = []
    for part in furniture:
        if not part.collision:
            continue
        lo = np.array(part.center) - np.array(part.size) / 2 - cart_high
        hi = np.array(part.center) + np.array(part.size) / 2 - cart_low
        if lo[2] <= 0 <= hi[2] and np.all(lo[:2] < CART_MAX) and np.all(hi[:2] > CART_MIN):
            blocked.append((lo[:2], hi[:2]))
    return blocked


def limit_cart_drag(start, requested, obstacles):
    """Stop at the first furniture contact, including large jumps between feedback events."""
    delta = np.clip(requested, CART_MIN, CART_MAX) - start
    length = np.linalg.norm(delta)
    if length == 0:
        return start
    end = 1.0
    for lo, hi in obstacles:
        moving = delta != 0
        if np.any(~moving & ((start <= lo) | (start >= hi))):
            continue
        t0 = (lo[moving] - start[moving]) / delta[moving]
        t1 = (hi[moving] - start[moving]) / delta[moving]
        entry = max(0.0, np.minimum(t0, t1).max())
        leave = min(end, np.maximum(t0, t1).min())
        if entry < leave:
            end = max(0.0, entry - 1e-5 / length)
    return start + end * delta


def static_voxels(grid):
    """Conservatively rasterize solid furniture; floor is a support surface."""
    occupied = np.zeros_like(grid.occupied)
    for part in kitchen():
        if not part.collision:
            continue
        center, half = np.array(part.center), np.array(part.size) / 2
        lo = np.maximum(0, np.floor((center - half - grid.minimum) / grid.resolution).astype(int))
        hi = np.minimum(grid.shape, np.ceil((center + half - grid.minimum) / grid.resolution).astype(int))
        if np.all(hi > lo):
            # Thin circular burners use their enclosing square as a conservative footprint.
            occupied[tuple(slice(a, b) for a, b in zip(lo, hi))] = True
    return occupied
