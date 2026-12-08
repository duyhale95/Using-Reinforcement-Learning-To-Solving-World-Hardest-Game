"""The 22 float32 features consumed by historical policies."""

import math

import numpy as np

from ..environment.base import DIRECTIONS, OFFSETS, Point

PROBE_DISTANCE = 20


def probe_collisions(game):
    x, y = game.head
    return [
        game.is_collision(Point(x + dx * PROBE_DISTANCE, y + dy * PROBE_DISTANCE))
        for dx, dy in OFFSETS
    ]


def encode_state(game):
    x, y = game.head
    dx, dy = game.food.x - x, game.food.y - y
    dangers = probe_collisions(game)
    enemies = game.active_enemies if hasattr(game, "active_enemies") else game.enemies
    positions = [enemy.rect2.center for enemy in enemies]
    closest = min((math.hypot(ex - x, ey - y) for ex, ey in positions), default=200.0)
    nearby = sum(abs(ex - x) < 60 and abs(ey - y) < 60 for ex, ey in positions)
    ux, uy = int(np.sign(dx)), int(np.sign(dy))
    blocked_probes = sum(
        game.is_collision(Point(x + i * ux * PROBE_DISTANCE, y + i * uy * PROBE_DISTANCE))
        for i in range(1, min((abs(dx) + abs(dy)) // PROBE_DISTANCE, 5))
    )
    open_neighbors = sum(
        not game.is_collision(Point(x + ox * PROBE_DISTANCE, y + oy * PROBE_DISTANCE))
        for ox in (-1, 0, 1)
        for oy in (-1, 0, 1)
    )
    hx, hy = OFFSETS[DIRECTIONS.index(game.direction)]

    return np.asarray([
        *dangers,
        *(game.direction == direction for direction in DIRECTIONS),
        dx < 0, dx > 0, dy < 0, dy > 0,
        min(abs(dx) / 1000, 1),
        min(abs(dy) / 500, 1),
        min(math.hypot(dx, dy) / 500, 1),
        min(game.score / 6, 1),
        min(closest, 200) / 100,
        min(nearby / 4, 1),
        1 - sum(dangers) / 4,
        max(0, 1 - 0.2 * blocked_probes),
        open_neighbors / 9,
        0.8 if dx * hx + dy * hy > 0 else 0.5,
    ], dtype=np.float32)
