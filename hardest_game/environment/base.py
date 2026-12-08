"""Shared tile loading, movement, and wall geometry."""

from collections import deque, namedtuple
from enum import Enum

import pygame
from pytmx import TiledMap
from pytmx.util_pygame import load_pygame

from ..paths import ASSETS


class Direction(Enum):
    RIGHT = 1
    LEFT = 2
    UP = 3
    DOWN = 4


Point = namedtuple("Point", "x y")
DIRECTIONS = (Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP)
OFFSETS = ((1, 0), (0, 1), (-1, 0), (0, -1))
ACTIONS = tuple(tuple(int(i == j) for j in range(4)) for i in range(4))
BLOCK_SIZE = 32
SPEED = 10
WHITE = (255, 255, 255)
RED = (200, 0, 0)
BLUE1 = (0, 0, 255)
BLUE2 = (0, 100, 255)


class Tile(pygame.sprite.Sprite):
    def __init__(self, position, image):
        super().__init__()
        self.image = image
        self.rect = image.get_rect(topleft=position)


def load_tiles(level, render):
    path = str(ASSETS / "Tiles" / f"level{level}.tmx")
    tilemap = load_pygame(path) if render else TiledMap(path)
    sprites = pygame.sprite.Group()
    walls = []
    width, height = tilemap.tilewidth, tilemap.tileheight
    for index in tilemap.visible_tile_layers:
        layer = tilemap.layers[index]
        if layer.name.lower() == "wall":
            walls.extend(
                pygame.Rect(x * width, y * height, width, height)
                for x, y, gid in layer if gid
            )
        if render:
            sprites.add(*(Tile((x * width, y * height), image) for x, y, image in layer.tiles() if image is not None))
    return sprites, walls


class GameEnvironment:
    def __init__(self, level, width, height, *, render):
        self.w, self.h = width, height
        self.render = render
        self.bounds = pygame.Rect(0, 0, width, height)
        if render:
            pygame.display.init()
            pygame.font.init()
            self.screen = pygame.display.set_mode((width, height))
            pygame.display.set_caption(f"World's Hardest Game - Level {level}")
            self.font = pygame.font.Font(str(ASSETS / "arial.ttf"), 25)
            self.clock = pygame.time.Clock()
        self.sprite_group, self.collider_rects = load_tiles(level, render)

    def handle_events(self):
        if self.render and any(event.type == pygame.QUIT for event in pygame.event.get()):
            raise KeyboardInterrupt

    def _move(self, action):
        try:
            index = ACTIONS.index(tuple(action))
        except ValueError:
            raise ValueError("Expected a four-element one-hot action") from None
        self.direction = DIRECTIONS[index]
        dx, dy = OFFSETS[index]
        self.head = Point(self.head.x + dx * SPEED, self.head.y + dy * SPEED)

    def is_collision_wall(self, point=None):
        point = self.head if point is None else point
        rect = pygame.Rect(point.x, point.y, BLOCK_SIZE, BLOCK_SIZE)
        return (
            not self.bounds.contains(rect)
            or point in self.snake[1:]
            or rect.collidelist(self.collider_rects) != -1
        )

    def reset_movement_history(self):
        self.movement_history = deque(maxlen=10)
        self.previous_head = self.head

    def track_movement(self):
        dx = self.head.x - self.previous_head.x
        dy = self.head.y - self.previous_head.y
        if dx:
            move = (1 if dx > 0 else -1, 0)
        else:
            move = (0, (1 if dy > 0 else -1) if dy else 0)
        self.movement_history.append(move)
        self.previous_head = self.head

    def reversed_direction(self):
        latest = self.movement_history[-1]
        previous = self.movement_history[-2]
        return latest != (0, 0) and latest == (-previous[0], -previous[1])
