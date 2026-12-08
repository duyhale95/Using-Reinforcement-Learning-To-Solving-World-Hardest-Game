"""Keyboard play using the original human-mode starts, goals, and patrols."""

import pygame

from ..environment.base import load_tiles
from ..environment.levels import LEVELS

STARTS = ((128, 530), (140, 275), (675, 375))
GOALS = ((1050, 200, 50, 50), (1050, 200, 60, 120), (570, 180, 50, 50))


def play_human(level):
    index = int(level[-1]) - 1
    game = LEVELS[level]()
    enemies = game.enemies if index else game.active_enemies
    for enemy in enemies:
        enemy.enemy_speed = (3, 5, 4)[index]
    if index == 1:
        for enemy in enemies:
            if enemy.player_y == 156:
                enemy.player_y = enemy.rect2.y = 155

    pygame.display.init()
    try:
        screen = pygame.display.set_mode(game.bounds.size)
        pygame.display.set_caption(f"World's Hardest Game - Level {index + 1}")
        sprites, walls = load_tiles(index + 1, render=True)
        player = pygame.Rect(*STARTS[index], 37, 37)
        goal = pygame.Rect(GOALS[index])
        clock = pygame.time.Clock()
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return False
                if event.type == pygame.KEYDOWN and event.key in (pygame.K_ESCAPE, pygame.K_BACKSPACE):
                    return False

            keys = pygame.key.get_pressed()
            dx = 5 * (keys[pygame.K_RIGHT] - keys[pygame.K_LEFT])
            dy = 5 * (keys[pygame.K_DOWN] - keys[pygame.K_UP])
            for x, y in ((dx, 0), (0, dy)):
                candidate = player.move(x, y)
                if game.bounds.contains(candidate) and candidate.collidelist(walls) == -1:
                    player = candidate

            game._advance_enemies()
            if any(player.colliderect(enemy.rect2) for enemy in enemies):
                player.topleft = STARTS[index]
            elif player.colliderect(goal):
                return True

            screen.fill("white")
            sprites.draw(screen)
            pygame.draw.rect(screen, "red", player)
            pygame.draw.rect(screen, "red", goal, 2)
            for enemy in enemies:
                enemy.draw(screen)
            pygame.display.flip()
            clock.tick(20)
    finally:
        pygame.quit()
