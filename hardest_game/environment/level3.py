"""Level 3 reinforcement learning environment."""

import math

import pygame

from .base import BLOCK_SIZE, BLUE1, BLUE2, RED, WHITE, Direction, GameEnvironment, Point
from .enemy import Enemy


class Level3AI(GameEnvironment):

    def __init__(self, w=1320, h=720, *, render=False):
        super().__init__(3, w, h, render=render)

        self.spawnpoint_x = 675
        self.spawnpoint_y = 375

        self.food_x = 590
        self.food_y = 210

        self.reset()

    def reset(self):
        self.enemies = [
            Enemy(608, 285, 14, 14, direction=1),
            Enemy(608, 415, 14, 14, direction=4),
            Enemy(672, 480, 14, 14, direction=3),
            Enemy(800, 480, 14, 14, direction=2),
            Enemy(800, 350, 14, 14, direction=2),
            Enemy(736, 285, 14, 14, direction=1)
        ]
        self.set_enemy_speeds()

        self.active_enemies = self.enemies

        self.direction = Direction.RIGHT
        self.head = Point(self.spawnpoint_x, self.spawnpoint_y)
        self.snake = [self.head]
        self.score = 0
        self._place_food()
        self.frame_iteration = 0

        self.visited = set()
        self.reset_movement_history()

        self.steps_in_episode = 0

    def _place_food(self):
        self.food = Point(self.food_x, self.food_y)
        self.food_rect = pygame.Rect(self.food_x, self.food_y, BLOCK_SIZE, BLOCK_SIZE)

    def set_enemy_speeds(self):
        for enemy in self.enemies:
            enemy.enemy_speed = 5

    def play_step(self, action):
        self.frame_iteration += 1
        self.steps_in_episode += 1

        self.handle_events()

        old_head = self.head
        old_dist = math.sqrt((self.food.x - old_head.x)**2 + (self.food.y - old_head.y)**2)

        self._move(action)
        self.head_rect = pygame.Rect(self.head.x, self.head.y, BLOCK_SIZE, BLOCK_SIZE)
        self.snake.insert(0, Point(self.head.x, self.head.y))

        reward = -0.0025
        game_over = False

        base_timeout = 650
        distance_factor = old_dist / 200
        timeout_limit = int(base_timeout + distance_factor)

        if self.frame_iteration > timeout_limit:
            game_over = True
            reward = -8
            return reward, game_over, self.score

        if self.is_collision_enemy():
            game_over = True
            reward = -11
            return reward, game_over, self.score

        if self.is_collision_wall():
            game_over = True
            reward = -6
            return reward, game_over, self.score

        if self.head_rect.colliderect(self.food_rect):
            self.score += 10

            base_reward = 190
            time_bonus = max(0, (timeout_limit - self.frame_iteration) * 0.2)
            efficiency_bonus = max(0, (600 - self.steps_in_episode) * 0.1)
            survival_bonus = 45

            total_reward = base_reward + time_bonus + efficiency_bonus + survival_bonus
            reward = total_reward
            game_over = True
            self.snake.pop()
            return reward, game_over, self.score
        else:
            self.snake.pop()

        new_dist = math.sqrt((self.food.x - self.head.x)**2 + (self.food.y - self.head.y)**2)

        if new_dist < old_dist:
            progress_ratio = (old_dist - new_dist) / max(old_dist, 1)
            progress_reward = progress_ratio * 6.0
            reward += progress_reward
        else:
            retreat_ratio = (new_dist - old_dist) / max(old_dist, 1)
            retreat_penalty = retreat_ratio * 1.0
            reward -= retreat_penalty

        grid_size = 100
        pos_key = (int(self.head.x / grid_size), int(self.head.y / grid_size))


        if pos_key not in self.visited:
            exploration_bonus = 0.8
            reward += exploration_bonus
            self.visited.add(pos_key)

        checkpoint_bonus = self._get_checkpoint_bonus()
        reward += checkpoint_bonus

        if self.head == old_head:
            reward -= 4.0

        self.track_movement()
        if len(self.movement_history) >= 4 and self.reversed_direction():
            reward -= 2.5

        enemy_bonus = self._get_enemy_awareness_bonus()
        reward += enemy_bonus

        self._advance_enemies()
        if self.render:
            self.draw()
        return reward, game_over, self.score

    def _get_checkpoint_bonus(self):
        x, y = self.head.x, self.head.y

        if 300 <= x <= 580 and 200 <= y <= 500:
            return 1.0
        elif 580 <= x <= 650 and 280 <= y <= 420:
            return 2.0
        elif 650 <= x <= 750 and 280 <= y <= 500:
            return 1.5
        elif 750 <= x <= 850 and 280 <= y <= 500:
            return 2.5
        elif 500 <= x <= 650 and 200 <= y <= 300:
            return 3.0

        return 0.0

    def _get_enemy_awareness_bonus(self):
        enemy_distances = []
        for enemy in self.active_enemies:
            enemy_dist = math.sqrt((self.head.x - enemy.rect2.centerx)**2 +
                                 (self.head.y - enemy.rect2.centery)**2)
            enemy_distances.append(enemy_dist)

        if not enemy_distances:
            return 0.0

        min_enemy_dist = min(enemy_distances)
        avg_enemy_dist = sum(enemy_distances) / len(enemy_distances)

        bonus = 0.0

        if min_enemy_dist >= 75:
            bonus += 0.35
        elif min_enemy_dist >= 55:
            bonus += 0.2
        elif min_enemy_dist < 40:
            bonus -= 1.2

        if avg_enemy_dist >= 95:
            bonus += 0.25
        elif avg_enemy_dist >= 75:
            bonus += 0.15

        in_left_danger = 580 <= self.head.x <= 630 and 270 <= self.head.y <= 430
        in_right_danger = 780 <= self.head.x <= 820 and 340 <= self.head.y <= 490

        if (in_left_danger or in_right_danger) and min_enemy_dist >= 65:
            bonus += 0.4

        return bonus

    def is_collision_enemy(self):
        head_rect = pygame.Rect(self.head.x, self.head.y, BLOCK_SIZE, BLOCK_SIZE)
        for enemy in self.active_enemies:
            if enemy.enemy_speed > 0 and head_rect.colliderect(enemy.rect2):
                return True
        return False

    def is_collision(self, pt=None):
        return self.is_collision_wall(pt)

    def _advance_enemies(self):
        for enemy in self.enemies:
            enemy.patrol_rectangle(608, 800, 285, 480)

    def draw(self):
        self.screen.fill("white")

        self.sprite_group.update()
        self.sprite_group.draw(self.screen)

        for pt in self.snake:
            pygame.draw.rect(self.screen, BLUE1, pygame.Rect(pt.x, pt.y, BLOCK_SIZE, BLOCK_SIZE))
            pygame.draw.rect(self.screen, BLUE2, pygame.Rect(pt.x+4, pt.y+4, 12, 12))

        pygame.draw.rect(self.screen, RED, pygame.Rect(self.food.x, self.food.y, BLOCK_SIZE, BLOCK_SIZE))

        for enemy in self.enemies:
            enemy.draw(self.screen)

        text = self.font.render(f"Score: {self.score} | Steps: {self.steps_in_episode} | {len(self.active_enemies)} Pattern Enemies", True, WHITE)
        self.screen.blit(text, [0, 0])

        progress = min(100, (self.frame_iteration / 650) * 100)
        progress_text = self.font.render(f"Progress: {progress:.1f}%", True, WHITE)
        self.screen.blit(progress_text, [0, 30])

        pygame.display.update()
        self.clock.tick(60)
