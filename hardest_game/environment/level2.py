"""Level 2 reinforcement learning environment."""

import math

import pygame

from .base import BLOCK_SIZE, BLUE1, BLUE2, WHITE, Direction, GameEnvironment, Point
from .enemy import Enemy


class Level2AI(GameEnvironment):

    def __init__(self, w=1320, h=720, *, render=False):
        super().__init__(2, w, h, render=render)

        self.spawnpoint_x = 260
        self.spawnpoint_y = 332
        self.food_x = 300
        self.food_y = 404

        self.reset()

    def reset(self):
        self.direction = Direction.RIGHT

        self.enemies = [
            Enemy(350, 156, 14, 14, 5, (0, 0, 255)),
            Enemy(414, 484, 14, 14, 5, (0, 0, 255)),
            Enemy(478, 156, 14, 14, 5, (0, 0, 255), False),
            Enemy(542, 484, 14, 14, 5, (0, 0, 255), False),
            Enemy(606, 156, 14, 14, 5, (0, 0, 255), False),
            Enemy(670, 484, 14, 14, 5, (0, 0, 255), False),
            Enemy(734, 156, 14, 14, 5, (0, 0, 255), False),
            Enemy(798, 484, 14, 14, 5, (0, 0, 255), False),
            Enemy(862, 156, 14, 14, 5, (0, 0, 255), False),
            Enemy(926, 484, 14, 14, 5, (0, 0, 255), False),
            Enemy(990, 156, 14, 14, 5, (0, 0, 255), False),
            Enemy(1054, 484, 14, 14, 5, (0, 0, 255), False),
        ]

        self.set_enemy_speeds(2)
        self.head = Point(self.spawnpoint_x, self.spawnpoint_y)
        self.snake = [self.head]
        self.score = 0
        self.food_x = 300
        self.food_y = 436
        self._spawn_new_food()
        self.frame_iteration = 0
        self.visited = set()
        self.reset_movement_history()

    def set_enemy_speeds(self, speed=2):
        for enemy in self.enemies:
            enemy.enemy_speed = speed

    def _spawn_new_food(self):

        food_sequence = [
            (340, 404),
            (512, 436),
            (772, 372),
            (896, 355),
            (1006, 340),
            (1138, 285),
        ]

        if self.score < len(food_sequence):
            self.food_x, self.food_y = food_sequence[self.score]
        else:

            self.food_x, self.food_y = food_sequence[-1]

        self.food = Point(self.food_x, self.food_y)
        self.food_rect = pygame.Rect(self.food_x, self.food_y, BLOCK_SIZE, BLOCK_SIZE)

    def play_step(self, action):
        self.frame_iteration += 1

        self.handle_events()

        old_head = self.head
        old_dist = math.sqrt((self.food.x - old_head.x)**2 + (self.food.y - old_head.y)**2)

        self._move(action)
        self.head_rect = pygame.Rect(self.head.x, self.head.y, BLOCK_SIZE, BLOCK_SIZE)
        self.snake.insert(0, Point(self.head.x, self.head.y))

        reward = -0.001
        game_over = False

        base_timeout = 3000
        checkpoint_bonus = self.score * 200
        max_timeout = int(base_timeout + checkpoint_bonus)

        if self.frame_iteration > max_timeout:
            game_over = True
            reward = -30
            return reward, game_over, self.score

        enemy_collision, min_enemy_dist = self._check_enemy_collision_with_distance()
        if enemy_collision:
            game_over = True
            reward = -20
            return reward, game_over, self.score

        if self.is_collision():
            game_over = True
            reward = -25
            return reward, game_over, self.score

        if self.head_rect.colliderect(self.food_rect):
            self.score += 1

            checkpoint_reward = 100
            reward += checkpoint_reward

            if self.score >= 6:

                self.score = 6

                victory_bonus = 500
                time_bonus = max(0, (max_timeout - self.frame_iteration) * 0.8)
                efficiency_bonus = max(0, (1200 - self.frame_iteration) * 0.3)
                survival_bonus = 150

                total_victory_reward = victory_bonus + time_bonus + efficiency_bonus + survival_bonus
                reward += total_victory_reward
                game_over = True
                self.snake.pop()
                return reward, game_over, self.score
            else:

                self._spawn_new_food()
                self.snake.pop()
        else:
            self.snake.pop()

        new_dist = math.sqrt((self.food.x - self.head.x)**2 + (self.food.y - self.head.y)**2)

        if new_dist < old_dist:
            progress_reward = min(5.0, (old_dist - new_dist) / 10.0)
            reward += progress_reward
        else:
            retreat_penalty = -min(0.5, (new_dist - old_dist) / 50.0)
            reward += retreat_penalty

        pos_key = (int(self.head.x / 40), int(self.head.y / 40))
        if pos_key not in self.visited:
            reward += 0.2
            self.visited.add(pos_key)
        elif len(self.visited) > 20:
            reward -= 0.1

        danger_bonus = self._calculate_danger_awareness_bonus(min_enemy_dist)
        reward += danger_bonus

        self.track_movement()
        if self._is_oscillating():
            reward -= 1.5

        if self.head == old_head:
            reward -= 2.0

        safe_bonus = self._calculate_safe_positioning_bonus()
        reward += safe_bonus

        self._advance_enemies()
        if self.render:
            self.draw()
        return reward, game_over, self.score

    def _check_enemy_collision_with_distance(self):
        head_rect = pygame.Rect(self.head.x, self.head.y, BLOCK_SIZE, BLOCK_SIZE)

        min_distance = float('inf')
        collision = False

        for enemy in self.enemies:
            if head_rect.colliderect(enemy.rect2):
                collision = True

            dist = math.sqrt((enemy.rect2.centerx - self.head.x)**2 +
                           (enemy.rect2.centery - self.head.y)**2)
            min_distance = min(min_distance, dist)

        return collision, min_distance

    def _calculate_danger_awareness_bonus(self, min_enemy_dist):
        if min_enemy_dist == float('inf'):
            return 0

        if 80 <= min_enemy_dist <= 120:
            return 0.3
        elif 50 <= min_enemy_dist < 80:
            return 0.1
        elif min_enemy_dist < 40:
            return -0.5
        elif min_enemy_dist > 200:
            return -0.1

        return 0

    def _is_oscillating(self):
        if len(self.movement_history) < 6:
            return False

        recent_moves = list(self.movement_history)[-6:]

        if (recent_moves[0] == recent_moves[2] == recent_moves[4] and
            recent_moves[1] == recent_moves[3] == recent_moves[5] and
            recent_moves[0] != recent_moves[1]):
            return True

        return self.reversed_direction()

    def _calculate_safe_positioning_bonus(self):
        head_x, head_y = self.head.x, self.head.y

        dist_to_left = head_x
        dist_to_right = self.w - head_x
        dist_to_top = head_y
        dist_to_bottom = self.h - head_y

        min_boundary_dist = min(dist_to_left, dist_to_right, dist_to_top, dist_to_bottom)

        if 100 <= min_boundary_dist <= 200:
            return 0.1
        elif min_boundary_dist < 50:
            return -0.2

        return 0

    def is_collision_enemy(self):
        head_rect = pygame.Rect(self.head.x, self.head.y, BLOCK_SIZE, BLOCK_SIZE)

        for enemy in self.enemies:
            if head_rect.colliderect(enemy.rect2):
                return True
        return False

    def is_collision(self, pt=None):
        return self.is_collision_wall(pt) or (pt is None and self.is_collision_enemy())

    def _advance_enemies(self):
        for enemy in self.enemies:
            enemy.patrol_vertical(155, 484)

    def draw(self):
        self.screen.fill("white")
        self.sprite_group.update()
        self.sprite_group.draw(self.screen)
        for pt in self.snake:
            pygame.draw.rect(self.screen, BLUE1, pygame.Rect(pt.x, pt.y, BLOCK_SIZE, BLOCK_SIZE))
            pygame.draw.rect(self.screen, BLUE2, pygame.Rect(pt.x+4, pt.y+4, 12, 12))

        for enemy in self.enemies:
            enemy.draw(self.screen)

        text = self.font.render(f"Level 2 - Checkpoint: {self.score}/6 | 12 Enemies", True, WHITE)
        self.screen.blit(text, [0, 0])

        checkpoint_progress = (self.score / 6) * 100
        progress_text = self.font.render(f"Level 2 Progress: {checkpoint_progress:.0f}% | Advanced Training", True, WHITE)
        self.screen.blit(progress_text, [0, 30])

        if self.score < 6:
            checkpoint_names = [
                "Goal→Danger", "Danger→Navigate", "Navigate→High Risk",
                "Risk→Upper Safe", "Safe→Return", "Return→Complete"
            ]
            current_objective = checkpoint_names[self.score] if self.score < len(checkpoint_names) else "Complete"
            obj_text = self.font.render(f"Next: {current_objective} | Enemies: {len(self.enemies)}", True, WHITE)
            self.screen.blit(obj_text, [0, 60])
        else:
            complete_text = self.font.render("Level 2 Complete! Master Level!", True, WHITE)
            self.screen.blit(complete_text, [0, 60])

        frame_text = self.font.render(f"Frame: {self.frame_iteration} | Difficulty: HARD", True, WHITE)
        self.screen.blit(frame_text, [0, 90])

        pygame.display.update()
        self.clock.tick(60)
