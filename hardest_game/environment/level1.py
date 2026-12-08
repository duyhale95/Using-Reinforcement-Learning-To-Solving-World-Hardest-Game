"""Level 1 reinforcement learning environment."""

import math

import pygame

from .base import BLOCK_SIZE, BLUE1, BLUE2, WHITE, Direction, GameEnvironment, Point
from .enemy import Enemy


class Level1AI(GameEnvironment):

    def __init__(self, w=1320, h=720, *, render=False):
        super().__init__(1, w, h, render=render)

        self.spawnpoint_x = 128
        self.spawnpoint_y = 530

        self.food_x = 340
        self.food_y = 530

        self.reset()

    def reset(self):
        self.enemy = Enemy(640, 285, 14, 14, enemy_speed=4)
        self.enemy2 = Enemy(640, 415, 14, 14, enemy_speed=4)
        self.enemy3 = Enemy(640, 350, 14, 14, enemy_speed=4, right=False)
        self.enemy4 = Enemy(640, 480, 14, 14, enemy_speed=4, right=False)

        self.active_enemies = [self.enemy, self.enemy2, self.enemy3, self.enemy4]
        self.direction = Direction.RIGHT
        self.head = Point(self.spawnpoint_x, self.spawnpoint_y)
        self.snake = [self.head]
        self.score = 0
        self.food_x = 340
        self.food_y = 530
        self._spawn_new_food()
        self.frame_iteration = 0

        self.visited = set()
        self.reset_movement_history()

        self.steps_in_episode = 0
    def _spawn_new_food(self):

        food_sequence = [
            (340, 530),
            (340, 400),
            (704, 320),
            (896, 320),
            (914, 200),
            (1106, 200),
        ]

        if self.score < 6:
            self.food_x, self.food_y = food_sequence[self.score]
        else:

            self.food_x, self.food_y = food_sequence[-1]

        self.food = Point(self.food_x, self.food_y)
        self.food_rect = pygame.Rect(self.food_x, self.food_y, BLOCK_SIZE, BLOCK_SIZE)

    def play_step(self, action):
        self.frame_iteration += 1
        self.steps_in_episode += 1

        self.handle_events()

        old_head = self.head
        old_dist = math.sqrt((self.food.x - old_head.x)**2 + (self.food.y - old_head.y)**2)

        self._move(action)
        self.head_rect = pygame.Rect(self.head.x, self.head.y, BLOCK_SIZE, BLOCK_SIZE)
        self.snake.insert(0, Point(self.head.x, self.head.y))

        reward = -0.003
        game_over = False

        base_timeout = 1500
        checkpoint_bonus = self.score * 150
        timeout_limit = int(base_timeout + checkpoint_bonus)

        if self.frame_iteration > timeout_limit:
            game_over = True
            reward = -8
            return reward, game_over, self.score

        if self.is_collision_enemy():
            game_over = True
            reward = -12
            return reward, game_over, self.score

        if self.is_collision_wall():
            game_over = True
            reward = -6
            return reward, game_over, self.score

        if self.head_rect.colliderect(self.food_rect):
            self.score += 1

            checkpoint_reward = 60
            reward += checkpoint_reward

            if self.score >= 6:

                victory_bonus = 350
                time_bonus = max(0, (timeout_limit - self.frame_iteration) * 0.6)
                efficiency_bonus = max(0, (900 - self.steps_in_episode) * 0.25)

                total_victory_reward = victory_bonus + time_bonus + efficiency_bonus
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

        if 300 <= x <= 500 and 200 <= y <= 500:
            return 1.0
        elif 500 <= x <= 750 and 200 <= y <= 500:
            return 2.0
        elif 750 <= x <= 950 and 200 <= y <= 500:
            return 3.0
        elif 950 <= x <= 1200 and 150 <= y <= 350:
            return 5.0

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

        if min_enemy_dist >= 80:
            bonus += 0.4
        elif min_enemy_dist >= 60:
            bonus += 0.2
        elif min_enemy_dist < 40:
            bonus -= 1.5

        if avg_enemy_dist >= 100:
            bonus += 0.3
        elif avg_enemy_dist >= 80:
            bonus += 0.1

        enemy_zone_x = 600 <= self.head.x <= 700
        if enemy_zone_x and min_enemy_dist >= 70:
            bonus += 0.5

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
        for enemy in self.active_enemies:
            enemy.patrol_horizontal(345, 935)

    def draw(self):
        self.screen.fill("white")

        self.sprite_group.update()
        self.sprite_group.draw(self.screen)

        for pt in self.snake:
            pygame.draw.rect(self.screen, BLUE1, pygame.Rect(pt.x, pt.y, BLOCK_SIZE, BLOCK_SIZE))
            pygame.draw.rect(self.screen, BLUE2, pygame.Rect(pt.x+4, pt.y+4, 12, 12))

        self.enemy.draw(self.screen)
        self.enemy2.draw(self.screen)
        self.enemy3.draw(self.screen)
        self.enemy4.draw(self.screen)

        text = self.font.render(f"Checkpoint: {self.score}/6 | Steps: {self.steps_in_episode}", True, WHITE)
        self.screen.blit(text, [0, 0])

        checkpoint_progress = (self.score / 6) * 100
        progress_text = self.font.render(f"Path Progress: {checkpoint_progress:.0f}% | Sequential Training", True, WHITE)
        self.screen.blit(progress_text, [0, 30])

        if self.score < 6:
            checkpoint_names = ["Start→Up", "Up→Center", "Center→Danger", "Danger→Through", "Through→Safe", "Safe→Goal"]
            current_objective = checkpoint_names[self.score] if self.score < len(checkpoint_names) else "Complete"
            obj_text = self.font.render(f"Next: {current_objective}", True, WHITE)
            self.screen.blit(obj_text, [0, 60])
        else:
            complete_text = self.font.render("Path Complete! Victory!", True, WHITE)
            self.screen.blit(complete_text, [0, 60])

        pygame.display.update()
        self.clock.tick(60)
