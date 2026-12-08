import math

import numpy as np
import pygame
import pytest

from hardest_game.environment.base import ACTIONS, Point
from hardest_game.environment.levels import LEVELS
from hardest_game.rl.observations import encode_state


@pytest.fixture(params=LEVELS, ids=list(LEVELS))
def game(request):
    return LEVELS[request.param](render=False)


def test_headless_reset_and_cardinal_steps(game):
    spawn = game.head
    target = game.food
    assert game.collider_rects

    for action, (dx, dy) in zip(ACTIONS, ((10, 0), (0, 10), (-10, 0), (0, -10))):
        game.reset()
        assert game.head == spawn and game.food == target
        assert game.frame_iteration == game.score == 0

        reward, done, score = game.play_step(action)

        assert math.isfinite(reward)
        assert done is False
        assert type(score) is int and score == game.score == 0
        assert game.head == Point(spawn.x + dx, spawn.y + dy)
        assert game.frame_iteration == 1

    assert not pygame.display.get_init()


def test_wall_collision_ends_episode(game):
    game.head = Point(0, 0)
    game.snake = [game.head]

    reward, done, score = game.play_step(ACTIONS[2])

    assert done is True
    assert math.isfinite(reward) and reward < 0
    assert score == game.score == 0


@pytest.mark.parametrize(
    ("level", "previous_score", "winning_score"),
    [("Level1", 5, 6), ("Level2", 5, 6), ("Level3", 0, 10)],
)
def test_final_checkpoint_ends_episode(level, previous_score, winning_score):
    game = LEVELS[level](render=False)
    game.score = previous_score
    game.food = Point(game.head.x + 10, game.head.y)
    game.food_rect.topleft = game.food

    reward, done, score = game.play_step(ACTIONS[0])

    assert done is True
    assert math.isfinite(reward) and reward > 0
    assert score == game.score == winning_score


def test_observation_contract_and_heading(game):
    for action in ACTIONS:
        game.reset()
        game.play_step(action)
        state = encode_state(game)

        assert state.shape == (22,)
        assert state.dtype == np.float32
        assert np.isfinite(state).all()
        assert np.isin(state[:12], (0, 1)).all()
        np.testing.assert_array_equal(state[4:8], action)
        assert (state >= 0).all()
        assert (np.delete(state, 16) <= 1).all()
        assert state[16] <= 2
        assert state[19] >= np.float32(0.2)
        assert state[21] in (np.float32(0.5), np.float32(0.8))
