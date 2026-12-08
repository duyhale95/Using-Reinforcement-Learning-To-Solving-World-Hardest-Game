"""Greedy rollouts shared by evaluation and rendered agent play."""

from statistics import mean

import pygame

from ..environment.levels import LEVELS, WIN_SCORES


def evaluate(agent, level, games, *, render=False, record=None):
    scores = []
    win_steps = []
    previous_mode = agent.model.training
    agent.model.eval()
    writer = None
    try:
        if record is not None:
            import cv2

        # Only the first rollout needs a window, even when playing many games.
        first = LEVELS[level](render=render or record is not None)
        headless = LEVELS[level]() if games > 1 else None
        for index in range(games):
            game = first if index == 0 else headless
            game.reset()
            if index == 0 and record is not None:
                record.parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(str(record), cv2.VideoWriter_fourcc(*"mp4v"), 60, (game.w, game.h))
                if not writer.isOpened():
                    raise OSError(f"Could not open video writer for {record}")
            for steps in range(1, 1002):
                action = agent.get_action(agent.get_state(game), training=False)
                _, done, score = game.play_step(action)
                if done and game.render:
                    game.draw()
                if index == 0 and writer is not None:
                    rgb = pygame.surfarray.array3d(game.screen).transpose(1, 0, 2)
                    writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                if done:
                    break
            scores.append(score)
            if score >= WIN_SCORES[level]:
                win_steps.append(steps)
    finally:
        agent.model.train(previous_mode)
        if writer is not None:
            writer.release()
        if render or record is not None:
            pygame.quit()

    return {
        "level": level,
        "algorithm": agent.algorithm,
        "games_won": len(win_steps),
        "total_games": games,
        "total_scores": scores,
        "steps_to_win": win_steps,
        "avg_score": mean(scores),
        "avg_steps_when_won": mean(win_steps) if win_steps else 0,
        "win_rate": len(win_steps) / games,
    }
