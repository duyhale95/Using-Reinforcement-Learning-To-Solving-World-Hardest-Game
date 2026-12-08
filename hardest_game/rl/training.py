"""Single-level training and experiment persistence."""

import json
from datetime import datetime

import pygame

from ..environment.levels import LEVELS
from ..paths import atomic_output
from .agent import AdvancedAgent
from .evaluation import evaluate
from .reporting import plot_results


def shape_reward(reward, score, step, done):
    shaped = reward
    if reward > 0:
        shaped += score * 0.5
        if step < 50:
            shaped += 2
        elif step < 100:
            shaped += 1
    if step > 200 and score == 0:
        shaped -= 0.1
    if done:
        if score >= 6:
            shaped += 10
        elif score >= 4:
            shaped += 5
        elif score >= 2:
            shaped += 2
    return shaped


def train_episode(agent, game):
    game.reset()
    state = agent.get_state(game)
    episode = []
    done = False
    while not done:
        action = agent.get_action(state, game_state=game)
        reward, done, score = game.play_step(action)
        next_state = agent.get_state(game)
        step = len(episode) + 1
        transition = (state, action, shape_reward(reward, score, step, done), next_state, done)
        agent.remember(transition)
        episode.append(transition)
        if step % 2 == 0:
            agent.train_replay(32)
        state = next_state

    agent.remember_success(episode, score)
    agent.train_replay(128)
    agent.n_games += 1
    return score


def train(level, algorithm, episodes, eval_interval, eval_games, output, *, render=False):
    name = f"{algorithm}_{level}"
    checkpoints, replay, results = (output / folder for folder in ("checkpoints", "replay", "results"))
    for directory in (checkpoints, replay, results):
        directory.mkdir(parents=True, exist_ok=True)
    checkpoint = checkpoints / f"{name}.pth"
    experiences = replay / f"{name}.pkl"
    log_file = results / f"{name}_results.json"
    best_file = results / f"{name}_best_stats.json"
    agent = AdvancedAgent(algorithm)
    if checkpoint.is_file():
        agent.load_model(checkpoint)
        if experiences.is_file():
            agent.load_experience(experiences)
    history = read_json(log_file)
    if history and history["final_episode"] != agent.n_games:
        raise ValueError(f"Episode count differs between {log_file} and {checkpoint}")
    best = read_json(best_file)
    best_rate = best.get("best_win_rate", 0)
    start = agent.n_games
    scores = history.get("episode_scores", [])
    evaluations = history.get("evaluation_results", [])
    win_rate = evaluations[-1]["win_rate"] if evaluations else 0

    try:
        game = LEVELS[level](render=render)
        for number in range(start + 1, start + episodes + 1):
            scores.append(train_episode(agent, game))
            if number % 100 == 0:
                agent.decay_epsilon(win_rate)
                recent = scores[-100:]
                print(f"Episode {number} | mean score {sum(recent) / len(recent):.2f} | epsilon {agent.epsilon:.3f}")
            scheduled = number % eval_interval == 0
            if not scheduled and number != start + episodes:
                continue

            metrics = evaluate(agent, level, max(eval_games, 20))
            metrics["episode"] = number
            evaluations.append(metrics)
            win_rate = metrics["win_rate"]
            print(f"Episode {number} | {metrics['games_won']}/{metrics['total_games']} wins | "
                  f"mean score {metrics['avg_score']:.2f}")
            improved = win_rate > best_rate
            if improved:
                best_rate = win_rate
                best = {
                    "best_win_rate": win_rate, "best_model_episode": number,
                    "algorithm": algorithm, "level_name": level,
                    "timestamp": datetime.now().isoformat(),
                    **{key: metrics[key] for key in ("avg_score", "games_won", "total_games")},
                }
                agent.save_model(checkpoints / f"{name}_BEST.pth")
                agent.save_experience(replay / f"{name}_BEST.pkl")
                write_json(best_file, best)

            stop = improved and win_rate >= 0.6
            if scheduled and number % max(eval_interval // 2, 100) == 0 and not stop:
                agent.soft_update_target()

            agent.save_model(checkpoint)
            agent.save_experience(experiences)
            latest = {
                "algorithm": algorithm, "level": level, "episode_scores": scores,
                "evaluation_results": evaluations, "total_episodes": episodes,
                "start_episode": start, "final_episode": number,
                "best_win_rate": best_rate, "best_model_episode": best.get("best_model_episode", 0),
            }
            write_json(log_file, latest)
            if stop:
                break
    finally:
        if render:
            pygame.quit()
    plot_results(latest, output / "plots" / f"{name}_training.png")
    print(f"Results saved to {log_file}")
    return latest


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def write_json(path, data):
    with atomic_output(path) as file:
        file.write((json.dumps(data, indent=2) + "\n").encode("utf-8"))
