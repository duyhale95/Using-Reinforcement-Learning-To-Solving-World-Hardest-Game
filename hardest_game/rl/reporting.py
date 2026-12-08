"""Regenerate an experiment plot from its JSON results."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def plot_results(results, output):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    score_axis, win_axis, average_axis, steps_axis = axes.flat
    fig.suptitle(f"{results['algorithm']} ? {results['level']}")
    scores = results["episode_scores"]
    evaluations = results["evaluation_results"]
    episodes = [entry["episode"] for entry in evaluations]
    # The JSON score array ends at final_episode and may cover earlier sessions.
    end = results["final_episode"]
    score_episodes = range(end - len(scores) + 1, end + 1)
    score_axis.plot(score_episodes, scores, alpha=0.45, label="Episode score")
    if len(scores) >= 100:
        rolling = np.convolve(scores, np.ones(100) / 100, mode="valid")
        score_axis.plot(score_episodes[99:], rolling, label="100-episode mean")
    score_axis.legend()
    win_axis.plot(episodes, [entry["win_rate"] for entry in evaluations], "o-")
    win_axis.set_ylim(0, 1)
    average_axis.plot(episodes, [entry["avg_score"] for entry in evaluations], "o-")
    wins = [entry for entry in evaluations if entry["games_won"] > 0]
    steps_axis.plot([entry["episode"] for entry in wins], [entry["avg_steps_when_won"] for entry in wins], "o-")
    for axis, title in zip(axes.flat, ("Training score", "Evaluation win rate", "Mean evaluation score", "Mean steps per win")):
        axis.set(title=title, xlabel="Episode")
        axis.grid(alpha=0.25)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(output, dpi=150)
    finally:
        plt.close(fig)
