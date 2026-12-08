"""Dueling Q networks, epsilon-greedy actions, and mixed experience replay."""

import pickle
import random
from collections import deque

import torch

from ..environment.base import ACTIONS
from ..paths import atomic_output, project_path
from .model import Linear_QNet
from .observations import encode_state, probe_collisions
from .updates import QTrainer

ALGORITHMS = ("DQN", "Double_DQN")


class AdvancedAgent:
    def __init__(self, algorithm="DQN"):
        if algorithm not in ALGORITHMS:
            raise ValueError(f"Unknown algorithm: {algorithm}")
        self.algorithm = algorithm
        self.n_games = 0
        self.epsilon = 0.5
        self.memory = deque(maxlen=200_000)
        self.priority_memory = deque(maxlen=30_000)
        self.success_memory = deque(maxlen=20_000)

        # The fourth positional argument enables optional, unused NoisyLinear
        # tensors. Preserve those keys for historical checkpoint compatibility.
        self.model = Linear_QNet(22, 256, 128, 4)
        self.target_model = Linear_QNet(22, 256, 128, 4)
        self.target_model.load_state_dict(self.model.state_dict())
        self.trainer = QTrainer(self.model, lr=0.0005, gamma=0.99, double=algorithm == "Double_DQN")

    @torch.no_grad()
    def soft_update_target(self, tau=0.005):
        for target, online in zip(self.target_model.parameters(), self.model.parameters()):
            target.lerp_(online, tau)

    def get_state(self, game):
        return encode_state(game)

    @torch.no_grad()
    def get_action(self, state, training=True, game_state=None):
        if training and random.random() < self.epsilon:
            safe = (
                [index for index, collision in enumerate(probe_collisions(game_state)) if not collision]
                if game_state is not None
                else []
            )
            index = random.choice(safe or range(len(ACTIONS)))
        else:
            index = self.model(torch.as_tensor(state, dtype=torch.float32)).argmax().item()
        return list(ACTIONS[index])

    def remember(self, experience):
        self.memory.append(experience)
        _, _, reward, _, done = experience
        if reward > 5 or (done and reward > 0):
            self.priority_memory.append(experience)

    def remember_success(self, episode, score):
        if score >= 4:
            self.success_memory.extend(episode)

    def train_replay(self, batch_size):
        if len(self.memory) < batch_size:
            return
        uniform_count = batch_size // 2
        batch = random.sample(self.memory, uniform_count)
        pool = list(self.priority_memory) + list(self.success_memory)
        batch.extend(random.sample(pool, min(batch_size - uniform_count, len(pool))))
        self.trainer.train_step(*zip(*batch), self.target_model)

    def decay_epsilon(self, win_rate):
        for threshold, factor in ((0.25, 0.95), (0.15, 0.97), (0.05, 0.985), (0.01, 0.99)):
            if win_rate > threshold:
                break
        else:
            factor = 0.995
        self.epsilon = max(0.01, self.epsilon * factor)

    def save_model(self, path):
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "target_model_state_dict": self.target_model.state_dict(),
            "n_games": self.n_games,
            "epsilon": self.epsilon,
        }
        with atomic_output(path) as file:
            torch.save(checkpoint, file)

    def load_model(self, path):
        checkpoint = torch.load(project_path(path), map_location="cpu", weights_only=True)
        online = checkpoint.get("model_state_dict", checkpoint)
        self.model.load_state_dict(online)
        self.target_model.load_state_dict(checkpoint.get("target_model_state_dict", online))
        self.n_games = checkpoint.get("n_games", 0)
        self.epsilon = checkpoint.get("epsilon", 0.1)

    def save_experience(self, path):
        with atomic_output(path) as file:
            pickle.dump(list(self.memory), file)

    def load_experience(self, path):
        """Read a trusted project replay file."""
        with project_path(path).open("rb") as file:
            self.memory = deque(pickle.load(file), maxlen=self.memory.maxlen)
