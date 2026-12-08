"""Bellman updates for DQN and Double DQN."""

import numpy as np
import torch
from torch import nn


class QTrainer:
    def __init__(self, model, lr, gamma, *, double=False):
        self.model = model
        self.gamma = gamma
        self.double = double
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        self.criterion = nn.MSELoss()

    def train_step(self, state, action, reward, next_state, done, target_model):
        states = torch.as_tensor(np.asarray(state), dtype=torch.float32)
        next_states = torch.as_tensor(np.asarray(next_state), dtype=torch.float32)
        actions = torch.as_tensor(np.asarray(action)).argmax(dim=1, keepdim=True)
        rewards = torch.as_tensor(np.asarray(reward), dtype=torch.float32)
        terminal = torch.as_tensor(np.asarray(done), dtype=torch.bool)

        predictions = self.model(states)
        with torch.no_grad():
            next_predictions = target_model(next_states)
            if self.double:
                next_actions = self.model(next_states).argmax(dim=1, keepdim=True)
                next_values = next_predictions.gather(1, next_actions).squeeze(1)
            else:
                next_values = next_predictions.max(dim=1).values
            targets = rewards + self.gamma * next_values.masked_fill(terminal, 0)

        self.optimizer.zero_grad()
        if self.double:
            loss = self.criterion(predictions.gather(1, actions).squeeze(1), targets)
        else:
            # In historical DQN, unchanged outputs have zero error but remain in the mean.
            full_targets = predictions.detach().scatter(1, actions, targets.unsqueeze(1))
            loss = self.criterion(predictions, full_targets)
        loss.backward()
        if self.double:
            nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        return loss.item()
