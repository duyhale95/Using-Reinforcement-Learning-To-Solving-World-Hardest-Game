import math

import numpy as np
import pytest
import torch

from hardest_game.environment.base import ACTIONS
from hardest_game.rl.agent import AdvancedAgent
from hardest_game.rl.model import Linear_QNet


def test_dueling_forward_is_deterministic_in_eval_mode():
    model = Linear_QNet(22, 256, 128, 4).eval()
    observations = torch.linspace(-1, 1, 66).reshape(3, 22)

    with torch.inference_mode():
        values = model(observations)
        assert values.shape == (3, 4)
        assert torch.isfinite(values).all()
        torch.testing.assert_close(model(observations), values, rtol=0, atol=0)
        torch.testing.assert_close(model(observations[0]), values[0])


def test_checkpoint_round_trip(tmp_path):
    agent = AdvancedAgent()
    agent.n_games = 42
    agent.epsilon = 0.12
    with torch.no_grad():
        next(agent.target_model.parameters()).add_(1)
    checkpoint = tmp_path / "agent.pth"
    agent.save_model(checkpoint)

    restored = AdvancedAgent()
    restored.load_model(checkpoint)

    assert restored.n_games == agent.n_games
    assert restored.epsilon == agent.epsilon
    torch.testing.assert_close(restored.model.state_dict(), agent.model.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(restored.target_model.state_dict(), agent.target_model.state_dict(), rtol=0, atol=0)


@pytest.mark.parametrize("algorithm", ["DQN", "Double_DQN"])
def test_gradient_update_and_soft_target_update(algorithm):
    torch.manual_seed(7)
    agent = AdvancedAgent(algorithm)
    online = agent.model.value_stream[-1].bias
    target = agent.target_model.value_stream[-1].bias
    before = online.detach().clone()
    target_before = target.detach().clone()
    states = np.linspace(-1, 1, 88, dtype=np.float32).reshape(4, 22)

    loss = agent.trainer.train_step(
        states, ACTIONS, [25.0, -2.0, 8.0, 1.0], -states,
        [False, True, False, True], agent.target_model,
    )

    assert math.isfinite(loss) and loss > 0
    assert torch.isfinite(online).all()
    assert not torch.equal(online, before)
    torch.testing.assert_close(target, target_before, rtol=0, atol=0)
    assert all(parameter.grad is None for parameter in agent.target_model.parameters())

    agent.soft_update_target(tau=0.25)

    torch.testing.assert_close(target, torch.lerp(target_before, online, 0.25))
    assert torch.dist(target, online) < torch.dist(target_before, online)
