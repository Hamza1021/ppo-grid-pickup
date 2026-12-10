from dataclasses import replace
import json
import numpy as np
import pytest
import torch
from grid_pickup.config import PPOConfig
from grid_pickup.data import generate_demo
from grid_pickup.environment import GridPickupEnv
from grid_pickup.algorithms.ppo import generalized_advantage
from grid_pickup.evaluate import evaluate_policy, load_policy
from grid_pickup.train import train_run


def test_gae_terminal_mask_and_bootstrap():
    adv, ret = generalized_advantage([1, 2], [0.5, 0.6], [True, False], 1.0, 0.9, 0.8)
    np.testing.assert_allclose(adv, [0.5, 2.3], atol=1e-6)
    np.testing.assert_allclose(ret, [1.0, 2.9], atol=1e-6)


def test_train_exact_budget_and_reload(tmp_path):
    torch.set_num_threads(1)
    data = tmp_path/'data'
    generate_demo(data, counts=(2, 1, 1))
    # Last rollout has a single transition; must not generate NaNs.
    cfg = replace(PPOConfig(), total_timesteps=257, n_steps=64, batch_size=32, k_epochs=1)
    agent = train_run(data, 0, cfg, tmp_path/'run', seed=5, verbose=False)
    assert agent.steps == 257
    assert len(agent.updates) == 5
    assert len(agent.episode_returns) == 1
    assert agent.optimizer.param_groups[0]['lr'] == 0
    assert all(torch.isfinite(p).all() for p in agent.net.parameters())
    env = GridPickupEnv(0, data)
    policy = load_policy(tmp_path/'run'/'checkpoint.pt', env)
    summary, rows = evaluate_policy(policy, env, 'testing')
    assert len(rows) == 1 and np.isfinite(summary['mean_return'])


def test_tuning_only_uses_validation(tmp_path, monkeypatch):
    pytest.importorskip('optuna')
    torch.set_num_threads(1)
    from grid_pickup.tune import tune
    data = tmp_path/'data'
    generate_demo(data, counts=(1, 1, 1))
    reset = GridPickupEnv.reset
    def monitored(self, mode='training', **kw):
        assert mode != 'testing', 'Test split accessed during tuning'
        return reset(self, mode, **kw)
    monkeypatch.setattr(GridPickupEnv, 'reset', monitored)
    best = tune(data, 0, tmp_path/'tune', timesteps=64, trials=1, episodes=1, quick=True)
    assert best['test_used_for_selection'] is False
    assert json.loads((tmp_path/'tune'/'best_trial.json').read_text())['trial'] == 0
