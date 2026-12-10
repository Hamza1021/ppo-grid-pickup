import csv
import numpy as np
import pytest
from grid_pickup.data import generate_demo, EpisodeDataset
from grid_pickup.environment import GridPickupEnv
from grid_pickup.algorithms.baselines import greedy_policy


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / 'data'
    generate_demo(root, counts=(3, 2, 2))
    return root


def test_seeded_training_and_observation(dataset):
    a, b = [GridPickupEnv(0, dataset, 12) for _ in range(2)]
    ids_a, ids_b = [], []
    for _ in range(3):
        obs, info = a.reset()
        _, other = b.reset()
        ids_a.append(info['episode_id']); ids_b.append(other['episode_id'])
        assert obs.shape == (6, 5, 5)
        assert obs.dtype == np.float32
        assert obs.min() == 0 and obs.max() == 1
    assert ids_a == ids_b and len(set(ids_a)) == 3


def test_pickup_delivery_and_expiry(dataset):
    env = GridPickupEnv(0, dataset)
    env.reset()
    env.items_by_step = {1: [(2, 1)], 3: [(4, 4)]}
    _, reward, *_ = env.step(0)  # spawn first item
    assert reward == 0
    _, reward, *_ = env.step(2)  # move right and pick up
    assert reward == 6.5 and env.agent_load == 1
    _, reward, *_ = env.step(4)  # deliver, spawn second item
    assert reward == 6.5 and env.agent_load == 0
    for _ in range(10):
        env.step(0)
    assert env.item_locs == []


def test_terminal_and_split_exhaustion(dataset):
    env = GridPickupEnv(0, dataset)
    obs, info = env.reset(mode='testing')
    for _ in range(200):
        obs, _, terminated, truncated, _ = env.step(0)
    assert terminated and not truncated and obs[5, 0, 0] == 1
    with pytest.raises(RuntimeError):
        env.step(0)
    _, other = env.reset(mode='testing')
    assert other['episode_id'] != info['episode_id']
    with pytest.raises(ValueError):
        env.reset(mode='testing')


def test_overlapping_splits_rejected(dataset):
    f = dataset / 'variant_0' / 'test_episodes.csv'
    f.write_text('test_episodes\n0\n')
    with pytest.raises(ValueError, match='overlapping'):
        EpisodeDataset(dataset, 0)


def test_variant_constraints_and_greedy(tmp_path):
    generate_demo(tmp_path, variant=2, counts=(1, 1, 1))
    env = GridPickupEnv(2, tmp_path)
    obs, _ = env.reset()
    assert env.agent_capacity == 1 and env.reward_magnitude == 25
    assert env.max_response_time == 15
    _, reward, *_ = env.step(2)  # (2,1) blocked
    assert env.agent_loc == (2,0) and reward == 0
    obs = env.get_obs()
    assert 0 <= greedy_policy(obs, env) < env.n_actions


def test_optional_gymnasium_adapter(dataset):
    gym = pytest.importorskip('gymnasium')
    from grid_pickup.gym_env import GymGridPickupEnv
    env = GymGridPickupEnv(0, dataset)
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    assert env.observation_space.contains(env.step(0)[0])
