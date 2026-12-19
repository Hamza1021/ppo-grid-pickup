"""5 x 5 pickup-and-delivery environment extracted from both original notebooks."""
import numpy as np
from .data import EpisodeDataset, eligible_cells


class GridPickupEnv:
    """Gym-style core without a mandatory Gym dependency.

    Actions: 0=stay, 1=up, 2=right, 3=down, 4=left.
    Observations: 6 x 5 x 5 float32, with all entries in [0, 1].
    The fixed 200-step horizon is terminal because time is part of the task.
    """
    observation_shape = (6, 5, 5)
    n_actions = 5
    target_loc = (2, 0)
    episode_steps = 200
    moves = {1: (-1, 0), 2: (0, 1), 3: (1, 0), 4: (0, -1)}

    def __init__(self, variant, data_dir, seed=0):
        self.variant = variant
        self.eligible_cells = set(eligible_cells(variant))
        self.max_response_time = 15 if variant == 2 else 10
        self.reward_magnitude = 25 if variant == 2 else 15
        self.agent_capacity = 1 if variant in (0, 2) else 3
        self.dataset = EpisodeDataset(data_dir, variant)
        self.rng = np.random.default_rng(seed)
        self.remaining_training = []
        self.counters = {"validation": 0, "testing": 0}
        self._finished = True

    def reset(self, mode="training", *, seed=None, options=None):
        if options:
            mode = options.get("mode", mode)
        if mode not in self.dataset.splits:
            raise ValueError("mode must be training, validation or testing")
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.remaining_training = []
            self.counters = {"validation": 0, "testing": 0}
        ids = self.dataset.splits[mode]
        if mode == "training":
            if not self.remaining_training:
                self.remaining_training = list(self.rng.permutation(ids))
            episode_id = int(self.remaining_training.pop())
        else:
            pos = self.counters[mode]
            if pos >= len(ids):
                raise ValueError(f"All {mode} episodes consumed; create a fresh environment for a new evaluation.")
            episode_id = ids[pos]
            self.counters[mode] += 1
        self.step_count = 0
        self.agent_loc = self.target_loc
        self.agent_load = 0
        self.item_locs = []
        self.item_times = []
        self.items_by_step = self.dataset.episode(episode_id)
        self.episode_id = episode_id
        self._finished = False
        return self.get_obs(), {"episode_id": episode_id}

    def step(self, action):
        if self._finished:
            raise RuntimeError("Call reset() before stepping or after termination.")
        if not isinstance(action, (int, np.integer)) or not 0 <= action < self.n_actions:
            raise ValueError("Invalid action")
        self.step_count += 1
        reward = 0.0
        if action:
            dv, dh = self.moves[action]
            loc = (self.agent_loc[0] + dv, self.agent_loc[1] + dh)
            if loc in self.eligible_cells:
                self.agent_loc = loc
                reward -= 1.0
        if self.agent_load < self.agent_capacity and self.agent_loc in self.item_locs:
            self.agent_load += 1
            idx = self.item_locs.index(self.agent_loc)
            self.item_locs.pop(idx)
            self.item_times.pop(idx)
            reward += self.reward_magnitude / 2
        if self.agent_loc == self.target_loc and self.agent_load:
            reward += self.agent_load * self.reward_magnitude / 2
            self.agent_load = 0
        alive = [(loc, age + 1) for loc, age in zip(self.item_locs, self.item_times)
                 if age + 1 < self.max_response_time]
        self.item_locs = [loc for loc, _ in alive]
        self.item_times = [age for _, age in alive]
        # Preserve the source's within-step event order and spawn rule.
        new = [loc for loc in self.items_by_step.get(self.step_count, []) if loc not in self.item_locs]
        self.item_locs.extend(new)
        self.item_times.extend([0] * len(new))
        self._finished = self.step_count >= self.episode_steps
        return self.get_obs(), reward, self._finished, False, {"episode_id": self.episode_id}

    def get_obs(self):
        obs = np.zeros(self.observation_shape, dtype=np.float32)
        obs[0, self.agent_loc[0], self.agent_loc[1]] = 1.0
        obs[1, self.target_loc[0], self.target_loc[1]] = 1.0
        for (v, h), age in zip(self.item_locs, self.item_times):
            obs[2, v, h] = 1.0
            obs[3, v, h] = age / self.max_response_time
        obs[4, :, :] = self.agent_load / self.agent_capacity
        obs[5, :, :] = self.step_count / self.episode_steps
        return obs

    def close(self):
        pass
