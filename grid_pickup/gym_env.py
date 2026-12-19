"""Optional Gymnasium adapter; install with pip install '.[gym]'."""
import gymnasium as gym
import numpy as np
from .environment import GridPickupEnv


class GymGridPickupEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, variant, data_dir, seed=0):
        super().__init__()
        self.core = GridPickupEnv(variant, data_dir, seed)
        self.observation_space = gym.spaces.Box(0, 1, self.core.observation_shape, dtype=np.float32)
        self.action_space = gym.spaces.Discrete(self.core.n_actions)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return self.core.reset(seed=seed, options=options)

    def step(self, action):
        return self.core.step(action)

    def close(self):
        self.core.close()
