"""Shared convolutional actor-critic from the original PPO implementation."""
import torch.nn as nn


class ActorCritic(nn.Module):
    def __init__(self, c, n_act):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(c, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.Flatten(),
        )
        flat = 64 * 5 * 5
        self.policy = nn.Sequential(nn.Linear(flat, 256), nn.ReLU(),
                                    nn.Linear(256, n_act))
        self.value  = nn.Sequential(nn.Linear(flat, 256), nn.ReLU(),
                                    nn.Linear(256, 1))
    def forward(self, x):
        x = self.features(x)
        return self.policy(x), self.value(x).squeeze(-1)
