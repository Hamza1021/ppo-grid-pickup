"""PPO settings from the scheduled-learning-rate notebook's recorded trial 1."""
from dataclasses import dataclass, asdict
import json
from pathlib import Path


@dataclass(frozen=True)
class PPOConfig:
    total_timesteps: int = 1_500_000
    n_steps: int = 4096
    batch_size: int = 128
    gamma: float = 0.9691
    gae_lambda: float = 0.773
    lr: float = 1.5882808139210585e-5
    k_epochs: int = 6
    eps_clip: float = 0.09424991595256872
    ent_coef: float = 0.034755317641783835
    vf_coef: float = 0.06442987175742813
    max_grad_norm: float = 0.520754073493047
    lr_decay: bool = True

    def __post_init__(self):
        if min(self.total_timesteps, self.n_steps, self.batch_size, self.k_epochs) < 1:
            raise ValueError("Training counts must be positive.")
        if not (0 <= self.gamma <= 1 and 0 <= self.gae_lambda <= 1):
            raise ValueError("Discount and GAE lambda must lie in [0, 1].")
        if min(self.lr, self.eps_clip, self.max_grad_norm) <= 0 or min(self.ent_coef, self.vf_coef) < 0:
            raise ValueError("Invalid optimisation coefficients.")

    @classmethod
    def load(cls, path=None):
        return cls(**json.loads(Path(path).read_text())) if path else cls()

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")
