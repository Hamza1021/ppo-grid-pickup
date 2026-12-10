"""Clipped PPO, GAE and linear learning-rate decay, refactored from ppo__.ipynb."""
import math
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from ..models.actor_critic import ActorCritic


def generalized_advantage(rewards, values, terminals, next_value, gamma, gae_lambda):
    """Raw GAE and lambda-return targets; no bootstrapping across terminals."""
    rewards = np.asarray(rewards, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32)
    terminals = np.asarray(terminals, dtype=bool)
    advantages = np.zeros_like(rewards)
    gae = 0.0
    following_value = float(next_value)
    for i in reversed(range(len(rewards))):
        mask = 1.0 - float(terminals[i])
        delta = rewards[i] + gamma * following_value * mask - values[i]
        gae = delta + gamma * gae_lambda * mask * gae
        advantages[i] = gae
        following_value = values[i]
    return advantages, advantages + values


class RolloutBuffer:
    def __init__(self):
        self.clear()

    def clear(self):
        self.obs, self.act, self.logp, self.rew, self.done, self.val = [], [], [], [], [], []

    def add(self, obs, action, logp, reward, done, value):
        self.obs.append(obs.copy())
        self.act.append(action)
        self.logp.append(logp)
        self.rew.append(reward)
        self.done.append(done)
        self.val.append(value)


class PPOAgent:
    def __init__(self, env, config, seed=0, device="cpu"):
        self.env, self.config, self.seed = env, config, seed
        self.device = torch.device(device)
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.net = ActorCritic(env.observation_shape[0], env.n_actions).to(self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=config.lr, eps=1e-5)
        updates = max(1, math.ceil(config.total_timesteps / config.n_steps))
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda u: max(0.0, 1.0 - u / updates) if config.lr_decay else 1.0)
        self.buffer = RolloutBuffer()
        self.steps = 0
        self.episode_returns = []
        self.updates = []

    def tensor(self, obs):
        return torch.as_tensor(obs, dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def act(self, obs):
        logits, value = self.net(self.tensor(obs).unsqueeze(0))
        dist = Categorical(logits=logits)
        action = dist.sample()
        return action.item(), dist.log_prob(action).item(), value.item()

    def update(self, next_value):
        b, c = self.buffer, self.config
        obs = self.tensor(np.stack(b.obs))
        actions = torch.as_tensor(b.act, dtype=torch.long, device=self.device)
        old_logp = self.tensor(b.logp)
        adv, returns = generalized_advantage(b.rew, b.val, b.done, next_value, c.gamma, c.gae_lambda)
        adv, returns = self.tensor(adv), self.tensor(returns)
        # Population SD also handles one-transition final rollouts.
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        losses = []
        for _ in range(c.k_epochs):
            order = self.rng.permutation(len(actions))
            for start in range(0, len(order), c.batch_size):
                mb = torch.as_tensor(order[start:start+c.batch_size], device=self.device)
                logits, value = self.net(obs[mb])
                dist = Categorical(logits=logits)
                ratio = (dist.log_prob(actions[mb]) - old_logp[mb]).exp()
                unclipped = ratio * adv[mb]
                clipped = ratio.clamp(1-c.eps_clip, 1+c.eps_clip) * adv[mb]
                policy_loss = -torch.minimum(unclipped, clipped).mean()
                value_loss = (returns[mb] - value).square().mean()
                entropy = dist.entropy().mean()
                loss = policy_loss + c.vf_coef * value_loss - c.ent_coef * entropy
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), c.max_grad_norm)
                self.optimizer.step()
                losses.append((policy_loss.item(), value_loss.item(), entropy.item()))
        self.scheduler.step()
        self.buffer.clear()
        p, v, e = np.mean(losses, axis=0)
        self.updates.append({"steps": self.steps, "policy_loss": float(p), "value_loss": float(v),
                             "entropy": float(e), "learning_rate": self.optimizer.param_groups[0]["lr"]})

    def train(self, verbose=True):
        c = self.config
        self.net.train()
        obs, _ = self.env.reset(mode="training", seed=self.seed)
        episode_return = 0.0
        while self.steps < c.total_timesteps:
            for _ in range(min(c.n_steps, c.total_timesteps - self.steps)):
                action, logp, value = self.act(obs)
                nxt, reward, terminated, truncated, _ = self.env.step(action)
                if truncated:
                    raise RuntimeError("Unexpected truncation: the source task has a terminal fixed horizon.")
                self.buffer.add(obs, action, logp, reward, terminated, value)
                obs = nxt
                self.steps += 1
                episode_return += reward
                if terminated:
                    self.episode_returns.append({"episode": len(self.episode_returns)+1,
                                                 "steps": self.steps, "return": episode_return})
                    obs, _ = self.env.reset(mode="training")
                    episode_return = 0.0
            with torch.no_grad():
                _, next_value = self.net(self.tensor(obs).unsqueeze(0))
            self.update(next_value.item())
            if verbose:
                last = self.episode_returns[-100:]
                avg = f"{np.mean([r['return'] for r in last]):.2f}" if last else "n/a"
                print(f"steps={self.steps}/{c.total_timesteps} mean_return_100={avg} lr={self.optimizer.param_groups[0]['lr']:.2e}")
        return self

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"net": self.net.state_dict(), "optimizer": self.optimizer.state_dict(),
                    "scheduler": self.scheduler.state_dict(), "steps": self.steps,
                    "config": asdict(self.config), "variant": self.env.variant,
                    "seed": self.seed, "episodes": len(self.episode_returns)}, path)
