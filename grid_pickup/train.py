"""Train the convolutional PPO agent and save checkpoint plus training logs."""
import argparse
import csv
from dataclasses import replace
from pathlib import Path
import torch
from .environment import GridPickupEnv
from .config import PPOConfig
from .algorithms.ppo import PPOAgent


def save_rows(path, rows, fields):
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def train_run(data_dir, variant, config, out, seed=0, device="cpu", verbose=True):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    config.save(out / "config.json")
    env = GridPickupEnv(variant, data_dir, seed)
    agent = PPOAgent(env, config, seed, device).train(verbose=verbose)
    agent.save(out / "checkpoint.pt")
    save_rows(out / "training_returns.csv", agent.episode_returns, ["episode", "steps", "return"])
    save_rows(out / "updates.csv", agent.updates, ["steps", "policy_loss", "value_loss", "entropy", "learning_rate"])
    return agent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--variant", type=int, default=0)
    p.add_argument("--config")
    p.add_argument("--timesteps", type=int)
    p.add_argument("--n-steps", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--epochs", type=int)
    p.add_argument("--constant-lr", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    config = PPOConfig.load(args.config)
    changes = {key: value for key, value in [("total_timesteps", args.timesteps), ("n_steps", args.n_steps),
              ("batch_size", args.batch_size), ("k_epochs", args.epochs)] if value is not None}
    if args.constant_lr:
        changes["lr_decay"] = False
    config = replace(config, **changes)
    train_run(args.data_dir, args.variant, config, args.out, args.seed, args.device)


if __name__ == "__main__":
    main()
