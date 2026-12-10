"""Evaluate frozen policies on a named disjoint split and export episode-level results."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from .environment import GridPickupEnv
from .models.actor_critic import ActorCritic
from .algorithms.baselines import random_policy, greedy_policy


def network_policy(net, device="cpu"):
    net.eval()
    @torch.no_grad()
    def policy(obs, env):
        logits, _ = net(torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0))
        return logits.argmax(-1).item()
    return policy


def load_policy(checkpoint, env, device="cpu"):
    ckpt = torch.load(checkpoint, map_location=device, weights_only=True)
    if "variant" in ckpt and ckpt["variant"] != env.variant:
        raise ValueError("Checkpoint variant does not match the evaluation environment.")
    net = ActorCritic(env.observation_shape[0], env.n_actions).to(device)
    net.load_state_dict(ckpt["net"] if "net" in ckpt else ckpt)
    return network_policy(net, device)


def evaluate_policy(policy, env, split="validation", episodes=None):
    available = len(env.dataset.splits[split])
    n = available if episodes is None else episodes
    if not 1 <= n <= available:
        raise ValueError(f"Requested {n} episodes but {split} contains {available}.")
    rows = []
    for _ in range(n):
        obs, info = env.reset(mode=split)
        episode_id = info["episode_id"]
        total = 0.0
        done = False
        while not done:
            obs, reward, terminated, truncated, _ = env.step(policy(obs, env))
            total += reward
            done = terminated or truncated
        rows.append({"episode_id": episode_id, "return": total})
    vals = np.array([r["return"] for r in rows])
    return {"split": split, "episodes": n, "mean_return": float(vals.mean()),
            "std_return": float(vals.std()), "min_return": float(vals.min()),
            "max_return": float(vals.max())}, rows


def save_evaluation(out, summary, rows):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    with (out / "episode_returns.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["episode_id", "return"])
        w.writeheader(); w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--variant", type=int, default=0)
    p.add_argument("--policy", choices=["ppo", "random", "greedy"], default="ppo")
    p.add_argument("--checkpoint")
    p.add_argument("--split", choices=["validation", "testing"], default="validation")
    p.add_argument("--episodes", type=int)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="runs/evaluation")
    args = p.parse_args()
    torch.set_num_threads(1)
    env = GridPickupEnv(args.variant, args.data_dir, args.seed)
    if args.policy == "ppo":
        if not args.checkpoint:
            p.error("--checkpoint required for PPO")
        policy = load_policy(args.checkpoint, env, args.device)
    elif args.policy == "random":
        policy = random_policy(args.seed)
    else:
        policy = greedy_policy
    summary, rows = evaluate_policy(policy, env, args.split, args.episodes)
    summary.update(policy=args.policy, variant=args.variant, seed=args.seed)
    save_evaluation(args.out, summary, rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
