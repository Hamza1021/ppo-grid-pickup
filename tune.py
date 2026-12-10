"""Optuna TPE hyperparameter selection using validation episodes only."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import torch
import optuna
from .config import PPOConfig
from .environment import GridPickupEnv
from .train import train_run
from .evaluate import evaluate_policy, network_policy, save_evaluation


def suggest(trial, base, quick=False):
    return replace(base,
        n_steps=trial.suggest_categorical("n_steps", [64, 128] if quick else [4096,8192,9216,10240,11264,12288,16384]),
        batch_size=trial.suggest_categorical("batch_size", [32,64] if quick else [64,128,256,512,576,640,768,1024]),
        gamma=trial.suggest_float("gamma", 0.85, 0.999),
        gae_lambda=trial.suggest_float("gae_lambda", 0.70, 0.95),
        lr=trial.suggest_float("lr", 1e-5, 5e-4, log=True),
        k_epochs=trial.suggest_int("k_epochs", 1, 2) if quick else trial.suggest_int("k_epochs", 3, 15),
        max_grad_norm=trial.suggest_float("max_grad_norm", 0.3, 1.0),
        eps_clip=trial.suggest_float("eps_clip", 0.05, 0.30),
        ent_coef=trial.suggest_float("ent_coef", 0.0, 0.10),
        vf_coef=trial.suggest_float("vf_coef", 0.0, 0.10))


def tune(data_dir, variant, out, timesteps=300_000, trials=20, episodes=None, seed=0, device="cpu", quick=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    base = replace(PPOConfig(), total_timesteps=timesteps)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    if not quick:
        hp = base.__dict__
        study.enqueue_trial({k: hp[k] for k in ("n_steps", "batch_size", "gamma", "gae_lambda", "lr", "k_epochs",
                                                "max_grad_norm", "eps_clip", "ent_coef", "vf_coef")})
    def objective(trial):
        cfg = suggest(trial, base, quick)
        run = out / f"trial_{trial.number:03d}"
        agent = train_run(data_dir, variant, cfg, run, seed, device, verbose=False)
        env = GridPickupEnv(variant, data_dir, seed)
        summary, rows = evaluate_policy(network_policy(agent.net, device), env, "validation", episodes)
        save_evaluation(run / "validation", summary, rows)
        return summary["mean_return"]
    study.optimize(objective, n_trials=trials)
    winner = out / f"trial_{study.best_trial.number:03d}"
    best = {"trial": study.best_trial.number, "mean_validation_return": study.best_value,
            "checkpoint": str(winner / "checkpoint.pt"), "config": str(winner / "config.json"),
            "budget_per_trial": timesteps, "seed": seed, "test_used_for_selection": False}
    (out / "best_trial.json").write_text(json.dumps(best, indent=2)+"\n")
    (out / "trials.json").write_text(json.dumps([{"trial": t.number, "state": t.state.name,
        "value": t.value, "params": t.params} for t in study.trials], indent=2)+"\n")
    return best


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--variant", type=int, default=0)
    p.add_argument("--timesteps", type=int, default=300_000)
    p.add_argument("--trials", type=int, default=20)
    p.add_argument("--episodes", type=int)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--quick", action="store_true", help="Small rollout/minibatch search space for smoke tests only.")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(tune(args.data_dir, args.variant, args.out, args.timesteps, args.trials,
                         args.episodes, args.seed, args.device, args.quick), indent=2))


if __name__ == "__main__":
    main()
