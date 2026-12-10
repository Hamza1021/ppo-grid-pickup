# Convolutional PPO for pickup and delivery

A research implementation of **Proximal Policy Optimization (PPO)** for a time-constrained 5×5 pickup-and-delivery problem, with a convolutional actor–critic, generalised advantage estimation (GAE), linear learning-rate decay and hyperparameter search. Based on Alhamza Abu-ragheef's original deep reinforcement learning coursework notebooks at the Technical University of Munich.

## Research problem

An agent navigates a small grid, collects arriving requests before they expire, and delivers collected items to a designated target. The reward trades off successful pickups and deliveries against movement costs. The four task variants change the grid layout, carrying capacity, request lifetime and reward magnitude.

The project investigates how a policy learned from episodic request-arrival data can make sequential decisions under time and capacity constraints. The PPO algorithm is implemented directly in PyTorch rather than delegated to an external RL trainer.

### Environment and model

| Component | Specification |
|---|---|
| Observation | 6 × 5 × 5 tensor: agent position, target, request presence, request age, normalised load, elapsed time |
| Action space | Stay, up, right, down, left |
| Horizon | 200 transitions per episode |
| Rewards | −1 per valid move; half the variant-specific reward per pickup; remaining half per delivery |
| Architecture | Two convolutional layers (32 and 64 channels); separate 256-unit policy and value heads |
| Optimisation | Clipped PPO surrogate, GAE, value loss, entropy regularisation, gradient clipping, Adam |
| Search | Optuna TPE; validation return is the sole selection objective |

## Repository structure

```text
ppo-grid-pickup/
├── grid_pickup/
│   ├── environment.py           # Grid dynamics and observation encoding
│   ├── gym_env.py               # Optional Gymnasium interface
│   ├── data.py                  # Episode CSV loader and synthetic demo generator
│   ├── config.py                # Typed hyperparameters
│   ├── models/
│   │   └── actor_critic.py      # Original convolutional actor–critic
│   ├── algorithms/
│   │   ├── ppo.py               # PPO, rollout buffer, GAE, checkpointing
│   │   └── baselines.py         # Random and shortest-path greedy reference policies
│   ├── train.py                 # Training entry point and logs
│   ├── evaluate.py              # Frozen-policy evaluation and CSV export
│   └── tune.py                  # Validation-only hyperparameter selection
├── configs/
│   └── original_trial_1.json    # Logged starting configuration
├── docs/
│   ├── historical_trials.csv    # Extracted original notebook trial summaries
│   └── reproducibility.md       # Source comparison, changes and limitations
├── tests/
├── pyproject.toml
└── requirements.txt
```

## Getting started

Use Python 3.10+ and run from the repository root. CPU works for smoke tests; substantial training budgets may require significant compute.

```bash
python -m venv .venv
source .venv/bin/activate  # macOS / Linux
pip install -e '.[tune,dev]'
```

On Windows activate with `.venv\Scripts\activate`. The optional Gymnasium adapter can be installed with `pip install -e '.[gym]'`.

### 1. Generate synthetic demonstration data

The original course episode CSV files were not included with the supplied notebooks. Generate a small **synthetic** dataset instead. These episodes are for execution checks, not replication of the reported coursework results.

```bash
python -m grid_pickup.data --data-dir data/demo --variant 0 --seed 7
```

The generator refuses to overwrite an existing variant directory. For the original experiments, supply the original data directory instead (schema below).

### 2. Run a small training experiment

```bash
python -m grid_pickup.train \
  --data-dir data/demo --variant 0 --seed 7 \
  --timesteps 1024 --n-steps 128 --batch-size 64 --epochs 2 \
  --out runs/demo_ppo
```

The output contains the exact configuration, a PyTorch checkpoint (model, optimiser, scheduler and training counters), completed-episode returns and update-level policy loss, value loss, entropy and learning rate. Use a new output directory for each run. These checkpoints support frozen-policy evaluation; exact training resumption is not implemented.

### 3. Evaluate on validation episodes

```bash
python -m grid_pickup.evaluate --data-dir data/demo \
  --checkpoint runs/demo_ppo/checkpoint.pt --split validation \
  --out runs/demo_validation

python -m grid_pickup.evaluate --data-dir data/demo \
  --policy greedy --split validation --out runs/demo_greedy
```

The random and greedy policies are **new reference baselines**, not algorithms reported in the original notebooks. The greedy policy delivers any existing load before following shortest feasible paths to available requests. It is not an optimal policy.

### 4. Tune on validation only

```bash
python -m grid_pickup.tune --data-dir data/demo \
  --timesteps 256 --trials 2 --quick --episodes 2 --seed 7 \
  --out runs/demo_search
```

`--quick` is for workflow tests; omit it for the original-scale rollout and minibatch search space. Each trial receives the same training budget. The winning checkpoint path is written to `best_trial.json`. Select the model and all hyperparameters before evaluating it on the testing split; never use test returns to choose a model.

### 5. Original-scale training and final evaluation

After obtaining the authorised course data, run:

```bash
python -m grid_pickup.train --data-dir /path/to/course/data --variant 0 \
  --config configs/original_trial_1.json --seed 7 --out runs/original_config

python -m grid_pickup.evaluate --data-dir /path/to/course/data --variant 0 \
  --checkpoint runs/original_config/checkpoint.pt --split testing \
  --out runs/final_test
```

These are example commands for a fixed, preselected configuration; use a different untouched evaluation split if the original testing episodes influenced model selection. Use multiple seeds and compare against fixed baselines before making claims about algorithmic improvements. For a constant learning-rate comparison, add `--constant-lr` to training and keep the other settings and budgets identical. CUDA can be selected with `--device cuda` if available.

## Historical notebook results

These are reported historical means extracted from saved Optuna outputs, not results from the refactored package.

| Notebook / trial | Mean test return | Mean validation return |
|---|---:|---:|
| `ppo_.ipynb`, cell index 2, trial 24 | 215.810 | Not reported |
| `ppo_.ipynb`, cell index 3, trial 0 | 214.800 | 216.025 |
| `ppo__.ipynb`, cell index 1, trial 1 | 219.485 | 219.760 |
| `ppo__.ipynb`, cell index 1, trial 2 | 218.605 | 221.165 |

In the original code, test returns were used in tuning. These numbers therefore **do not establish unbiased generalisation or a statistically significant improvement** from learning-rate decay. The historical CSV preserves the completed-trial records for context, including poor-performing configurations. The source experiments used different trial budgets and were not matched multi-seed comparisons.

## Data layout

```text
data/
└── variant_0/
    ├── training_episodes.csv     # column: training_episodes
    ├── validation_episodes.csv   # column: validation_episodes
    ├── test_episodes.csv         # column: test_episodes
    └── episode_data/
        ├── episode_000.csv
        └── ...
```

Each episode file requires `step`, `vertical_idx`, `horizontal_idx` columns. An extra CSV index column is allowed. Episode IDs must be disjoint across the three splits. Variant 0–3 use the same format. The supplied synthetic generator follows this schema.

## Tests

```bash
python -m pytest -q
```

Development check: 8 tests passed, with 1 optional Gymnasium test skipped because Gymnasium was unavailable in the test runtime. Tests cover rewards, blocked cells, request expiry, seeded episode ordering, split integrity, terminal handling, GAE, exact rollout budgets, checkpoint evaluation and validation-only tuning. No long-run replication or training-performance claim is made.

## Background and attribution

Based on the original `ppo_.ipynb` and `ppo__.ipynb` coursework code. The repository modularisation, synthetic generator, reference baselines, tests and validation-only tuning workflow are later additions. See [reproducibility notes](docs/reproducibility.md) for precise differences. No course dataset, trained weights or raw notebook logs are included. Before public release, confirm rights to share any course-provided environment code or collaborative work; no open-source licence has been selected on the author's behalf.
