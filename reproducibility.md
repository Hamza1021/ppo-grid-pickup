# Source comparison and reproducibility

## Which source was selected?

Both supplied notebooks define exactly the same environment and the same two-layer CNN actor–critic. The single-underscore notebook implements fixed-learning-rate PPO and includes an Optuna search using test returns (later test and validation returns jointly). The double-underscore notebook adds a linear learning-rate scheduler and stores model, optimiser and scheduler state plus counters. Its final code cell has a valid `deque` import, unlike one earlier cell with `dequea`. It is the stronger engineering starting point, not a proven superior policy.

The default hyperparameters in `configs/original_trial_1.json` come from the double-underscore notebook's logged trial 1 (1.5 million transitions, rollout 4096, batch size 128). Historical trial records were parsed from the original saved outputs; the original single-objective minimisation of negative return is converted back to positive return. Cell indexes in `historical_trials.csv` are zero-based. Trial numbers are local to each study. Repeated entries across cells are retained as logged, not treated as independent replication. Only completed trial messages were included; interrupted or failed trials are absent. No raw notebook outputs are redistributed.

## Preserved design

- Four environment variants, 5×5 grid, 200-step terminal horizon, fixed delivery point `(2, 0)`, movement costs, carrying constraints, request expiry, pickup and delivery reward split, event ordering and six-channel observation.
- Actor–critic network architecture, categorical stochastic action selection during training, greedy argmax during PPO evaluation, clipped surrogate objective, entropy bonus, mean-squared value error, GAE and gradient clipping.
- The historical trial-1 configuration and optional constant learning-rate baseline.

## Deliberate modifications

| Original issue | Repository treatment |
|---|---|
| Machine-specific absolute data path | CLI-supplied data root and documented CSV schema |
| Test returns influence hyperparameter search | Validation-only selection; independent final evaluation entry point |
| Global mutable HP and checkpoint variables | Immutable typed configurations and separate trial output directories |
| Automatic loading of existing trial checkpoints | Fresh initialisation; explicit checkpoints for evaluation, no automatic or exact training resume |
| Integer floor for schedule length and unbounded rollout loop | Ceiling for number of updates, nonnegative linear schedule, exact transition budget |
| Advantage standard deviation can be undefined for one sample | Population standard deviation and epsilon |
| Global randomness reset from entropy on each episode | Seeded local episode and minibatch RNGs; seeded PyTorch sampling |
| Repeated CSV reads and garbage collection at reset | Lazy caching of immutable-by-convention arrival schedules |
| Validation wraps around, tests pop entries | Evaluation visits each selected episode once; requests beyond split size fail explicitly |
| No validation of split overlap | Disjoint episode IDs and CSV input checks |
| Repeated notebook implementations and large raw outputs | Separated Python modules and compact historical trial summary |
| Variable training budget across search trials | Fixed transition budget within the new study; search ranges also simplified for continuous parameters |
| Gym dependency unavailable in development runtime | NumPy-based core retaining the original step/reset semantics, optional Gymnasium adapter |

New random and shortest-path greedy baselines and synthetic demo data are separate additions, not part of the original reported work. The original observation encoding is preserved even if multiple requests occur at one location; such overlap can hide multiplicity. The task is treated as a finite-horizon problem and the source's terminal-at-200 convention is retained. The CSV loader is stricter than the original and may reject invalid or overlapping source files, which should be investigated rather than silently modified.

## Interpretation and limitations

Original episode CSVs, model checkpoints, exact dependency lockfile, and random seeds were not supplied. Historical scores therefore cannot be reproduced from the notebooks alone. The newer notebook also contains low-return trials and interrupted optimisation runs. Its higher best logged return is not evidence that scheduling caused the improvement: the studies differ in hyperparameters, search budgets, and selection protocol. The new validation-only pipeline prevents *new* test-set selection but cannot undo prior exposure to the historical test set. A fresh held-out split or independent dataset is needed for an unbiased confirmatory comparison.

For research-grade comparisons, predefine the evaluation metric, use matched training budgets and several seeds, retain all trial outcomes, evaluate baseline policies on identical episodes, and report uncertainty across seeds and/or paired episode differences. A stronger benchmark would also evaluate across all four variants and consider generalisation to changed request arrival distributions.

The test suite was executed in the packaging runtime with synthetic CSV data. It verifies execution and selected invariants, not convergence, original benchmark replication or real-data performance. Gymnasium was unavailable and the optional adapter test was skipped. Python/NumPy/PyTorch seeds improve reproducibility but do not guarantee bitwise determinism across hardware, library versions or GPU backends. Dependencies specify minimum supported versions rather than an exact lockfile.
