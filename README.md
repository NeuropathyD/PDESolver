# PDESolver Workspace

This repository contains the local PDESolver experiments for CFDBench cylinder-flow prediction.

Tracked content focuses on source code, training/evaluation scripts, and lightweight experiment logs. Large datasets, checkpoints, cache files, and generated bulk experiment outputs are intentionally ignored by Git.

## Main Files

- `PDESolver/cfdbench_loader.py` - CFDBench cylinder dataset loader.
- `PDESolver/train_experiment.py` - training entry point.
- `PDESolver/training/runner.py` - unified experiment runner for `world`, `fno`, and `deeponet`.
- `PDESolver/training/utils.py` - data splitting, rollout loss, metrics, and plotting helpers.
- `PDESolver/models/` - model implementations.
- `PDESolver/evaluate_rollout_mse.py` - standalone rollout evaluation.
- `PDESolver/compare_rollout_models.py` - checkpoint comparison utility.
- `PDESolver/EXPERIMENT_HISTORY.md` - chronological experiment notes.
- `PDESolver/results/experiment_report.md` - latest lightweight report.

## Notes

Large files are excluded:

- `data/`
- `PDESolver/data/`
- `PDESolver/checkpoints/`
- `PDESolver/results/comparison_runs/`
- model weights such as `*.pt`

Keep those artifacts in local storage, cloud storage, or Git LFS/DVC if they need to be versioned later.
