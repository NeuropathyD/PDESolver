"""Summarize the posterior plus short-rollout SWE experiment using saved results only."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    paths = list((args.run_root / "train").glob("*/summary.json"))
    if len(paths) != 1:
        raise ValueError(f"Expected exactly one summary: {paths}")
    saved = json.loads(paths[0].read_text())
    if saved["status"] != "completed":
        raise ValueError("Training has not completed")
    out = args.run_root / "report"
    out.mkdir(exist_ok=True)
    config = saved["config"]
    selection = config.get("checkpoint_selection_metric", "open_loop_full_relative_l2")
    rollout_samples = config.get("validation_rollout_samples", 16)
    val_history = saved["history"]["val"]
    last = len(saved["history"]["train"])
    minimum_epoch = 1 + min(range(last), key=lambda i: val_history[i]["loss"])
    minimum_loss = val_history[minimum_epoch - 1]["loss"]
    last_loss = val_history[-1]["loss"]
    gap = 100 * (last_loss / minimum_loss - 1) if minimum_loss else None
    selection_description = (
        "Selection uses the mixed posterior/short-rollout loss on the entire validation split. "
        "Autonomous prediction metrics are diagnostics and do not select checkpoints."
        if selection == "loss" else
        f"Selection uses autonomous {saved['rollout_test']['rollout_physical_frames']}-frame rollout on the fixed first {rollout_samples} validation trajectories.")
    lines = [f"# {config.get('dataset', 'PDE')} posterior + short autonomous rollout: {last}-epoch diagnostic", "",
             f"Source: `{paths[0].resolve()}`", "",
             f"Completed epochs: {len(saved['history']['train'])}; best epoch: {saved['best_epoch']}; "
             f"runtime: {saved['runtime_minutes']:.2f} minutes.", "",
             selection_description, "",
             "Final autonomous metrics use the full validation/test splits. Mixed training loss "
             "is not directly comparable to previous objectives; compare posterior_objective separately.", "",
             f"History minimum validation objective: {minimum_loss:.9g}, epoch {minimum_epoch}. "
             f"Final epoch objective: {last_loss:.9g}. "
             f"Final/minimum gap: {gap:.3f}%." if gap is not None else "Minimum validation objective is zero.",
             "The history minimum is not necessarily the saved checkpoint when selection uses autonomous L2.", "",
             "| Split | Samples | Full L2 | Final L2 | Active MSE |",
             "|---|---:|---:|---:|---:|"]
    for split in ("val", "test"):
        m = saved[f"rollout_{split}"]
        lines.append(f"| {split} | {m['num_samples']} | {m['full_relative_l2']:.9g} | "
                     f"{m['final_relative_l2']:.9g} | {m['active_region_mse']:.9g} |")
    lines += ["", f"| Epoch | Train mixed loss | Val mixed loss | Val autonomous L2 ({rollout_samples} cases; — if disabled) | "
              "Val alignment | Val memory/short | Train gradient norm before clipping |",
              "|---:|---:|---:|---:|---:|---:|---:|"]
    for epoch in sorted({1, saved["best_epoch"], minimum_epoch, last, *range(10, last + 1, 10)}):
        tr, va = (saved["history"][split][epoch - 1] for split in ("train", "val"))
        open_loop = f"{va['open_loop_full_relative_l2']:.6g}" if 'open_loop_full_relative_l2' in va else "—"
        lines.append(f"| {epoch} | {tr['loss']:.6g} | {va['loss']:.6g} | "
                     f"{open_loop} | {va['latent_align']:.6g} | "
                     f"{va['memory_residual_ratio']:.6g} | {tr['grad_norm_before_clip']:.6g} |")
    lines += ["", f"Learning-rate schedule: {config.get('lr_schedule_epochs', config['num_epochs'])}-epoch cosine, "
              f"completed {last} epochs. "
              "No baseline was trained or reevaluated by this experiment.", ""]
    lines += ["", f"Short rollout: K={config['short_rollout_blocks']} blocks, "
              f"stride={config['short_rollout_stride']}, weight={config['short_rollout_weight']}. "
              "First predicted block is covered by the main objective; auxiliary loss covers blocks 2..K.", "",
              "| Validation component | Minimum | Epoch | Last |",
              "|---|---:|---:|---:|"]
    for key in ("posterior_objective", "prior_rollout", "short_rollout", "latent_align"):
        index = min(range(last), key=lambda i: val_history[i][key])
        lines.append(f"| {key} | {val_history[index][key]:.9g} | {index + 1} | {val_history[-1][key]:.9g} |")
    lines += ["", "| Test prediction frame | Relative L2 |", "|---|---:|"]
    curve = saved["rollout_test"]["step_relative_l2"]
    for frame in sorted({1, 3, 10, 20, 40, 91, 98, len(curve)}):
        if frame <= len(curve):
            lines.append(f"| {frame} | {curve[frame - 1]:.9g} |")
    (out / "summary.md").write_text("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    epochs = range(1, last + 1)
    for split in ("train", "val"):
        axes[0].semilogy(epochs, [x["loss"] for x in saved["history"][split]], label=split)
    if selection == "loss":
        tail_start = max(0, last - 10)
        axes[1].plot(range(tail_start + 1, last + 1), [x["loss"] for x in val_history[tail_start:]], marker=".")
        middle_title = "Last 10 epochs: validation objective"
    else:
        axes[1].semilogy(epochs, [x["open_loop_full_relative_l2"] for x in val_history])
        middle_title = f"Autonomous validation L2 ({rollout_samples} cases)"
    for split in ("val", "test"):
        curve = saved[f"rollout_{split}"]["step_relative_l2"]
        axes[2].plot(range(1, len(curve) + 1), curve, label=split)
    for ax, title in zip(axes, ("Mixed training objective", middle_title,
                                "Best checkpoint: autonomous forecast")):
        ax.set_title(title)
        ax.grid(alpha=.2)
    axes[0].legend()
    axes[2].legend()
    axes[0].set_xlabel("Epoch")
    axes[1].set_xlabel("Epoch")
    axes[2].set_xlabel("Predicted physical frame")
    fig.savefig(out / "diagnostics.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for split in ("train", "val"):
        history = saved["history"][split]
        axes[0].semilogy(epochs, [x["posterior_objective"] for x in history], label=split)
        for k in range(2, config["short_rollout_blocks"] + 1):
            axes[1].semilogy(epochs, [x[f"short_rollout_k{k}"] for x in history], label=f"{split} block {k}")
    for ax, title in zip(axes, ("Original posterior objective", "Autonomous short-branch MSE")):
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=.2)
        ax.legend()
    fig.savefig(out / "short_rollout.png", dpi=180)
    plt.close(fig)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
