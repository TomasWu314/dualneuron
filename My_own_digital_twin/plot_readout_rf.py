"""Plot RFs using only checkpoints and histories after Stage 2 updates."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch

from .evaluate_readout import load_runs
from .train_readout import CachedData, DEFAULT_RUN, SEEDS


def load_rf(directory, data):
    runs = []
    for split, seed, state in load_runs(directory, data):
        best = state["best"].get(2)
        if best is None or best["stage"] != 2 or best["epoch"] < 1:
            continue
        history = [entry for entry in state["history"] if entry["stage"] == 2 and entry["epoch"] > 0]
        chosen = [entry for entry in history if entry["epoch"] == best["epoch"]]
        if len(chosen) != 1 or "val_mse" not in chosen[0]:
            raise ValueError("Stage 2 RF checkpoint has no matching optimization history")
        center, sigma = best["model"]["center"].numpy(), best["model"]["sigma"].numpy()
        np.testing.assert_array_equal(center, np.asarray(chosen[0]["center"], dtype=np.float32))
        np.testing.assert_array_equal(sigma, np.asarray(chosen[0]["sigma"], dtype=np.float32))
        grid = best["model"]["grid"].numpy()
        logits = -np.square(grid[None] - center[:, None]).sum(axis=-1) / (2 * sigma[:, None]**2)
        weights = np.exp(logits - logits.max(axis=1, keepdims=True))
        weights /= weights.sum(axis=1, keepdims=True)
        runs.append(dict(fold=split["fold"], seed=seed, history=history, selected=chosen[0],
                         center=center, sigma=sigma, maps=weights.reshape(5, 15, 15)))
    if not runs:
        raise ValueError("No RF checkpoints with completed Stage 2 updates")
    return runs


def heatmaps(directory, units, runs):
    all_maps = np.stack([run["maps"] for run in runs])
    mean_maps = all_maps.mean(axis=0)
    centers = np.stack([run["center"] for run in runs])
    np.savez(directory / "rf_stage2.npz", unit_ids=units,
             folds=[run["fold"] for run in runs], seeds=[run["seed"] for run in runs],
             epochs=[run["selected"]["epoch"] for run in runs], centers=centers,
             sigma=np.stack([run["sigma"] for run in runs]), maps=all_maps, mean_maps=mean_maps)
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.6), layout="constrained")
    vmax = mean_maps.max()
    for i, ax in enumerate(axes):
        edge = 1 + 1 / 14
        image = ax.imshow(mean_maps[i], extent=(-edge, edge, edge, -edge),
                          vmin=0, vmax=vmax, cmap="magma")
        ax.scatter(centers[:, i, 0], centers[:, i, 1], s=18, facecolors="none", edgecolors="white")
        ax.set(xlim=(-edge, edge), ylim=(edge, -edge), title=units[i], xlabel="RF x")
    axes[0].set_ylabel("RF y (downward)")
    fig.colorbar(image, ax=axes, label="Gaussian weight")
    fig.suptitle(f"Mean Stage 2 RF maps (n = {len(runs)} checkpoints per unit)")
    fig.savefig(directory / "rf_heatmaps.png", dpi=160)
    plt.close(fig)


def histories(directory, units, runs, trajectory):
    fig, axes = plt.subplots(5, 5, figsize=(15, 13), layout="constrained")
    colors = dict(zip(SEEDS, ("tab:blue", "tab:orange", "tab:green")))
    for i, unit in enumerate(units):
        for fold, ax in enumerate(axes[i], 1):
            for run in runs:
                if run["fold"] != fold:
                    continue
                color, history, selected = colors[run["seed"]], run["history"], run["selected"]
                if trajectory:
                    x, y = np.asarray([row["center"][i] for row in history]).T
                    chosen = selected["center"][i]
                else:
                    x = [row["epoch"] for row in history]
                    y = [row["sigma"][i] for row in history]
                    chosen = (selected["epoch"], selected["sigma"][i])
                ax.plot(x, y, marker=".", markersize=2, linewidth=1, color=color)
                ax.scatter(x[0], y[0], marker="o", facecolors="none", edgecolors=color, s=25)
                ax.scatter(*chosen, marker="x", color=color, s=30)
            if i == 0:
                ax.set_title(f"Fold {fold}")
            if fold == 1:
                ax.set_ylabel(f"{unit}\n" + ("RF y" if trajectory else "RF sigma"))
            if i == 4:
                ax.set_xlabel("RF x" if trajectory else "Stage 2 epoch")
            if trajectory:
                ax.set(xlim=(-1.03, 1.03), ylim=(1.03, -1.03), aspect="equal")
            else:
                ax.set_ylim(0.08, 1.02)
            ax.grid(alpha=0.2)
    fig.legend([Line2D([], [], color=color) for color in colors.values()],
               [f"Seed {seed}" for seed in colors], loc="outside lower center", ncol=3)
    label = "RF center trajectories" if trajectory else "RF sigma by epoch"
    fig.suptitle(f"{label} after Stage 2 updates  |  open circle: first epoch  |  x: selected epoch")
    filename = "rf_center_trajectories.png" if trajectory else "rf_sigma_curves.png"
    fig.savefig(directory / filename, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    torch.set_num_threads(2)
    data = CachedData()
    runs = load_rf(args.output, data)
    heatmaps(args.output, data.unit_ids, runs)
    histories(args.output, data.unit_ids, runs, trajectory=True)
    histories(args.output, data.unit_ids, runs, trajectory=False)
