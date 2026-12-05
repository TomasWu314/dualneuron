"""Export sampling-center and width histories from the completed experiment."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .evaluate_readout import write_csv
from .run_sampled_rf import DEFAULT_OUTPUT, SEED


def plot(output):
    fig, axes = plt.subplots(5, 2, figsize=(10, 13), layout="constrained")
    colors = plt.get_cmap("tab10").colors
    records = []
    last_epoch = 0
    for fold in range(1, 6):
        path = output / f"fold{fold}_sampled_rf_seed{SEED}.pt"
        state = torch.load(path, map_location="cpu", weights_only=True)
        if not state["complete"] or state["signature"]["strategy"] != "sampled_rf":
            raise ValueError(f"Incomplete or mismatched sampled-RF checkpoint: {path}")
        history = state["history"]
        epochs = np.array([row["epoch"] for row in history])
        last_epoch = max(last_epoch, epochs[-1])
        scales = np.array([row["sigma"] for row in history])
        centers = np.array([row["center"] for row in history])
        caps = [state["signature"]["settings"]["sigma_initial"],
                *(row["sigma_cap"] for row in history[1:])]
        best_index = np.flatnonzero(epochs == state["best"]["epoch"]).item()
        color = colors[fold - 1]
        for i, unit in enumerate(state["signature"]["unit_ids"]):
            left, right = axes[i]
            xx, yy = centers[:, i].T
            left.plot(xx, yy, color=color, linewidth=1)
            left.scatter(xx[0], yy[0], facecolors="none", edgecolors=color, s=23)
            left.scatter(xx[best_index], yy[best_index], marker="x", color=color, s=25)
            left.set(xlim=(-1, 1), ylim=(1, -1), aspect="equal", ylabel=unit)
            right.plot(epochs, scales[:, i], color=color, label=f"Fold {fold}", linewidth=1.2)
            right.scatter(epochs[best_index], scales[best_index, i], marker="x", color=color, s=25)
            if fold == 1:
                anneal_epochs = state["signature"]["settings"]["anneal_epochs"]
                right.plot(epochs[:anneal_epochs + 1], caps[:anneal_epochs + 1],
                           "--", color="0.4", label="Sigma cap")
                right.axhline(state["signature"]["settings"]["sigma_final_cap"],
                              color="0.75", linestyle=":", linewidth=1)
            right.set_ylim(0, 0.85)
            for j, epoch in enumerate(epochs):
                records.append(dict(fold=fold, unit_id=unit, epoch=epoch, x=xx[j], y=yy[j],
                                    sigma=scales[j, i], sigma_cap=caps[j], selected=j == best_index))
    axes[0, 0].set_title("RF center trajectory")
    axes[0, 1].set_title("Sampling width (sigma)")
    for ax in axes[:, 1]:
        ax.set_xlim(0, last_epoch * 1.02)
    axes[-1, 0].set_xlabel("Feature-map x")
    axes[-1, 1].set_xlabel("Epoch")
    axes[0, 1].legend(ncols=2, fontsize=8)
    fig.suptitle("Sampled Gaussian RF · open circle: initialization · x: best validation epoch")
    fig.savefig(output / "sampled_rf_trajectories.png", dpi=180, facecolor="white")
    plt.close(fig)
    write_csv(output / "sampled_rf_history.csv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    plot(parser.parse_args().output)
