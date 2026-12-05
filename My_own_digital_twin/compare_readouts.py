"""Compare paired held-out predictions for the baseline and both ablations."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from .evaluate_readout import metrics, write_csv
from .train_readout import PROJECT, RUN_DIRECTORIES, SEEDS


LABELS = {
    "baseline": "Baseline\nBatchNorm · ReLU · Gaussian RF",
    "gap": "Global average pooling\nBatchNorm · ReLU · GAP",
    "no_batchnorm": "Without BatchNorm\nReLU · Gaussian RF",
}
ALIGNMENT_FIELDS = ("image_ids", "unit_ids", "fold_ids", "seed_ids", "observed_hz")


def load_predictions(path):
    with np.load(path) as archive:
        values = {field: archive[field] for field in (*ALIGNMENT_FIELDS, "predicted_hz")}
        per_seed = archive["predicted_seed_hz"]
    if (
        not np.array_equal(values["image_ids"], np.arange(1, 1001))
        or not np.array_equal(values["seed_ids"], SEEDS)
        or values["unit_ids"].shape != (5,)
        or values["fold_ids"].shape != (1000,)
        or not np.array_equal(np.bincount(values["fold_ids"], minlength=6), [0, 200, 200, 200, 200, 200])
        or per_seed.shape != (1000, 5, 3)
        or values["observed_hz"].shape != (1000, 5)
        or values["predicted_hz"].shape != (1000, 5)
        or not np.isfinite(per_seed).all()
        or not np.isfinite(values["observed_hz"]).all()
    ):
        raise ValueError(f"Invalid OOF predictions in {path}")
    np.testing.assert_array_equal(values["predicted_hz"], per_seed.astype(np.float64).mean(axis=2))
    return values


def score_by_unit(runs, reference):
    comparisons = []
    paired_folds = []
    for i, unit_id in enumerate(reference["unit_ids"]):
        observed = reference["observed_hz"][:, i]
        baseline = reference["predicted_hz"][:, i]
        baseline_oof = metrics(observed, baseline)
        for strategy, run in runs.items():
            predicted = run["predicted_hz"][:, i]
            row = dict(unit_id=unit_id, strategy=strategy)
            fold_scores = []
            fold_deltas = []
            for fold in range(1, 6):
                mask = reference["fold_ids"] == fold
                scores = metrics(observed[mask], predicted[mask])
                base_scores = metrics(observed[mask], baseline[mask])
                deltas = {key: difference(value, base_scores[key]) for key, value in scores.items()}
                fold_scores.append(scores)
                fold_deltas.append(deltas)
                paired_folds.append(dict(unit_id=unit_id, strategy=strategy, fold=fold, **scores,
                                         **{f"delta_{key}": value for key, value in deltas.items()}))
            for key, oof in metrics(observed, predicted).items():
                row[f"oof_{key}"] = oof
                row[f"oof_delta_{key}"] = difference(oof, baseline_oof[key])
                add_fold_summary(row, key, fold_scores)
                add_fold_summary(row, key, fold_deltas, prefix="paired_delta_")
            comparisons.append(row)
    return comparisons, paired_folds


def difference(value, baseline):
    return value - baseline if value is not None and baseline is not None else None


def add_fold_summary(row, key, folds, prefix=""):
    values = [fold[key] for fold in folds if fold[key] is not None]
    row[f"{prefix}fold_mean_{key}"] = float(np.mean(values)) if values else None
    row[f"{prefix}fold_sd_{key}"] = float(np.std(values, ddof=1)) if len(values) >= 2 else None
    row[f"{prefix}fold_n_{key}"] = len(values)


def plot_scatter(path, runs, reference, comparisons, labels=LABELS, seed_note="Three-seed ensemble"):
    lookup = {(row["unit_id"], row["strategy"]): row for row in comparisons}
    fig, axes = plt.subplots(5, len(runs), figsize=(3.6 * len(runs), 16.4), layout="constrained")
    colors = ("#007785", "#38639B", "#A65031", "#744682")
    for i, unit_id in enumerate(reference["unit_ids"]):
        x = reference["observed_hz"][:, i]
        visible = np.concatenate([x, *(run["predicted_hz"][:, i] for run in runs.values())])
        lo, hi = min(0, visible.min()), visible.max()
        pad = max(1, (hi - lo) * 0.06)
        limits = lo - pad, hi + pad
        for j, (strategy, run) in enumerate(runs.items()):
            ax = axes[i, j]
            y = run["predicted_hz"][:, i]
            row = lookup[(unit_id, strategy)]
            r = "NA" if row["oof_pearson_r"] is None else f"{row['oof_pearson_r']:.3f}"
            r2 = "NA" if row["oof_r2"] is None else f"{row['oof_r2']:.3f}"
            ax.plot(limits, limits, color="#6B7280", linestyle="--", linewidth=0.85)
            ax.scatter(x, y, s=9, alpha=0.27, color=colors[j], linewidths=0)
            ax.set(xlim=limits, ylim=limits, aspect="equal")
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.tick_params(labelsize=8)
            ax.grid(color="#D9E1E8", linewidth=0.5)
            ax.set_axisbelow(True)
            ax.text(0.045, 0.95, f"$r$ = {r}\n$R^2$ = {r2}",
                    transform=ax.transAxes, va="top", fontsize=8.5)
            if i == 0:
                ax.set_title(labels[strategy], fontsize=10.5)
            if j == 0:
                ax.set_ylabel(unit_id, fontsize=9)
    fig.suptitle("Out-of-fold predictions versus observed responses\n"
                 f"1,000 images per panel · {seed_note} · Dashed line: equality",
                 fontsize=13)
    fig.supxlabel("Observed firing rate (Hz)", fontsize=11)
    fig.supylabel("OOF predicted firing rate (Hz)", fontsize=11)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def compare(output):
    runs = {strategy: load_predictions(directory / "oof_predictions.npz")
            for strategy, directory in RUN_DIRECTORIES.items()}
    reference = runs["baseline"]
    for strategy, run in runs.items():
        for key in ALIGNMENT_FIELDS:
            if not np.array_equal(run[key], reference[key]):
                raise ValueError(f"{strategy}: {key} differs from the baseline")
    comparisons, paired_folds = score_by_unit(runs, reference)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "strategy_oof_metrics.csv", comparisons)
    write_csv(output / "strategy_fold_metrics.csv", paired_folds)
    plot_scatter(output / "strategy_oof_scatter.png", runs, reference, comparisons)
    print(f"Compared {len(comparisons)} unit-strategy pairs in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT / "readout_comparison")
    compare(parser.parse_args().output)
