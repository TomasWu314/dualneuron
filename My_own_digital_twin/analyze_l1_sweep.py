"""Score paired OOF predictions and compare fold weights in common coordinates."""

import argparse
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .evaluate_readout import metrics, write_csv
from .run_l1_sweep import DEFAULT_OUTPUT, MULTIPLIERS, PCA_RESULTS, WIDTHS, architecture_data
from .run_l1_sweep import load_fit, paired_splits, settings_for
from .run_sampled_rf import SEED, SETTINGS, build_readout
from .train_readout import CachedData, predict

EPSILONS = {"exact": 0.0, "1e_4": 1e-4, "1e_3": 1e-3, "1e_2": 1e-2}
PAIRS = tuple(combinations(range(5), 2))


def calibration_metrics(y, prediction):
    centered = prediction - prediction.mean()
    ss = centered @ centered
    slope = float(centered @ (y - y.mean()) / ss) if ss else None
    return {
        "calibration_slope": slope,
        "calibration_intercept_hz": float(y.mean() - slope * prediction.mean()) if slope is not None else None,
        "predicted_sd_over_observed_sd": float(prediction.std() / y.std()) if y.std() else None,
    }


def activation_gate(data):
    """Mean derivative of ReLU at each channel and spatial position on common probes."""
    counts = np.zeros(data.features.shape[1:], dtype=np.int32)
    for i in range(0, 1000, 8):
        counts += np.count_nonzero(data.features[i:i + 8] > 0, axis=0)
    return counts.reshape(len(counts), -1) / 1000


def effective_weights(saved, std, gate, basis):
    """Mean rate gradient for additive raw-channel offsets across the common probe images."""
    w = saved["weight"].numpy().astype(np.float64)
    grid, center, sigma = (saved[key].numpy().astype(np.float64) for key in ("grid", "center", "sigma"))
    log_weights = -np.square(grid[None] - center[:, None]).sum(-1) / (2 * sigma[:, None]**2)
    gaussian = np.exp(log_weights - log_weights.max(axis=1, keepdims=True))
    gaussian /= gaussian.sum(axis=1, keepdims=True)
    native = w * (gaussian @ gate.T)
    mapped = native if basis is None else native @ basis.T
    return std.numpy()[:, None] * mapped


def signed_cosine(x, y):
    norms = np.linalg.norm(x) * np.linalg.norm(y)
    return float(x @ y / norms) if norms else None


def top_jaccard(x, y):
    def top(vector):
        idx = np.argsort(-np.abs(vector), kind="stable")[:100]
        return set(idx[vector[idx] != 0])
    a, b = top(x), top(y)
    return len(a & b) / len(a | b) if a or b else None


def mean_defined(values):
    valid = [value for value in values if value is not None]
    return float(np.mean(valid)) if valid else None


def identity(architecture, multiplier):
    return dict(architecture=architecture, lambda_multiplier=multiplier, l1=settings_for(multiplier)["l1"])


def collect(output):
    data = CachedData()
    splits = paired_splits(data)
    observed = data.target.numpy().astype(np.float64)
    raw_gate = activation_gate(data)
    with np.load(PCA_RESULTS / "oof_predictions.npz") as old:
        np.testing.assert_array_equal(old["image_ids"], data.image_ids)
        np.testing.assert_array_equal(old["unit_ids"], data.unit_ids)
        np.testing.assert_array_equal(old["observed_hz"], observed)
        reference = {name: old[key] for name, key in (("full", "baseline"), ("pca384", "pca384"))}
        fold_ids = old["fold_ids"]
    predictions = np.full((len(WIDTHS), len(MULTIPLIERS), 1000, 5), np.nan, dtype=np.float64)
    effective = np.zeros((len(WIDTHS), len(MULTIPLIERS), 5, 5, 1024), dtype=np.float64)
    full_coefficients = np.zeros((len(MULTIPLIERS), 5, 5, 1024), dtype=np.float64)
    fold_rows = []
    for a, architecture in enumerate(WIDTHS):
        for split in splits:
            fold = split["fold"]
            rows = np.asarray(split["test"]) - 1
            np.testing.assert_array_equal(rows, np.flatnonzero(fold_ids == fold))
            features = architecture_data(data, split, architecture)
            if architecture == "full":
                gate, basis = raw_gate, None
            else:
                gate = activation_gate(features)
                path = PCA_RESULTS / f"fold{fold}" / "pca.pt"
                basis = torch.load(path, weights_only=True, map_location="cpu")["basis"][:, :384].numpy()
            for l, multiplier in enumerate(MULTIPLIERS):
                state = load_fit(output, architecture, features, split, multiplier)
                best = state["best"]
                saved = best["model"]
                model = build_readout("no_batchnorm", WIDTHS[architecture])
                model.load_state_dict(saved)
                predicted = (predict(features, model, rows, SETTINGS["batch_size"])
                             * state["std"] + state["mean"]).numpy()
                predictions[a, l, rows] = predicted
                effective[a, l, fold - 1] = effective_weights(saved, state["std"], gate, basis)
                if architecture == "full":
                    full_coefficients[l, fold - 1] = saved["weight"].numpy()
                for j, unit in enumerate(data.unit_ids):
                    weight = saved["weight"][j].abs().numpy().astype(np.float64)
                    row = dict(**identity(architecture, multiplier), unit_id=unit, fold=fold,
                               total_weights=len(weight), epoch=best["epoch"],
                               **metrics(observed[rows, j], predicted[:, j].astype(np.float64)),
                               **calibration_metrics(observed[rows, j], predicted[:, j].astype(np.float64)))
                    for key, eps in EPSILONS.items():
                        row[f"nonzero_{key}"] = int(np.count_nonzero(weight > eps))
                    fold_rows.append(row)
        np.testing.assert_array_equal(predictions[a, MULTIPLIERS.index(1.0)], reference[architecture])
    if not np.isfinite(predictions).all() or not np.isfinite(effective).all():
        raise ValueError("The sweep has missing or invalid results")
    return data, observed, fold_ids, predictions, effective, full_coefficients, fold_rows


def summarize(data, observed, predictions, effective, full_coefficients, fold_rows):
    unit_rows = []
    pairs = []
    for a, architecture in enumerate(WIDTHS):
        for l, multiplier in enumerate(MULTIPLIERS):
            keys = identity(architecture, multiplier)
            for j, unit in enumerate(data.unit_ids):
                rows = [row for row in fold_rows if row["architecture"] == architecture
                        and row["lambda_multiplier"] == multiplier and row["unit_id"] == unit]
                y, p = observed[:, j], predictions[a, l, :, j]
                result = dict(**keys, unit_id=unit, total_weights=WIDTHS[architecture],
                              **{f"oof_{k}": v for k, v in
                                 (metrics(y, p) | calibration_metrics(y, p)).items()})
                for key in EPSILONS:
                    counts = [row[f"nonzero_{key}"] for row in rows]
                    result[f"fold_mean_nonzero_{key}"] = float(np.mean(counts))
                    result[f"fold_min_nonzero_{key}"] = min(counts)
                    result[f"fold_max_nonzero_{key}"] = max(counts)
                result["fold_mean_sparsity_1e_3"] = 1 - (
                    result["fold_mean_nonzero_1e_3"] / WIDTHS[architecture]
                )
                current = []
                for i, k in PAIRS:
                    x1, x2 = effective[a, l, [i, k], j]
                    raw_cos = None
                    if architecture == "full":
                        raw_cos = signed_cosine(*full_coefficients[l, [i, k], j])
                    item = dict(**keys, unit_id=unit, fold_a=i + 1, fold_b=k + 1,
                                effective_cosine=signed_cosine(x1, x2),
                                effective_top100_jaccard=top_jaccard(x1, x2),
                                native_coefficient_cosine=raw_cos)
                    current.append(item)
                    pairs.append(item)
                for key in ("effective_cosine", "effective_top100_jaccard", "native_coefficient_cosine"):
                    result[f"pair_mean_{key}"] = mean_defined([row[key] for row in current])
                unit_rows.append(result)
    summary = []
    for architecture in WIDTHS:
        for multiplier in MULTIPLIERS:
            rows = [row for row in unit_rows if row["architecture"] == architecture
                    and row["lambda_multiplier"] == multiplier]
            fields = ("oof_pearson_r", "oof_mse_hz2", "oof_r2", "fold_mean_nonzero_1e_3",
                      "fold_mean_sparsity_1e_3", "oof_calibration_slope",
                      "oof_predicted_sd_over_observed_sd", "pair_mean_effective_cosine",
                      "pair_mean_effective_top100_jaccard", "pair_mean_native_coefficient_cosine")
            summary.append(dict(**identity(architecture, multiplier),
                                **{f"unit_mean_{k}": mean_defined([row[k] for row in rows]) for k in fields}))
    return unit_rows, pairs, summary


def plot(output, unit_rows, summary):
    panels = {
        "oof_pearson_r": "OOF Pearson r",
        "oof_mse_hz2": "OOF MSE (Hz²)",
        "fold_mean_nonzero_1e_3": "Weights above 0.001",
        "oof_calibration_slope": "OOF calibration slope",
        "pair_mean_effective_cosine": "Across-fold cosine",
        "pair_mean_effective_top100_jaccard": "Across-fold top-100 Jaccard",
    }
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.3), layout="constrained")
    for ax, (key, title) in zip(axes.ravel(), panels.items()):
        for architecture, color in (("full", "#007785"), ("pca384", "#A65031")):
            group = [row for row in unit_rows if row["architecture"] == architecture]
            for unit in dict.fromkeys(row["unit_id"] for row in group):
                values = [row[key] for row in group if row["unit_id"] == unit]
                ax.plot(MULTIPLIERS, [np.nan if v is None else v for v in values],
                        color=color, alpha=0.23, linewidth=1)
            values = [row[f"unit_mean_{key}"] for row in summary if row["architecture"] == architecture]
            ax.plot(MULTIPLIERS, [np.nan if v is None else v for v in values], "o-", color=color,
                    label="Full (1,024)" if architecture == "full" else "PCA-384")
        if key == "oof_calibration_slope":
            ax.axhline(1, color="0.5", linestyle="--", linewidth=1)
        ax.set_title(title)
        ax.set_xscale("log")
        ax.set_xticks(MULTIPLIERS, ["0.1", "0.3", "1", "3", "10"])
        ax.set_xlabel("L1 strength (× reference)")
        ax.grid(alpha=0.22)
    axes[0, 0].legend()
    fig.suptitle("L1 sweep on matched held-out predictions · bold: mean across five units")
    fig.savefig(output / "l1_tradeoffs.png", dpi=180, facecolor="white")
    plt.close(fig)


def analyze(output):
    data, observed, fold_ids, predictions, effective, full_coefficients, fold_rows = collect(output)
    units, pairs, summary = summarize(data, observed, predictions, effective, full_coefficients, fold_rows)
    write_csv(output / "fold_metrics.csv", fold_rows)
    write_csv(output / "oof_metrics.csv", units)
    write_csv(output / "fold_pair_stability.csv", pairs)
    write_csv(output / "l1_summary.csv", summary)
    np.savez(output / "predictions_and_gradients.npz", architecture=list(WIDTHS), lambda_multiplier=MULTIPLIERS,
             l1=[settings_for(m)["l1"] for m in MULTIPLIERS], unit_ids=data.unit_ids,
             image_ids=data.image_ids, fold_ids=fold_ids, seed=SEED, observed_hz=observed,
             predicted_hz=predictions, effective_channel_gradient=effective)
    plot(output, units, summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    torch.set_num_threads(SETTINGS["threads"])
    analyze(parser.parse_args().output)
