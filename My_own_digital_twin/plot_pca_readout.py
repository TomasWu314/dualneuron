"""Draw paired OOF prediction-versus-observation plots for the L1 experiment."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .compare_readouts import plot_scatter
from .evaluate_readout import metrics
from .run_pca_readout import DEFAULT_OUTPUT


def plot(directory):
    with np.load(directory / "oof_predictions.npz") as data:
        reference = {key: data[key] for key in ("unit_ids", "observed_hz")}
        names = ["full", *(name for name in data.files if name.startswith("pca"))]
        if len(names) != 2 or data["seed"].item() != 42:
            raise ValueError("Expected a full-channel and PCA comparison with seed 42")
        runs = {name: {"predicted_hz": data[name]} for name in names}
        np.testing.assert_array_equal(data["image_ids"], np.arange(1, 1001))
    with (directory / "oof_metrics.csv").open(encoding="utf-8-sig", newline="") as handle:
        comparisons = list(csv.DictReader(handle))
    for row in comparisons:
        col = reference["unit_ids"].tolist().index(row["unit_id"])
        computed = metrics(reference["observed_hz"][:, col], runs[row["strategy"]]["predicted_hz"][:, col])
        for key, score in computed.items():
            field = f"oof_{key}"
            saved = float(row[field]) if row[field] else None
            if saved != score:
                raise ValueError(f"Saved metric mismatch for {row['unit_id']} {row['strategy']}")
            row[field] = score
    labels = {"full": "Full channels\n1,024 features", names[1]: f"Fold-local PCA\n{names[1][3:]} components"}
    plot_scatter(directory / "oof_scatter.png", runs, reference, comparisons, labels, "Seed 42 · L1")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    plot(parser.parse_args().output)
