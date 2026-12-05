"""Evaluate the three-seed ensembles on the five held-out folds."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from .train_readout import CachedData, RUN_DIRECTORIES, Readout, SEEDS, predict, read_strategy_splits


def write_csv(path, records):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def load_runs(directory, data, strategy="baseline"):
    for split in read_strategy_splits(data.image_ids, strategy):
        fold = split["fold"]
        for seed in SEEDS:
            state = torch.load(directory / f"fold{fold}_seed{seed}.pt", weights_only=True)
            signature = state["signature"]
            if (not state["complete"] or signature["split"] != split
                    or signature["unit_ids"] != data.unit_ids or signature["seed"] != seed
                    or signature["checkpoint_sha256"] != data.checkpoint_hash
                    or signature.get("strategy", "baseline") != strategy):
                raise ValueError(f"Incomplete or mismatched run for fold {fold}, seed {seed}")
            yield split, seed, state


def metrics(observed, predicted):
    residual = np.square(observed - predicted)
    y = observed - observed.mean()
    p = predicted - predicted.mean()
    y_ss, p_ss = np.dot(y, y), np.dot(p, p)
    return {
        "pearson_r": float(np.dot(y, p) / np.sqrt(y_ss * p_ss)) if y_ss and p_ss else None,
        "r2": float(1 - residual.sum() / y_ss) if y_ss else None,
        "mse_hz2": float(residual.mean()),
    }


def evaluate(directory, strategy="baseline"):
    data = CachedData()
    model = Readout(strategy)
    seed_predictions = np.full((1000, 5, len(SEEDS)), np.nan, dtype=np.float32)
    fold_ids = np.zeros(1000, dtype=np.int8)
    provenance = []
    for split, seed, state in load_runs(directory, data, strategy):
        fold = split["fold"]
        chosen = min(state["best"].values(), key=lambda saved: saved["val_mse"])
        rows = np.asarray(split["test"]) - 1
        model.load_state_dict(chosen["model"])
        yhat = predict(data, model, rows, state["signature"]["settings"]["batch_size"])
        seed_predictions[rows, :, SEEDS.index(seed)] = (yhat * state["std"] + state["mean"]).numpy()
        fold_ids[rows] = fold
        rf = state["best"].get(2)
        provenance.append({
            "fold": fold, "seed": seed, "prediction_stage": chosen["stage"],
            "prediction_epoch": chosen["epoch"], "prediction_val_mse": chosen["val_mse"],
            "rf_stage2_epoch": rf["epoch"] if model.uses_rf and rf is not None and rf["epoch"] > 0 else None,
        })
    if not np.isfinite(seed_predictions).all() or not (np.bincount(fold_ids, minlength=6)[1:] == 200).all():
        raise ValueError("Incomplete or non-finite OOF predictions")
    ensemble = seed_predictions.astype(np.float64).mean(axis=-1)
    observed = data.target.numpy().astype(np.float64)
    reports = []
    fold_rows = []
    for col, unit_id in enumerate(data.unit_ids):
        per_fold = []
        for fold in range(1, 6):
            rows = fold_ids == fold
            scores = metrics(observed[rows, col], ensemble[rows, col])
            per_fold.append(scores)
            fold_rows.append(dict(unit_id=unit_id, fold=fold, **scores))
        summary = dict(unit_id=unit_id)
        for name, score in metrics(observed[:, col], ensemble[:, col]).items():
            values = [scores[name] for scores in per_fold if scores[name] is not None]
            summary[f"oof_{name}"] = score
            summary[f"fold_mean_{name}"] = float(np.mean(values)) if values else None
            summary[f"fold_sd_{name}"] = float(np.std(values, ddof=1)) if len(values) >= 2 else None
            summary[f"fold_n_{name}"] = len(values)
        reports.append(summary)
    np.savez(directory / "oof_predictions.npz", image_ids=data.image_ids, unit_ids=data.unit_ids,
             seed_ids=SEEDS, fold_ids=fold_ids, observed_hz=observed, predicted_hz=ensemble,
             predicted_seed_hz=seed_predictions)
    write_csv(directory / "fold_metrics.csv", fold_rows)
    write_csv(directory / "oof_metrics.csv", reports)
    write_csv(directory / "checkpoint_selection.csv", provenance)
    for row in reports:
        print(row["unit_id"], {key: value for key, value in row.items() if key.startswith("oof_")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", choices=RUN_DIRECTORIES, default="baseline")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    evaluate(args.output or RUN_DIRECTORIES[args.strategy], args.strategy)
