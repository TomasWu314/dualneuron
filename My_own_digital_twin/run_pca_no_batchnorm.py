"""Compare fold-local PCA widths against the no-BatchNorm Gaussian RF readout."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .compare_readouts import plot_scatter, score_by_unit
from .evaluate_readout import write_csv
from .run_pca_readout import ProjectedData, make_response_splits, prepare_projection, split_diagnostics
from .run_sampled_rf import DEFAULT_OUTPUT as REFERENCE
from .run_sampled_rf import SEED, SETTINGS, build_readout, fit
from .train_readout import CachedData, PROJECT, predict

WIDTHS = (208, 384, 512)
STRATEGY = "no_batchnorm"
DEFAULT_OUTPUT = PROJECT / "readout_pca_no_batchnorm"


def load_reference(data, splits):
    recorded = json.loads((REFERENCE / "splits.json").read_text(encoding="utf-8"))
    if recorded != splits:
        raise ValueError("Current image splits differ from the no-BatchNorm experiment")
    input_path = REFERENCE / "oof_predictions.npz"
    with np.load(input_path) as archive:
        np.testing.assert_array_equal(archive["image_ids"], data.image_ids)
        np.testing.assert_array_equal(archive["unit_ids"], data.unit_ids)
        np.testing.assert_array_equal(archive["observed_hz"], data.target.numpy())
        if archive["seed"].item() != SEED:
            raise ValueError("Reference OOF predictions use a different seed")
        reference = dict(unit_ids=data.unit_ids, fold_ids=archive["fold_ids"],
                         observed_hz=archive["observed_hz"], predicted_hz=archive[STRATEGY])
    if reference["predicted_hz"].shape != (1000, 5) or not np.isfinite(reference["predicted_hz"]).all():
        raise ValueError("Incomplete reference OOF predictions")
    for split in splits:
        fold = split["fold"]
        np.testing.assert_array_equal(np.flatnonzero(reference["fold_ids"] == fold) + 1, split["test"])
        path = REFERENCE / f"fold{fold}_{STRATEGY}_seed{SEED}.pt"
        state = torch.load(path, weights_only=True, map_location="cpu")
        signature = state["signature"]
        settings = {**signature["settings"], "max_epochs": SETTINGS["max_epochs"]}
        if (not state["complete"] or state["decays"] != SETTINGS["max_decays"]
                or signature["strategy"] != STRATEGY or signature["split"] != split
                or signature["seed"] != SEED or signature["unit_ids"] != data.unit_ids
                or signature["checkpoint_sha256"] != data.checkpoint_hash or settings != SETTINGS):
            raise ValueError(f"Reference checkpoint protocol mismatch: {path}")
    return reference


def run(output):
    data = CachedData()
    splits = make_response_splits(data, n_bins=SETTINGS["n_bins"])
    reference = load_reference(data, splits)
    output.mkdir(parents=True, exist_ok=True)
    split_file = output / "splits.json"
    if split_file.exists() and json.loads(split_file.read_text(encoding="utf-8")) != splits:
        raise ValueError(f"Existing splits differ in {output}")
    split_file.write_text(json.dumps(splits, indent=2) + "\n", encoding="utf-8")
    write_csv(output / "response_balance.csv", split_diagnostics(data, splits))

    labels = {"baseline": "Full channels\n1,024 features",
              **{f"pca{width}": f"Fold-local PCA\n{width} components" for width in WIDTHS}}
    runs = {"baseline": reference}
    runs.update({f"pca{width}": {"predicted_hz": np.full_like(reference["observed_hz"], np.nan)}
                 for width in WIDTHS})
    variances = []
    selection = []
    for split in splits:
        fold = split["fold"]
        folder = output / f"fold{fold}"
        folder.mkdir(exist_ok=True)
        projected, ratios = prepare_projection(data, split, max(WIDTHS), folder)
        cumulative = ratios.cumsum()
        rows = np.asarray(split["test"]) - 1
        for width in WIDTHS:
            name = f"pca{width}"
            print(f"Fold {fold}, {name}, variance {cumulative[width - 1]:.6f}", flush=True)
            features = ProjectedData(data, projected.features[:, :width], width)
            state = fit(features, split, STRATEGY, folder / f"{name}_seed{SEED}.pt")
            chosen = state["best"]
            model = build_readout(STRATEGY, channels=width)
            model.load_state_dict(chosen["model"])
            yhat = predict(features, model, rows, SETTINGS["batch_size"])
            runs[name]["predicted_hz"][rows] = (yhat * state["std"] + state["mean"]).numpy()
            variances.append(dict(fold=fold, channels=width, variance_kept=cumulative[width - 1]))
            selection.append(dict(fold=fold, strategy=name, best_epoch=chosen["epoch"],
                                  final_epoch=state["epoch"], decays=state["decays"],
                                  best_val_mse=chosen["val_mse"]))
    predictions = {name: item["predicted_hz"] for name, item in runs.items()}
    if not all(np.isfinite(yhat).all() for yhat in predictions.values()):
        raise ValueError("Incomplete or non-finite OOF predictions")
    comparisons, by_fold = score_by_unit(runs, reference)
    write_csv(output / "pca_variance.csv", variances)
    write_csv(output / "checkpoint_selection.csv", selection)
    write_csv(output / "oof_metrics.csv", comparisons)
    write_csv(output / "fold_metrics.csv", by_fold)
    np.savez(output / "oof_predictions.npz", image_ids=data.image_ids, unit_ids=data.unit_ids,
             fold_ids=reference["fold_ids"], seed=SEED, observed_hz=reference["observed_hz"],
             **predictions)
    plot_scatter(output / "oof_scatter.png", runs, reference, comparisons, labels,
                 "Seed 42 · MSE + L1 · No BatchNorm")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(SETTINGS["threads"])
    torch.set_num_interop_threads(1)
    run(args.output)
