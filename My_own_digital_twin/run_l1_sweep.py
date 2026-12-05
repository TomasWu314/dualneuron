"""Train the L1 sweep with the previously validated no-BatchNorm protocol."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch

from .run_pca_no_batchnorm import DEFAULT_OUTPUT as PCA_RESULTS
from .run_pca_no_batchnorm import load_reference
from .run_pca_readout import ProjectedData
from .run_sampled_rf import DEFAULT_OUTPUT as FULL_RESULTS
from .run_sampled_rf import SEED, SETTINGS, initialize_fit, save_epoch, step_readout
from .train_readout import CachedData, PROJECT, Readout, batches

DEFAULT_OUTPUT = PROJECT / "readout_l1_sweep"
WIDTHS = {"full": 1024, "pca384": 384}
MULTIPLIERS = (0.1, 0.3, 1.0, 3.0, 10.0)


def paired_splits(data):
    splits = json.loads((PCA_RESULTS / "splits.json").read_text(encoding="utf-8"))
    load_reference(data, splits)
    return splits


def architecture_data(data, split, architecture):
    if architecture == "full":
        return data
    folder = PCA_RESULTS / f"fold{split['fold']}"
    pca = torch.load(folder / "pca.pt", weights_only=True, map_location="cpu")
    signature = pca["signature"]
    if (signature["train_ids"] != split["train"]
            or signature["checkpoint_sha256"] != data.checkpoint_hash):
        raise ValueError("Saved PCA was fitted on different training images or features")
    maps = np.load(folder / "projected_features.npy", mmap_mode="r")
    if maps.shape != (1000, 512, 15, 15) or maps.dtype != np.float32:
        raise ValueError("Unexpected projected-feature cache")
    return ProjectedData(data, maps[:, :384], 384)


def checkpoint_path(output, architecture, fold, multiplier):
    if multiplier == 1.0:
        if architecture == "full":
            return FULL_RESULTS / f"fold{fold}_no_batchnorm_seed{SEED}.pt"
        return PCA_RESULTS / f"fold{fold}" / f"pca384_seed{SEED}.pt"
    return output / architecture / f"fold{fold}_lambda{multiplier:g}_seed{SEED}.pt"


def settings_for(multiplier):
    return {**SETTINGS, "l1": SETTINGS["l1"] * multiplier}


def load_fit(output, architecture, features, split, multiplier):
    path = checkpoint_path(output, architecture, split["fold"], multiplier)
    state = torch.load(path, weights_only=True, map_location="cpu")
    signature = state["signature"]
    effective_settings = {**signature["settings"], "max_epochs": SETTINGS["max_epochs"]}
    if (not state["complete"] or state["decays"] != SETTINGS["max_decays"]
            or signature["strategy"] != "no_batchnorm" or signature["split"] != split
            or signature["unit_ids"] != features.unit_ids or signature["seed"] != SEED
            or signature["checkpoint_sha256"] != features.checkpoint_hash
            or effective_settings != settings_for(multiplier)
            or state["best"]["model"]["weight"].shape != (5, WIDTHS[architecture])):
        raise ValueError(f"Invalid or incomplete sweep checkpoint: {path}")
    return state


@dataclass
class SweepMember:
    model: Readout
    optimizer: torch.optim.Optimizer
    rng: np.random.Generator
    state: dict
    target: torch.Tensor
    settings: dict
    path: Path


def fit_group(data, split, jobs):
    """Share rectified image batches across independent deterministic readouts."""
    train = np.asarray(split["train"]) - 1
    validation = np.asarray(split["validation"]) - 1
    members = [SweepMember(*initialize_fit(data, split, "no_batchnorm", path, config, train),
                           config, path) for path, config in jobs]
    batch_size = jobs[0][1]["batch_size"]
    if any(member.settings["batch_size"] != batch_size for member in members):
        raise ValueError("All sweep members must use the same batch size")

    while pending := [member for member in members if not member.state["complete"]]:
        # A mid-save interruption can leave members at different epochs.
        previous_epoch = min(member.state["epoch"] for member in pending)
        active = [member for member in pending if member.state["epoch"] == previous_epoch]
        order = active[0].rng.permutation(train)
        for member in active[1:]:
            np.testing.assert_array_equal(member.rng.permutation(train), order)
        train_sse = [0.0] * len(active)
        for member in active:
            member.model.train()
        for batch in batches(order, batch_size):
            x = data.batch(batch).relu()
            for i, member in enumerate(active):
                prediction = member.model.read_rectified(x)
                train_sse[i] += step_readout(member.model, member.optimizer, member.settings,
                                             prediction, member.target[batch])
        for member in active:
            member.model.eval()
        with torch.inference_mode():
            predictions = [[] for member in active]
            for batch in batches(validation, batch_size):
                x = data.batch(batch).relu()
                for values, member in zip(predictions, active):
                    values.append(member.model.read_rectified(x))
        for member, values, sse in zip(active, predictions, train_sse):
            val_mse = (torch.cat(values) - member.target[validation]).square().mean().item()
            train_mse = sse / (len(train) * len(data.unit_ids))
            save_epoch(member.model, member.optimizer, member.rng, member.state, member.settings,
                       member.path, previous_epoch + 1, train_mse, val_mse)


def run(output, architectures, selected_fold=None):
    data = CachedData()
    splits = paired_splits(data)
    output.mkdir(parents=True, exist_ok=True)
    for architecture in architectures:
        (output / architecture).mkdir(exist_ok=True)
        for split in splits:
            fold = split["fold"]
            if selected_fold is not None and fold != selected_fold:
                continue
            features = architecture_data(data, split, architecture)
            print(f"{architecture} fold {fold}: λ/λ₀ = {MULTIPLIERS}", flush=True)
            jobs = [(checkpoint_path(output, architecture, fold, multiplier), settings_for(multiplier))
                    for multiplier in MULTIPLIERS if multiplier != 1.0]
            fit_group(features, split, jobs)
            for multiplier in MULTIPLIERS:
                load_fit(output, architecture, features, split, multiplier)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--architecture", choices=WIDTHS)
    parser.add_argument("--fold", type=int, choices=range(1, 6))
    args = parser.parse_args()
    torch.set_num_threads(SETTINGS["threads"])
    torch.set_num_interop_threads(1)
    run(args.output, (args.architecture,) if args.architecture else WIDTHS.keys(), args.fold)
