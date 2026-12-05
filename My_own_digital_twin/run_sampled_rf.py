"""Compare deterministic and sampled Gaussian RFs on matched response-stratified folds."""

import argparse
from itertools import count
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .compare_readouts import plot_scatter, score_by_unit
from .evaluate_readout import write_csv
from .run_pca_readout import make_response_splits, split_diagnostics
from .train_readout import CachedData, PROJECT, Readout, atomic_save, batches, predict, record_epoch, snapshot

DEFAULT_OUTPUT = PROJECT / "readout_sampled_rf"
LABELS = {
    "baseline": "Shared BatchNorm\nDeterministic Gaussian RF",
    "no_batchnorm": "Without BatchNorm\nDeterministic Gaussian RF",
    "sampled_rf": "Without BatchNorm\nSampled Gaussian RF",
}
SEED = 42
SETTINGS = dict(n_bins=20, batch_size=64, threads=2, lr=3e-4, lr_factor=0.3, patience=5,
                max_decays=4, max_epochs=None, min_delta=1e-6, l1=1e-3,
                sigma_initial=0.8, sigma_final_cap=0.15, sigma_floor=0.02, anneal_epochs=20)


class SampledReadout(Readout):
    """Use independent training samples per image and unit, and centers during eval."""

    def __init__(self):
        super().__init__("no_batchnorm")
        with torch.no_grad():
            self.sigma.fill_(SETTINGS["sigma_initial"])

    def positions(self, features):
        positions = self.center.expand(len(features), -1, -1)
        if self.training:
            positions = positions + torch.randn_like(positions) * self.sigma.view(1, -1, 1)
        return positions.clamp(-1, 1)

    def forward(self, features):
        grid = self.positions(features).unsqueeze(1)
        sampled = F.grid_sample(features.relu(), grid, mode="bilinear", align_corners=True).squeeze(2)
        return (sampled * self.weight.T).sum(dim=1) + self.bias

    @torch.no_grad()
    def constrain_rf(self, cap):
        self.center.clamp_(-1, 1)
        self.sigma.clamp_(SETTINGS["sigma_floor"], cap)


def sigma_cap(epoch):
    fraction = min(1.0, (epoch - 1) / (SETTINGS["anneal_epochs"] - 1))
    return SETTINGS["sigma_initial"] * (
        SETTINGS["sigma_final_cap"] / SETTINGS["sigma_initial"]
    ) ** fraction


def build_readout(strategy, channels=1024):
    if strategy == "sampled_rf":
        if channels != 1024:
            raise ValueError("The sampled RF experiment expects 1024 channels")
        return SampledReadout()
    return Readout(strategy, channels=channels)


def initialize_fit(data, split, strategy, path, settings, train):
    torch.manual_seed(SEED)
    model = build_readout(strategy, channels=data.features.shape[1])
    rng = np.random.default_rng(SEED)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["lr"])
    signature = dict(strategy=strategy, split=split, seed=SEED, settings=settings,
                     unit_ids=data.unit_ids, checkpoint_sha256=data.checkpoint_hash)
    mean, std = data.target[train].mean(0), data.target[train].std(0, correction=0)
    if (std <= 0).any():
        raise ValueError("A training target is constant")
    target = (data.target - mean) / std
    state = dict(signature=signature, mean=mean, std=std, epoch=0, stale=0, decays=0,
                 plateau_best=float("inf"), best=None, history=[record_epoch(model, 0, 0)],
                 complete=False)
    if path.exists():
        state = torch.load(path, weights_only=True, map_location="cpu")
        saved_signature = state["signature"]
        saved_settings = {**saved_signature["settings"], "max_epochs": settings["max_epochs"]}
        if {**saved_signature, "settings": saved_settings} != signature:
            raise ValueError(f"Checkpoint protocol differs from requested settings: {path}")
        if state["decays"] == settings["max_decays"] or (
            settings["max_epochs"] is not None and state["epoch"] >= settings["max_epochs"]
        ):
            return model, optimizer, rng, state, target
        state["signature"] = signature
        state["complete"] = False
        model.load_state_dict(state["latest"])
        optimizer.load_state_dict(state["optimizer"])
        rng.bit_generator.state = state["sampler"]
        torch.set_rng_state(state["torch_rng"])
    return model, optimizer, rng, state, target


def step_readout(model, optimizer, settings, prediction, target, cap=None):
    optimizer.zero_grad(set_to_none=True)
    error = (prediction - target).square()
    loss = error.mean() + settings["l1"] * model.weight.abs().sum(dim=1).mean()
    loss.backward()
    optimizer.step()
    if cap is None:
        model.constrain_rf()
    else:
        model.constrain_rf(cap)
    return error.detach().sum().item()


def save_epoch(model, optimizer, rng, state, settings, path, epoch, train_mse, val_mse, cap=None):
    split = state["signature"]["split"]
    strategy = state["signature"]["strategy"]
    if not np.isfinite([train_mse, val_mse]).all():
        raise ValueError(f"Non-finite loss for {strategy}, fold {split['fold']}")
    latest = snapshot(model)
    if state["best"] is None or val_mse < state["best"]["val_mse"]:
        state["best"] = dict(epoch=epoch, val_mse=val_mse, model=latest)
    if val_mse < state["plateau_best"] - settings["min_delta"]:
        state.update(plateau_best=val_mse, stale=0)
    else:
        state["stale"] += 1
    epoch_lr = optimizer.param_groups[0]["lr"]
    if state["stale"] == settings["patience"]:
        for group in optimizer.param_groups:
            group["lr"] *= settings["lr_factor"]
        state["decays"] += 1
        state["stale"] = 0
    state["history"].append(record_epoch(model, 1, epoch, val_mse=val_mse,
                                         train_mse=train_mse, lr=epoch_lr,
                                         decays=state["decays"], sigma_cap=cap))
    complete = state["decays"] == settings["max_decays"] or epoch == settings["max_epochs"]
    state.update(epoch=epoch, latest=latest, optimizer=optimizer.state_dict(),
                 sampler=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                 complete=complete)
    atomic_save(state, path)
    if epoch == 1 or epoch % 10 == 0 or complete:
        print(f"Fold {split['fold']} {strategy} λ={settings['l1']:.4g} epoch {epoch} "
              f"val MSE {val_mse:.5f} decays {state['decays']}", flush=True)


def fit(data, split, strategy, path, *, settings=None):
    settings = SETTINGS if settings is None else settings
    train = np.asarray(split["train"]) - 1
    validation = np.asarray(split["validation"]) - 1
    model, optimizer, rng, state, target = initialize_fit(data, split, strategy, path, settings, train)
    if state["complete"]:
        return state
    for epoch in count(state["epoch"] + 1):
        sampled = strategy == "sampled_rf"
        cap = sigma_cap(epoch) if sampled else None
        model.train()
        if sampled:
            model.constrain_rf(cap)
        train_sse = 0.0
        for batch in batches(rng.permutation(train), settings["batch_size"]):
            train_sse += step_readout(model, optimizer, settings, model(data.batch(batch)), target[batch], cap)
        val_mse = (predict(data, model, validation, settings["batch_size"])
                   - target[validation]).square().mean().item()
        train_mse = train_sse / (len(train) * len(data.unit_ids))
        save_epoch(model, optimizer, rng, state, settings, path, epoch, train_mse, val_mse, cap)
        if state["complete"]:
            return state
    raise RuntimeError(f"No complete checkpoint: {path}")


def run(output):
    data = CachedData()
    splits = make_response_splits(data, n_bins=SETTINGS["n_bins"])
    output.mkdir(parents=True, exist_ok=True)
    split_file = output / "splits.json"
    if split_file.exists() and json.loads(split_file.read_text(encoding="utf-8")) != splits:
        raise ValueError(f"Splits differ from existing output {split_file}")
    split_file.write_text(json.dumps(splits, indent=2) + "\n", encoding="utf-8")
    write_csv(output / "response_balance.csv", split_diagnostics(data, splits))
    fold_ids = np.zeros(len(data.image_ids), dtype=int)
    observed = data.target.numpy().astype(np.float64)
    runs = {name: {"predicted_hz": np.full_like(observed, np.nan)} for name in LABELS}
    selection = []
    for split in splits:
        fold = split["fold"]
        rows = np.asarray(split["test"]) - 1
        fold_ids[rows] = fold
        for strategy, run_data in runs.items():
            path = output / f"fold{fold}_{strategy}_seed{SEED}.pt"
            state = fit(data, split, strategy, path)
            chosen = state["best"]
            model = build_readout(strategy)
            model.load_state_dict(chosen["model"])
            yhat = predict(data, model, rows, SETTINGS["batch_size"])
            run_data["predicted_hz"][rows] = (yhat * state["std"] + state["mean"]).numpy()
            selection.append(dict(fold=fold, strategy=strategy, best_epoch=chosen["epoch"],
                                  final_epoch=state["epoch"], decays=state["decays"],
                                  best_val_mse=chosen["val_mse"]))
    predictions = {name: item["predicted_hz"] for name, item in runs.items()}
    if not np.array_equal(np.bincount(fold_ids), [0, 200, 200, 200, 200, 200]):
        raise ValueError("Unexpected outer fold sizes")
    if not all(np.isfinite(yhat).all() for yhat in predictions.values()):
        raise ValueError("Missing or non-finite OOF predictions")
    reference = dict(unit_ids=data.unit_ids, fold_ids=fold_ids, observed_hz=observed,
                     predicted_hz=predictions["baseline"])
    comparisons, by_fold = score_by_unit(runs, reference)
    write_csv(output / "oof_metrics.csv", comparisons)
    write_csv(output / "fold_metrics.csv", by_fold)
    write_csv(output / "checkpoint_selection.csv", selection)
    np.savez(output / "oof_predictions.npz", image_ids=data.image_ids, unit_ids=data.unit_ids,
             fold_ids=fold_ids, seed=SEED, observed_hz=observed, **predictions)
    plot_scatter(output / "oof_scatter.png", runs, reference, comparisons, LABELS, "Seed 42 · MSE + L1")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(SETTINGS["threads"])
    torch.set_num_interop_threads(1)
    run(args.output)
