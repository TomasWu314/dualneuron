"""Fit the five-unit Triple-N readout on CPU using nested image splits."""

import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep

import numpy as np
import torch
from torch import nn

from .triple_n_dataset import DEFAULT_DATASET

PROJECT = Path(__file__).resolve().parent
DEFAULT_RUN = PROJECT / "readout_cv"
RUN_DIRECTORIES = {
    "baseline": DEFAULT_RUN,
    "gap": PROJECT / "readout_cv_gap",
    "no_batchnorm": PROJECT / "readout_cv_no_batchnorm",
}
SEEDS = (42, 43, 44)
FOLDS = range(1, 6)
LEARNING_RATES = {1: 1e-3, 2: 3e-4}


class Readout(nn.Module):
    def __init__(self, strategy="baseline", channels=1024):
        super().__init__()
        if strategy not in RUN_DIRECTORIES:
            raise ValueError(f"Unknown readout strategy: {strategy}")
        self.uses_rf = strategy != "gap"
        self.bn = nn.Identity() if strategy == "no_batchnorm" else nn.BatchNorm2d(channels, momentum=0.1)
        if self.uses_rf:
            self.center = nn.Parameter(torch.empty(5, 2).uniform_(-0.4, 0.4))
            self.sigma = nn.Parameter(torch.empty(5).uniform_(0.2, 0.5))
            coords = torch.linspace(-1, 1, 15)
            y, x = torch.meshgrid(coords, coords, indexing="ij")
            self.register_buffer("grid", torch.stack((x, y), dim=-1).reshape(-1, 2))
        self.weight = nn.Parameter(torch.empty(5, channels).normal_(std=channels**-0.5))
        self.bias = nn.Parameter(torch.zeros(5))

    def forward(self, features):
        return self.read_rectified(self.bn(features).relu())

    def read_rectified(self, features):
        x = features.flatten(2)
        if not self.uses_rf:
            return nn.functional.linear(x.mean(dim=-1), self.weight, self.bias)
        distance = (self.grid[None] - self.center[:, None]).square().sum(dim=-1)
        gaussian = (-distance / (2 * self.sigma[:, None].square())).softmax(dim=-1)
        pooled = x @ gaussian.T
        return (pooled * self.weight.T).sum(dim=1) + self.bias

    def set_stage(self, stage):
        if self.uses_rf:
            self.center.requires_grad_(stage == 2)
            self.sigma.requires_grad_(stage == 2)

    @torch.no_grad()
    def constrain_rf(self):
        self.center.clamp_(-1, 1)
        self.sigma.clamp_(0.1, 1.0)


class CachedData:
    def __init__(self):
        directory = PROJECT / "feature_map"
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        self.features = np.load(directory / manifest["feature_file"], mmap_mode="r")
        pack = torch.load(DEFAULT_DATASET, map_location="cpu", weights_only=True, mmap=True)
        self.image_ids = pack["image_ids"].tolist()
        self.unit_ids = pack["unit_ids"][:5]
        self.target = pack["response_basic"][:, :5].contiguous()
        self.valid = pack["response_basic_valid"][:, :5]
        if (
            manifest["image_ids"] != self.image_ids
            or manifest["image_filenames"] != pack["image_filenames"]
            or self.image_ids != list(range(1, 1001))
            or self.features.shape != (1000, 1024, 15, 15)
            or self.features.dtype != np.float32
            or self.target.shape != (1000, 5)
            or not (pack["unit_metadata"]["UnitType"][:5] == 1).all()
            or not (self.valid & self.target.isfinite()).all()
        ):
            raise ValueError("Unexpected or misaligned Triple-N feature and response files")
        self.checkpoint_hash = manifest["checkpoint_sha256"]

    def batch(self, rows):
        return torch.from_numpy(self.features[rows])


def make_splits(image_ids):
    ids = np.asarray(image_ids)
    outer = np.split(np.random.default_rng(42).permutation(ids), 5)
    splits = []
    for fold, test in enumerate(outer, 1):
        remaining = np.setdiff1d(ids, test)
        shuffled = np.random.default_rng(1000 + fold).permutation(remaining)
        splits.append({
            "fold": fold,
            "train": sorted(shuffled[100:].tolist()),
            "validation": sorted(shuffled[:100].tolist()),
            "test": sorted(test.tolist()),
        })
    if sorted(image for split in splits for image in split["test"]) != sorted(image_ids):
        raise ValueError("Outer test folds must cover each image once")
    return splits


def read_strategy_splits(image_ids, strategy):
    splits = make_splits(image_ids)
    if strategy != "baseline":
        reference = json.loads((DEFAULT_RUN / "splits.json").read_text(encoding="utf-8"))
        if splits != reference:
            raise ValueError("Current image splits differ from the baseline splits")
        return reference
    return splits


def atomic_save(value, path):
    with NamedTemporaryFile(dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            torch.save(value, output)
            output.close()
            for attempt in range(7):
                try:
                    os.replace(temporary, path)
                    break
                except PermissionError:
                    if os.name != "nt" or attempt == 6:
                        raise
                    sleep(0.05 * 2**attempt)
        finally:
            output.close()
            temporary.unlink(missing_ok=True)


def snapshot(model):
    return {key: value.detach().clone() for key, value in model.state_dict().items()}


@torch.inference_mode()
def predict(data, model, rows, batch_size):
    model.eval()
    return torch.cat([model(data.batch(batch)) for batch in batches(rows, batch_size)])


def batches(rows, batch_size):
    for start in range(0, len(rows), batch_size):
        yield rows[start:start + batch_size]


def record_epoch(model, stage, epoch, **metrics):
    record = dict(stage=stage, epoch=epoch, **metrics)
    if model.uses_rf:
        record.update(center=model.center.tolist(), sigma=model.sigma.tolist())
    return record


def train_one(data, split, seed, settings, path, strategy="baseline"):
    train = np.asarray(split["train"]) - 1
    validation = np.asarray(split["validation"]) - 1
    mean = data.target[train].mean(dim=0)
    std = data.target[train].std(dim=0, correction=0)
    if (std <= 0).any():
        raise ValueError(f"Constant training response in fold {split['fold']}")
    target = (data.target - mean) / std
    torch.manual_seed(seed)
    model = Readout(strategy, channels=data.features.shape[1])
    penalty = torch.abs if settings.get("regularization") == "l1" else torch.square
    rng = np.random.default_rng(seed)
    signature = dict(split=split, seed=seed, settings=settings, unit_ids=data.unit_ids,
                     checkpoint_sha256=data.checkpoint_hash, strategy=strategy)
    state = dict(signature=signature, stage=1, epoch=0, stale=0, latest=snapshot(model),
                 best={}, history=[record_epoch(model, 0, 0)], optimizer=None,
                 complete=False, mean=mean, std=std, sampler=rng.bit_generator.state)
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        saved_signature = {"strategy": "baseline", **state["signature"]}
        if saved_signature != signature:
            raise ValueError(f"Resume settings or data mismatch at {path}")
        if state["complete"]:
            return
        model.load_state_dict(state["latest"])
        rng.bit_generator.state = state["sampler"]

    while not state["complete"]:
        stage = state["stage"]
        model.set_stage(stage)
        optimizer = torch.optim.Adam(
            [p for p in model.parameters() if p.requires_grad], lr=LEARNING_RATES[stage]
        )
        if state["optimizer"] is not None:
            optimizer.load_state_dict(state["optimizer"])
        for epoch in range(state["epoch"] + 1, settings[f"stage{stage}_epochs"] + 1):
            model.train()
            train_sse = 0.0
            for batch in batches(rng.permutation(train), settings["batch_size"]):
                optimizer.zero_grad(set_to_none=True)
                error = (model(data.batch(batch)) - target[batch]).square()
                loss = error.mean() + 1e-3 * penalty(model.weight).sum(dim=1).mean()
                loss.backward()
                optimizer.step()
                if stage == 2 and model.uses_rf:
                    model.constrain_rf()
                train_sse += error.detach().sum().item()
            val_mse = (predict(data, model, validation, settings["batch_size"])
                       - target[validation]).square().mean().item()
            train_mse = train_sse / (len(train) * len(data.unit_ids))
            if not np.isfinite([train_mse, val_mse]).all():
                raise ValueError(f"Non-finite loss in fold {split['fold']} seed {seed}")
            state["history"].append(record_epoch(model, stage, epoch,
                                                 val_mse=val_mse, train_mse=train_mse))
            latest = snapshot(model)
            best = state["best"].get(stage)
            if best is None or val_mse < best["val_mse"]:
                state["best"][stage] = dict(stage=stage, epoch=epoch,
                                           val_mse=val_mse, model=latest)
                state["stale"] = 0
            else:
                state["stale"] += 1
            state.update(epoch=epoch, latest=latest, optimizer=optimizer.state_dict(),
                         sampler=rng.bit_generator.state)
            finished_stage = state["stale"] >= 10 or epoch == settings[f"stage{stage}_epochs"]
            if finished_stage and stage == 1:
                model.load_state_dict(state["best"][1]["model"])
                state["history"].append(record_epoch(
                    model, 2, 0, restored_stage1_epoch=state["best"][1]["epoch"]
                ))
                state.update(stage=2, epoch=0, stale=0, latest=snapshot(model), optimizer=None)
            elif finished_stage:
                state["complete"] = True
            atomic_save(state, path)
            if epoch == 1 or epoch % 5 == 0 or finished_stage:
                print(f"{strategy} fold {split['fold']} seed {seed} stage {stage} epoch {epoch}: "
                      f"val MSE {val_mse:.5f}", flush=True)
            if finished_stage:
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", choices=RUN_DIRECTORIES, default="baseline")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--stage1-epochs", type=int, default=40)
    parser.add_argument("--stage2-epochs", type=int, default=80)
    parser.add_argument("--fold", type=int, choices=FOLDS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    settings = {key: getattr(args, key) for key in ("batch_size", "threads", "stage1_epochs", "stage2_epochs")}
    if min(settings.values()) < 1:
        parser.error("Batch size, thread count and epoch limits must be positive")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    data = CachedData()
    splits = read_strategy_splits(data.image_ids, args.strategy)
    output = (args.output or RUN_DIRECTORIES[args.strategy]).resolve()
    if output in RUN_DIRECTORIES.values() and output != RUN_DIRECTORIES[args.strategy]:
        parser.error("Output directory belongs to a different strategy")
    output.mkdir(parents=True, exist_ok=True)
    (output / "splits.json").write_text(json.dumps(splits, indent=2) + "\n", encoding="utf-8")
    for split in splits:
        if args.fold is None or split["fold"] == args.fold:
            for seed in (SEEDS if args.seed is None else (args.seed,)):
                path = output / f"fold{split['fold']}_seed{seed}.pt"
                train_one(data, split, seed, settings, path, args.strategy)


if __name__ == "__main__":
    main()
