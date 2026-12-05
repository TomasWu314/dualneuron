"""Train and compare full-channel and fold-local PCA readouts with L1."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .evaluate_readout import metrics, write_csv
from .train_readout import CachedData, PROJECT, Readout, atomic_save, batches, predict, train_one

SEED = 42
N_BINS = 50
DEFAULT_OUTPUT = PROJECT / "readout_pca_l1"
SETTINGS = dict(batch_size=8, threads=2, stage1_epochs=40, stage2_epochs=80, regularization="l1")


def rank_bins(response, rng, n_bins=N_BINS):
    """Assign equal-frequency rank groups, randomly breaking tied responses."""
    n, units = response.shape
    labels = np.empty((n, units), dtype=int)
    for unit in range(units):
        order = rng.permutation(n)
        order = order[np.argsort(response[order, unit], kind="stable")]
        labels[order, unit] = unit * n_bins + np.arange(n) * n_bins // n
    return labels


def stratify(response, capacities, rng, *, refine_validation=False, n_bins=N_BINS):
    """Greedily balance marginal response bins while enforcing exact group sizes."""
    labels = rank_bins(response, rng, n_bins)
    capacity = np.array(capacities)
    counts = np.bincount(labels.ravel(), minlength=response.shape[1] * n_bins)
    demand = capacity[:, None] / len(response) * counts[None, :]
    order = rng.permutation(len(labels))
    assigned = np.full(len(labels), -1, dtype=int)
    while counts.any():
        rare = np.flatnonzero(counts == counts[counts > 0].min())
        label = rng.choice(rare)
        rows = order[(assigned[order] == -1) & (labels[order] == label).any(axis=1)]
        for row in rows:
            candidates = np.flatnonzero(capacity > 0)
            scores = demand[candidates, label]
            candidates = candidates[scores == scores.max()]
            scores = demand[candidates[:, None], labels[row]].sum(axis=1)
            candidates = candidates[scores == scores.max()]
            group = rng.choice(candidates[capacity[candidates] == capacity[candidates].max()])
            assigned[row] = group
            capacity[group] -= 1
            demand[group, labels[row]] -= 1
            counts[labels[row]] -= 1
    if (assigned < 0).any() or capacity.any():
        raise ValueError("Stratification did not fill the requested split sizes")
    if refine_validation:
        balance_validation(assigned, labels, n_bins)
    return assigned


def balance_validation(assigned, labels, n_bins):
    """Swap paired images to reduce cumulative validation-bin imbalance."""
    units = labels.shape[1]
    n_labels = units * n_bins
    expected = np.bincount(labels.ravel(), minlength=n_labels) * (np.mean(assigned == 1))
    for _ in range(200):
        validation = np.flatnonzero(assigned == 1)
        train = np.flatnonzero(assigned == 0)
        actual = np.bincount(labels[validation].ravel(), minlength=n_labels)
        cdf_error = (actual - expected).reshape(units, n_bins).cumsum(axis=1)
        prefix = np.pad(cdf_error.cumsum(axis=1), ((0, 0), (1, 0)))
        delta = np.zeros((len(validation), len(train)))
        for unit in range(units):
            before = labels[validation, unit][:, None] % n_bins
            after = labels[train, unit][None, :] % n_bins
            delta += np.abs(before - after) + 2 * (prefix[unit, before] - prefix[unit, after])
        i, j = np.unravel_index(delta.argmin(), delta.shape)
        if delta[i, j] >= -1e-8:
            return
        assigned[validation[i]], assigned[train[j]] = 0, 1


def make_response_splits(data, n_bins=N_BINS):
    response = data.target.numpy()
    rng = np.random.default_rng(SEED)
    outer = stratify(response, [200] * 5, rng, n_bins=n_bins)
    indices = np.arange(len(response))
    splits = []
    for fold in range(5):
        test = indices[outer == fold]
        remaining = indices[outer != fold]
        inner = stratify(response[remaining], [700, 100], rng, refine_validation=True, n_bins=n_bins)
        splits.append(dict(fold=fold + 1, train=(remaining[inner == 0] + 1).tolist(),
                           validation=(remaining[inner == 1] + 1).tolist(), test=(test + 1).tolist()))
    return splits


def split_diagnostics(data, splits):
    reports = []
    for split in splits:
        for i, unit_id in enumerate(data.unit_ids):
            reference = np.sort(data.target[:, i].numpy())
            cdf = np.searchsorted(reference, reference, side="right") / len(reference)
            for group in ("train", "validation", "test"):
                values = np.sort(data.target[np.asarray(split[group]) - 1, i].numpy())
                quantiles = np.quantile(values, [0.1, 0.5, 0.9])
                distance = np.max(np.abs(np.searchsorted(values, reference, side="right") / len(values) - cdf))
                reports.append(dict(fold=split["fold"], unit_id=unit_id, split=group, n=len(values),
                                    mean_hz=float(values.mean()), std_hz=float(values.std()),
                                    zero_fraction=float(np.mean(values == 0)), p10_hz=quantiles[0],
                                    median_hz=quantiles[1], p90_hz=quantiles[2], ks_vs_full=distance))
    return reports


@torch.inference_mode()
def fit_pca(data, train, components):
    """Accumulate training-patch covariance in batches and diagonalize in float64."""
    channels = data.features.shape[1]
    sums = torch.zeros(channels, dtype=torch.float64)
    gram = torch.zeros((channels, channels), dtype=torch.float64)
    count = 0
    for rows in batches(np.asarray(train) - 1, 8):
        patches = data.batch(rows).permute(0, 2, 3, 1).reshape(-1, channels).to(torch.float64)
        sums += patches.sum(dim=0)
        gram.addmm_(patches.T, patches)
        count += len(patches)
    mean = sums / count
    covariance = (gram - torch.outer(sums, mean)) / (count - 1)
    values, vectors = torch.linalg.eigh(covariance)
    values = values.flip(0).clamp_min_(0)
    basis = vectors[:, -components:].flip(1).contiguous()
    # Fix each component's sign by its largest absolute loading.
    pivots = basis.abs().argmax(dim=0)
    basis *= basis[pivots, torch.arange(components)].sign()
    return dict(mean=mean.float(), basis=basis.float(), explained_variance_ratio=values / values.sum(),
                train_patch_count=count)


class ProjectedData:
    def __init__(self, data, features, components):
        self.features = features
        self.target = data.target
        self.unit_ids = data.unit_ids
        self.checkpoint_hash = f"{data.checkpoint_hash}:pca:{components}"

    def batch(self, rows):
        return torch.from_numpy(self.features[rows])


@torch.inference_mode()
def prepare_projection(data, split, components, output):
    state_path = output / "pca.pt"
    cache_path = output / "projected_features.npy"
    signature = dict(checkpoint_sha256=data.checkpoint_hash, train_ids=split["train"], components=components)
    if state_path.exists():
        state = torch.load(state_path, weights_only=True, map_location="cpu")
        if state["signature"] != signature:
            raise ValueError(f"PCA settings differ from {state_path}")
    else:
        state = fit_pca(data, split["train"], components)
        state["signature"] = signature
        atomic_save(state, state_path)
    shape = (len(data.target), components, *data.features.shape[2:])
    if not cache_path.exists():
        with TemporaryDirectory(dir=output) as directory:
            pending = Path(directory) / cache_path.name
            cache = np.lib.format.open_memmap(pending, mode="w+", dtype=np.float32, shape=shape)
            try:
                for rows in batches(np.arange(len(data.target)), 8):
                    x = data.batch(rows).permute(0, 2, 3, 1)
                    transformed = ((x - state["mean"]) @ state["basis"]).permute(0, 3, 1, 2)
                    if not torch.isfinite(transformed).all():
                        raise ValueError("Non-finite PCA features")
                    cache[rows] = transformed.numpy()
                cache.flush()
            finally:
                del cache
            pending.rename(cache_path)
    packed = np.load(cache_path, mmap_mode="r")
    if packed.shape != shape or packed.dtype != np.float32:
        raise ValueError(f"Invalid PCA feature cache {cache_path}")
    print(f"Fold {split['fold']} PCA-{components} variance: "
          f"{state['explained_variance_ratio'][:components].sum().item():.6f}", flush=True)
    return ProjectedData(data, packed, components), state["explained_variance_ratio"].numpy()


def test_prediction(data, split, path):
    state = torch.load(path, weights_only=True, map_location="cpu")
    if not state["complete"]:
        raise ValueError(f"Incomplete fit {path}")
    chosen = min(state["best"].values(), key=lambda saved: saved["val_mse"])
    model = Readout(channels=data.features.shape[1])
    model.load_state_dict(chosen["model"])
    rows = np.asarray(split["test"]) - 1
    predicted = predict(data, model, rows, SETTINGS["batch_size"])
    return (predicted * state["std"] + state["mean"]).numpy(), chosen


def run(output, components):
    data = CachedData()
    output.mkdir(parents=True, exist_ok=True)
    splits = make_response_splits(data)
    (output / "splits.json").write_text(json.dumps(splits, indent=2) + "\n", encoding="utf-8")
    write_csv(output / "response_balance.csv", split_diagnostics(data, splits))
    names = ("full", f"pca{components}")
    predictions = {name: np.full((1000, 5), np.nan, dtype=np.float64) for name in names}
    fold_ids = np.zeros(1000, dtype=int)
    variance_rows = []
    selected = []
    for split in splits:
        fold = split["fold"]
        folder = output / f"fold{fold}"
        folder.mkdir(exist_ok=True)
        rows = np.asarray(split["test"]) - 1
        fold_ids[rows] = fold
        for name in names:
            print(f"Fold {fold}, L1 strategy {name}", flush=True)
            features = data
            if name != "full":
                features, ratios = prepare_projection(data, split, components, folder)
                cumulative = np.cumsum(ratios)
                variance_rows.append(dict(fold=fold, channels=components, variance_kept=cumulative[components - 1],
                                          channels_90=int(np.searchsorted(cumulative, 0.90)) + 1,
                                          channels_95=int(np.searchsorted(cumulative, 0.95)) + 1))
            path = folder / f"{name}_seed{SEED}.pt"
            train_one(features, split, SEED, SETTINGS, path)
            predicted, chosen = test_prediction(features, split, path)
            predictions[name][rows] = predicted
            selected.append(dict(fold=fold, strategy=name, stage=chosen["stage"], epoch=chosen["epoch"],
                                 validation_mse=chosen["val_mse"]))
    if not np.array_equal(np.bincount(fold_ids), [0, 200, 200, 200, 200, 200]):
        raise ValueError("Each image must contribute one OOF prediction")
    if not all(np.isfinite(values).all() for values in predictions.values()):
        raise ValueError("Incomplete or non-finite OOF predictions")
    observed = data.target.numpy().astype(np.float64)
    write_csv(output / "pca_variance.csv", variance_rows)
    write_csv(output / "checkpoint_selection.csv", selected)
    np.savez(output / "oof_predictions.npz", image_ids=data.image_ids, unit_ids=data.unit_ids,
             fold_ids=fold_ids, seed=SEED, observed_hz=observed, **predictions)
    report_metrics(output, observed, predictions, data.unit_ids, fold_ids)


def report_metrics(output, observed, predictions, units, fold_ids):
    overall = []
    folded = []
    for j, unit in enumerate(units):
        y = observed[:, j]
        baseline = metrics(y, predictions["full"][:, j])
        for name, array in predictions.items():
            p = array[:, j]
            row = dict(unit_id=unit, strategy=name)
            per_fold = []
            for fold in range(1, 6):
                mask = fold_ids == fold
                scores = metrics(y[mask], p[mask])
                per_fold.append(scores)
                folded.append(dict(unit_id=unit, strategy=name, fold=fold, **scores))
            for key, score in metrics(y, p).items():
                values = [item[key] for item in per_fold if item[key] is not None]
                row[f"oof_{key}"] = score
                row[f"delta_{key}"] = None if score is None or baseline[key] is None else score - baseline[key]
                row[f"fold_mean_{key}"] = float(np.mean(values)) if values else None
                row[f"fold_sd_{key}"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
                row[f"fold_n_{key}"] = len(values)
            overall.append(row)
    write_csv(output / "oof_metrics.csv", overall)
    write_csv(output / "fold_metrics.csv", folded)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--components", type=int, default=500)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if not 1 <= args.components < 1024:
        parser.error("--components must be between 1 and 1023")
    torch.set_num_threads(SETTINGS["threads"])
    torch.set_num_interop_threads(1)
    run(args.output, args.components)
