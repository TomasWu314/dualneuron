"""View the responses written by ``scripts/screen_stimuli.py``.

Standalone viewer: numpy + PIL + matplotlib only (no torch, no dualneuron import).

    # population overview (heatmap, response range, selectivity, one tuning curve)
    python scripts/visualize_screening.py --dir results/StimuliNNN

    # one neuron: sorted tuning curve + its least/most activating images
    python scripts/visualize_screening.py --dir results/StimuliNNN --neurons 12 47

    # the 6 most selective neurons, 5 images each
    python scripts/visualize_screening.py --dir results/StimuliNNN --top 6 --k 5

    # what the network actually saw (masked input) and save the figures
    python scripts/visualize_screening.py --dir results/StimuliNNN --neurons 12 --masked --save figs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

_IMAGE_CACHE = {}
_MASK_CACHE = {}


# ---------------------------------------------------------------------------
#  Loading
# ---------------------------------------------------------------------------

def load_results(out_dir):
    """Load ``(result, meta)`` from a screening output directory.

    ``result`` has ``responses`` (n_images x n_neurons), ``files``, ``paths``
    and ``unit_ids``; ``meta`` is the run's ``meta.json``.
    """
    out_dir = Path(out_dir)
    z = np.load(out_dir / "responses.npz")
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    result = {
        "responses": z["responses"],
        "files": z["files"].astype(str),
        "paths": z["paths"].astype(str),
        "unit_ids": z["unit_ids"],
        "dir": out_dir,
    }
    return result, meta


def neuron_stats(responses):
    """Per-neuron summary statistics (all arrays of length n_neurons)."""
    x = np.asarray(responses, dtype=np.float64)
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    mx = x.max(axis=0)
    mn = x.min(axis=0)
    q05 = np.percentile(x, 5, axis=0)
    q95 = np.percentile(x, 95, axis=0)
    centred = x - mean
    skew = (centred ** 3).mean(axis=0) / (std ** 3 + 1e-12)
    gini = np.empty(x.shape[1])
    for u in range(x.shape[1]):
        xs = np.sort(x[:, u])
        n = xs.size
        total = xs.sum()
        gini[u] = 0.0 if total == 0 else (2 * np.sum(np.arange(1, n + 1) * xs)) / (n * total) - (n + 1) / n
    return {
        "unit_id": np.arange(x.shape[1]),
        "mean": mean, "std": std, "max": mx, "min": mn,
        "range": mx - mn, "q05": q05, "q95": q95,
        "cv": std / (mean + 1e-12), "skewness": skew, "gini": gini,
    }


def _unit_index(result, unit):
    ids = np.asarray(result["unit_ids"])
    hits = np.flatnonzero(ids == unit)
    if hits.size == 0:
        raise KeyError(f"unit {unit} not in {ids.min()}..{ids.max()}")
    return int(hits[0])


# ---------------------------------------------------------------------------
#  Images
# ---------------------------------------------------------------------------

def _get_mask(meta, size):
    path = meta.get("mask_path")
    if not path or not Path(path).exists():
        return None
    key = (path, int(size))
    if key not in _MASK_CACHE:
        mask = np.load(path).astype(np.float32)
        if mask.shape != (size, size):
            mask = np.asarray(
                Image.fromarray(mask).resize((size, size), Image.BILINEAR),
                dtype=np.float32,
            )
        lo, hi = float(mask.min()), float(mask.max())
        _MASK_CACHE[key] = (mask - lo) / (hi - lo + 1e-8)
    return _MASK_CACHE[key]


def load_display_image(path, meta, masked=False):
    """The image as the model saw it geometrically (center crop -> resize), in [0, 1].

    Not z-scored: this is for looking at. ``masked`` multiplies by the RF mask so
    the visible content is exactly what the masked screening fed the network.
    """
    crop = int(meta.get("crop_size") or 200)
    size = int(meta.get("output_size") or 100)
    key = (str(path), crop, size, bool(masked))
    if key in _IMAGE_CACHE:
        return _IMAGE_CACHE[key]

    im = Image.open(path).convert("RGB")
    w, h = im.size
    left, top = int(round((w - crop) / 2.0)), int(round((h - crop) / 2.0))
    # PIL pads with black when the crop is larger than the image, like torchvision.
    im = im.crop((left, top, left + crop, top + crop))
    im = im.resize((size, size), Image.BICUBIC)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    if masked:
        mask = _get_mask(meta, size)
        if mask is not None:
            arr = arr * mask[..., None]
    if len(_IMAGE_CACHE) > 4096:
        _IMAGE_CACHE.clear()
    _IMAGE_CACHE[key] = arr
    return arr


# ---------------------------------------------------------------------------
#  Plotting helpers
# ---------------------------------------------------------------------------

def _style(ax, face="#0a0a0a"):
    ax.set_facecolor(face)
    ax.spines["bottom"].set_color("white")
    ax.spines["left"].set_color("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(colors="white", labelsize=9)
    ax.grid(True, alpha=0.15, color="white", axis="y")


def _new_figure(*args, **kwargs):
    fig = plt.figure(*args, facecolor="black", **kwargs)
    return fig


# ---------------------------------------------------------------------------
#  Figures
# ---------------------------------------------------------------------------

def plot_population(result, meta, figsize=(15, 9)):
    """Four panels: response matrix, response range, selectivity, top tuning curve."""
    resp = result["responses"]
    stats = neuron_stats(resp)
    n_img, n_unit = resp.shape

    order = np.argsort(stats["max"])[::-1]          # most responsive neuron first
    sorted_resp = np.sort(resp, axis=0)[:, order]   # ascending within each neuron
    z = (sorted_resp - sorted_resp.mean(0)) / (sorted_resp.std(0) + 1e-9)

    fig = _new_figure(figsize=figsize, constrained_layout=True)
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1])

    ax = fig.add_subplot(gs[:, 0])
    im = ax.imshow(z.T, aspect="auto", cmap="magma", origin="upper",
                   interpolation="nearest", vmin=-1.5, vmax=3.5)
    ax.set_title(f"{n_unit} neurons x {n_img} images | "
                 f"neurons sorted by max, images sorted within neuron",
                 color="white", fontsize=10)
    ax.set_xlabel("image rank", color="white")
    ax.set_ylabel(f"neuron (of {n_unit})", color="white")
    ax.tick_params(colors="white", labelsize=8)
    for s in ax.spines.values():
        s.set_color("white")
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
    cb.set_label("z-scored response", color="white")
    cb.ax.yaxis.set_tick_params(color="white", labelsize=8)
    plt.setp(cb.ax.get_yticklabels(), color="white")

    ax = fig.add_subplot(gs[0, 1])
    _style(ax)
    ax.hist(stats["max"], bins=50, color="#00d4ff", alpha=0.75, edgecolor="#00d4ff")
    ax.axvline(np.median(stats["max"]), color="#ff0080", ls="--", lw=2,
               label=f"median {np.median(stats['max']):.2f}")
    ax.set_title("Max response per neuron", color="white", fontsize=10)
    ax.set_xlabel("max predicted response", color="white")
    ax.set_ylabel("neurons", color="white")
    ax.legend(fontsize=8, facecolor="#0a0a0a", edgecolor="white", labelcolor="white")

    ax = fig.add_subplot(gs[1, 1])
    _style(ax)
    ax.hist(stats["gini"], bins=50, color="#00d4ff", alpha=0.75, edgecolor="#00d4ff")
    ax.axvline(np.median(stats["gini"]), color="#ff0080", ls="--", lw=2,
               label=f"median {np.median(stats['gini']):.3f}")
    ax.set_title("Selectivity (Gini) per neuron", color="white", fontsize=10)
    ax.set_xlabel("Gini coefficient", color="white")
    ax.set_ylabel("neurons", color="white")
    ax.legend(fontsize=8, facecolor="#0a0a0a", edgecolor="white", labelcolor="white")

    best = int(stats["unit_id"][np.argmax(stats["max"])])
    ax = fig.add_subplot(gs[2, 1])
    _style(ax)
    y = np.sort(resp[:, _unit_index(result, best)])
    ax.plot(y, color="#00d4ff", lw=1.5)
    ax.fill_between(np.arange(len(y)), y, color="#00d4ff", alpha=0.25)
    ax.axhline(y.mean(), color="#ff0080", ls="--", lw=1.5,
               label=f"mean {y.mean():.2f}")
    ax.set_title(f"Unit {best}: tuning curve (largest max)", color="white", fontsize=10)
    ax.set_xlabel("image rank", color="white")
    ax.set_ylabel("response", color="white")
    ax.legend(fontsize=8, facecolor="#0a0a0a", edgecolor="white", labelcolor="white")

    ax = fig.add_subplot(gs[2, 2])
    _style(ax)
    ax.axis("off")
    lines = [
        f"twin        {meta.get('area')}/{meta.get('backbone')} (arch {meta.get('arch')})",
        f"ensemble    {meta.get('ensemble')}   centered {meta.get('centered')}",
        f"images      {n_img} from {Path(str(meta.get('folder'))).name}",
        f"neurons     {n_unit}",
        f"geometry    crop {meta.get('crop_size')} -> {meta.get('output_size')}px, "
        f"{meta.get('channels')}ch",
        f"z-score     {meta.get('img_mean')} / {meta.get('img_std')}",
        f"L2 norm     {meta.get('norm')}",
        f"mask        {Path(str(meta.get('mask_path'))).name}",
        f"device      {meta.get('device')}   {meta.get('elapsed_sec')}s",
    ]
    ax.text(0.0, 0.98, "\n".join(lines), va="top", ha="left", color="white",
            fontsize=9, family="monospace", transform=ax.transAxes)

    fig.suptitle("Masked screening overview", color="white", fontsize=14)
    return fig


def show_neuron(result, meta, unit, k=8, masked=False, figsize=(15, 6)):
    """Sorted tuning curve plus the k least / k most activating images."""
    resp = result["responses"]
    u = _unit_index(result, unit)
    y = resp[:, u]
    order = np.argsort(y, kind="stable")
    low, high = order[:k], order[-k:][::-1]

    fig = _new_figure(figsize=figsize, constrained_layout=True)
    gs = fig.add_gridspec(3, k, height_ratios=[1.5, 1, 1])

    ax = fig.add_subplot(gs[0, :])
    _style(ax)
    ax.plot(y[order], color="#00d4ff", lw=1.5)
    ax.fill_between(np.arange(len(order)), y[order], color="#00d4ff", alpha=0.25)
    ax.axhline(y.mean(), color="white", ls=":", lw=1.2, alpha=0.6)
    ax.axvspan(0, k - 0.5, color="#ff0080", alpha=0.15, lw=0)
    ax.axvspan(len(order) - k + 0.5, len(order) - 1, color="#00d4ff", alpha=0.2, lw=0)
    ax.set_title(f"max {y.max():.2f} | min {y.min():.2f} | mean {y.mean():.2f}",
                 color="white", fontsize=10)
    ax.set_xlabel("image rank", color="white")
    ax.set_ylabel("response", color="white")

    for row, (indices, label, colour) in enumerate(
        [(low, "LOW", "#ff0080"), (high, "HIGH", "#00d4ff")], start=1
    ):
        for col, idx in enumerate(indices):
            ax = fig.add_subplot(gs[row, col])
            ax.imshow(load_display_image(result["paths"][idx], meta, masked))
            ax.axis("off")
            ax.set_title(f"{y[idx]:.2f}", color=colour, fontsize=9, pad=3)
            ax.text(0.5, -0.03, result["files"][idx], transform=ax.transAxes,
                    color="#888888", fontsize=7, ha="center", va="top")
            if col == 0:
                ax.text(-0.18, 0.5, label, transform=ax.transAxes, color=colour,
                        fontsize=11, weight="bold", rotation=90,
                        ha="center", va="center")

    fig.suptitle(f"Unit {unit}" + (" (masked input)" if masked else ""),
                 color="white", fontsize=13)
    return fig


def plot_top_neurons(result, meta, units, k=6, masked=False, figsize=None):
    """Contact sheet: one row per neuron, its k most activating images."""
    resp = result["responses"]
    m = len(units)
    figsize = figsize or (2.0 * k, 2.1 * m + 0.8)
    fig = _new_figure(figsize=figsize, constrained_layout=True)
    gs = fig.add_gridspec(m, k)

    for row, unit in enumerate(units):
        u = _unit_index(result, unit)
        y = resp[:, u]
        top = np.argsort(y, kind="stable")[-k:][::-1]
        for col, idx in enumerate(top):
            ax = fig.add_subplot(gs[row, col])
            ax.imshow(load_display_image(result["paths"][idx], meta, masked))
            ax.axis("off")
            if row == 0:
                ax.set_title(f"#{col + 1}", color="white", fontsize=9)
            ax.text(0.5, -0.03, f"{y[idx]:.2f}", transform=ax.transAxes,
                    color="#00d4ff", fontsize=8, ha="center", va="top")
            if col == 0:
                ax.text(-0.15, 0.5, f"unit {unit}\nmax {y.max():.1f}",
                        transform=ax.transAxes, color="white", fontsize=9,
                        rotation=90, va="center", ha="center")

    fig.suptitle(f"Most activating images per neuron"
                 + (" (masked input)" if masked else ""), color="white", fontsize=13)
    return fig


def print_table(result, k=20, sort_by="gini"):
    """Print the top-k neurons by ``sort_by`` (neuron_id, gini, max, mean, std)."""
    stats = neuron_stats(result["responses"])
    order = np.argsort(stats[sort_by])[::-1][:k]
    print(f"{'unit':>5} {'gini':>7} {'max':>8} {'mean':>8} {'std':>8} {'q95':>8}")
    for u in order:
        print(f"{int(stats['unit_id'][u]):>5} {stats['gini'][u]:>7.3f} "
              f"{stats['max'][u]:>8.2f} {stats['mean'][u]:>8.3f} "
              f"{stats['std'][u]:>8.2f} {stats['q95'][u]:>8.2f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Visualize a screen_stimuli.py result")
    ap.add_argument("--dir", required=True, help="screening output directory")
    ap.add_argument("--neurons", type=int, nargs="*", default=None,
                    help="unit ids to plot individually")
    ap.add_argument("--top", type=int, default=0,
                    help="also plot the N most selective neurons as a contact sheet")
    ap.add_argument("--sort", default="gini", choices=["gini", "max", "mean", "std", "cv"],
                    help="ranking used by --top / --list")
    ap.add_argument("--k", type=int, default=8, help="images per pole / per row")
    ap.add_argument("--masked", action="store_true",
                    help="show the masked input the network actually saw")
    ap.add_argument("--list", action="store_true", help="print the neuron ranking")
    ap.add_argument("--save", default=None,
                    help="directory (or .png path for a single figure) to save instead of showing")
    args = ap.parse_args(argv)

    result, meta = load_results(args.dir)
    resp = result["responses"]
    print(f"loaded {resp.shape[0]} images x {resp.shape[1]} neurons from {args.dir}")
    print(f"twin {meta.get('area')}/{meta.get('backbone')} arch {meta.get('arch')} | "
          f"ensemble {meta.get('ensemble')} | centered {meta.get('centered')} | "
          f"L2 norm {meta.get('norm')}")

    if args.list or args.top:
        print_table(result, k=args.top or 20, sort_by=args.sort)

    figs = []
    if args.neurons:
        for unit in args.neurons:
            figs.append((f"unit{int(unit):04d}", show_neuron(result, meta, unit, k=args.k,
                                                             masked=args.masked)))
    if args.top:
        stats = neuron_stats(resp)
        units = stats["unit_id"][np.argsort(stats[args.sort])[::-1][:args.top]]
        figs.append((f"top{args.top}_{args.sort}",
                     plot_top_neurons(result, meta, units, k=min(args.k, 10),
                                      masked=args.masked)))
    if not figs:
        figs.append(("overview", plot_population(result, meta)))

    if args.save:
        target = Path(args.save)
        if target.suffix.lower() == ".png" and len(figs) == 1:
            target.parent.mkdir(parents=True, exist_ok=True)
            figs[0][1].savefig(target, dpi=200, facecolor="black", bbox_inches="tight")
            print(f"saved {target}")
        else:
            target.mkdir(parents=True, exist_ok=True)
            for name, fig in figs:
                path = target / f"{name}.png"
                fig.savefig(path, dpi=200, facecolor="black", bbox_inches="tight")
                print(f"saved {path}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
