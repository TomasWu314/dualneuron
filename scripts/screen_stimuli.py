"""Masked ("MAI/LAI") screening of a local image folder with a dualneuron twin.

Standalone: nothing in the ``dualneuron`` package is modified. The twin geometry
(input size, crop size, z-score stats), the receptive-field mask and the L2 norm
are read from :mod:`dualneuron.twins.registry`, so a staged twin screens with
exactly the constants its own ``screening/run.py`` uses:

    center crop -> resize -> tensor -> z-score -> RF mask -> L2 norm

The preprocessing chain is the one from ``screening/sets.py::RenderedImages``
(same transforms, same order); only the file discovery differs, because that
dataset reads ``*.png`` only.

Output (default ``results/<folder name>/``):
    responses.npz   responses (n_images x n_neurons), files, paths, unit_ids
    sorted.npz      responses_sorted, image_indices (ascending per neuron)
    meta.json       every setting and its provenance

Example
-------
    python scripts/screen_stimuli.py \\
        --folder "D:/data/StimuliNNN" \\
        --out results/StimuliNNN \\
        --device cpu
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from dotenv import load_dotenv
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
# nets.py reads DATA_DIR/MODELS_DIR at import time, so .env must be loaded first.
if (_REPO_ROOT / ".env").exists():
    load_dotenv(_REPO_ROOT / ".env", override=False)

from dualneuron.screening.sets import MaskTransform, NormTransform  # noqa: E402
from dualneuron.twins import registry  # noqa: E402
from dualneuron.twins.nets import load_model  # noqa: E402

IMAGE_EXTS = (".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp")
DEFAULT_PATTERN = r"^\d+$"  # stems like 0001, 0002, ... (keeps MFOB*.bmp out)


# ---------------------------------------------------------------------------
#  File discovery
# ---------------------------------------------------------------------------

def find_images(folder, pattern=DEFAULT_PATTERN, exts=IMAGE_EXTS):
    """Image files in ``folder`` (non-recursive), in natural order.

    ``pattern`` is matched against the file stem (``""`` disables filtering).
    Numeric stems sort numerically, everything else after them by name.
    """
    root = Path(folder)
    if not root.is_dir():
        raise NotADirectoryError(f"not a directory: {root}")
    rx = re.compile(pattern) if pattern else None
    files = [
        p for p in root.iterdir()
        if p.is_file() and p.suffix.lower() in exts and (rx is None or rx.search(p.stem))
    ]
    files.sort(key=lambda p: (0, int(p.stem), p.name) if p.stem.isdigit() else (1, 0, p.name))
    return files


# ---------------------------------------------------------------------------
#  Dataset: the masked-screening pipeline for arbitrary image files
# ---------------------------------------------------------------------------

class MaskedFolderImages(Dataset):
    """Local images preprocessed exactly like ``RenderedImages`` with
    ``use_center_crop/use_resize_output/use_normalize/use_mask/use_norm`` on.

    Args:
        files: Image paths.
        spec: The twin's :class:`~dualneuron.twins.registry.TwinSpec`.
        mask: 2D RF mask (non-zero inside the aperture).
        norm: Target L2 norm of the masked stimulus.
        crop_size: Center-crop side (default: the twin's screening crop).
        output_size: Final square input side (default: the twin's input size).
        bg_value: Value outside the mask, in z-scored units.
    """

    def __init__(self, files, spec, mask, norm, crop_size=None, output_size=None, bg_value=0.0):
        self.files = list(files)
        self.num_channels = spec.channels
        crop_size = crop_size or spec.crop_size
        output_size = output_size or spec.input_size

        tlist = [
            transforms.CenterCrop(crop_size),
            transforms.Resize((output_size, output_size)),
        ]
        if self.num_channels == 1:
            tlist.append(transforms.Grayscale())
        tlist += [
            transforms.ToTensor(),
            transforms.Normalize(
                [spec.img_mean / 255.0] * self.num_channels,
                [spec.img_std / 255.0] * self.num_channels,
            ),
            MaskTransform(mask, bg_value),
            NormTransform(norm),
        ]
        self.transform = transforms.Compose(tlist)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = self.files[idx]
        image = Image.open(path)
        if self.num_channels == 3:
            image = image.convert("RGB")
        return self.transform(image), str(path)


# ---------------------------------------------------------------------------
#  Screening
# ---------------------------------------------------------------------------

@torch.no_grad()
def _run_model(model, loader, device, desc, log_every):
    outs = None
    seen = 0
    for images, _ in tqdm(loader, desc=desc, ncols=100, mininterval=log_every):
        pred = model(images.to(device, non_blocking=True)).detach().cpu().float()
        if outs is None:
            outs = torch.empty((len(loader.dataset), pred.shape[1]), dtype=torch.float32)
        outs[seen:seen + len(pred)] = pred
        seen += len(pred)
    if outs is None:
        raise RuntimeError("no images were screened")
    return outs.numpy()


def screen_folder(
    folder,
    out_dir=None,
    *,
    arch="v4",
    area="v4",
    backbone="staged",
    ensemble=True,
    centered=False,
    weights_dir=None,
    device="cpu",
    batch_size=32,
    num_workers=0,
    pattern=DEFAULT_PATTERN,
    exts=IMAGE_EXTS,
    crop_size=None,
    output_size=None,
    norm=None,
    mask_path=None,
    limit=None,
    overwrite=False,
    log_every=10.0,
):
    """Screen every image in ``folder`` and return ``(responses, files, meta)``.

    ``responses`` is ``(n_images, n_neurons)`` in file order (not sorted);
    the neuron axis is the model's output index ``0..n_neurons-1``.

    Args:
        folder: Image directory.
        out_dir: Where to write the results (default ``results/<folder name>``).
        arch: :func:`load_model` architecture string; must match ``(area, backbone)``.
        area, backbone: Twin to take geometry/mask/norm from; the staged V4 twin
            (``"v4", "staged"``) is what ``load_model("v4")`` loads.
        ensemble: Average the twin's 5 members.
        centered: If True the readout is pinned to the image center (MEI
            protocol); False keeps the learned spatial readout.
        weights_dir: Trained ensemble directory; None = shipped staged weights.
        device: ``"cpu"`` or ``"cuda"``.
        batch_size, num_workers: DataLoader settings.
        pattern, exts: File discovery filters (see :func:`find_images`).
        crop_size, output_size, norm, mask_path: Overrides for the twin's defaults.
        limit: Only screen the first N files (quick test).
        overwrite: Recompute even if ``responses.npz`` already exists.
        log_every: Minimum seconds between progress-bar updates.
    """
    spec = registry.resolve(area, backbone)
    if spec.arch != arch:
        raise ValueError(
            f"architecture {arch!r} does not match twin ({area!r}, {backbone!r}) "
            f"whose arch is {spec.arch!r}; pass a matching --area/--backbone"
        )

    crop_size = int(crop_size or spec.crop_size)
    output_size = int(output_size or spec.input_size)
    mask_path = mask_path or registry.mask_path(area, backbone)
    if not mask_path or not os.path.exists(mask_path):
        raise FileNotFoundError(f"no RF mask for ({area}, {backbone}); expected at {mask_path}")
    mask = np.load(mask_path)
    norm = float(registry.resolve_screen_norm(area, backbone) if norm is None else norm)

    files = find_images(folder, pattern=pattern, exts=exts)
    if limit is not None:
        files = files[: int(limit)]
    if not files:
        raise FileNotFoundError(f"no images matched pattern {pattern!r} under {folder}")

    out_dir = Path(out_dir) if out_dir else _REPO_ROOT / "results" / Path(folder).resolve().name
    if responses_file(out_dir).exists() and not overwrite:
        print(f"cached    : {responses_file(out_dir)} (use --overwrite to recompute)")
        cached_resp, cached_paths, _, cached_meta = load_results(out_dir)
        return cached_resp, [Path(p) for p in cached_paths], cached_meta

    dset = MaskedFolderImages(
        files, spec, mask, norm, crop_size=crop_size, output_size=output_size
    )
    loader = DataLoader(
        dset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=(device != "cpu"),
    )

    print(f"twin      : {area}/{backbone} (arch={arch}, ensemble={ensemble}, centered={centered})")
    print(f"images    : {len(files)} from {folder}")
    print(f"geometry  : crop {crop_size} -> {output_size}px, {spec.channels}ch, "
          f"z-score {spec.img_mean}/{spec.img_std}, L2 norm {norm:g}")
    print(f"mask      : {mask_path} {mask.shape}")
    print(f"device    : {device}, batch {batch_size}")

    model = load_model(
        arch,
        ensemble=ensemble,
        centered=centered,
        weights_dir=weights_dir,
        device=device,
    )

    start = time.time()
    responses = _run_model(model, loader, device, f"screen {Path(folder).name}", log_every)
    elapsed = time.time() - start

    if responses.shape[1] != spec.n_neurons:
        print(f"warning: model returned {responses.shape[1]} units, "
              f"registry expects {spec.n_neurons}")
    print(f"done      : {responses.shape[0]} images x {responses.shape[1]} neurons "
          f"in {elapsed:.1f}s ({1000 * elapsed / responses.shape[0]:.1f} ms/image)")

    meta = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "folder": str(Path(folder).resolve()),
        "pattern": pattern,
        "n_images": len(files),
        "n_neurons": int(responses.shape[1]),
        "arch": arch,
        "area": area,
        "backbone": backbone,
        "ensemble": bool(ensemble),
        "centered": bool(centered),
        "weights_dir": weights_dir,
        "device": str(device),
        "batch_size": batch_size,
        "crop_size": crop_size,
        "output_size": output_size,
        "channels": spec.channels,
        "img_mean": spec.img_mean,
        "img_std": spec.img_std,
        "norm": norm,
        "mask_path": str(mask_path),
        "elapsed_sec": round(elapsed, 2),
        "torch": torch.__version__,
        "python": platform.python_version(),
    }

    save_results(out_dir, responses, files, meta)
    print(f"saved     : {out_dir}")
    return responses, files, meta


def responses_file(out_dir):
    return Path(out_dir) / "responses.npz"


def load_results(out_dir):
    """Load a saved screening result: ``(responses, paths, unit_ids, meta)``."""
    out_dir = Path(out_dir)
    z = np.load(responses_file(out_dir))
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    return z["responses"], z["paths"].astype(str), z["unit_ids"], meta


def save_results(out_dir, responses, files, meta):
    """Write ``responses.npz``, ``sorted.npz`` and ``meta.json`` under ``out_dir``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        responses_file(out_dir),
        responses=responses.astype(np.float32),
        files=np.array([Path(p).name for p in files]),
        paths=np.array([str(Path(p).resolve()) for p in files]),
        unit_ids=np.arange(responses.shape[1], dtype=np.int32),
    )

    order = np.argsort(responses, axis=0, kind="stable")
    np.savez_compressed(
        out_dir / "sorted.npz",
        responses_sorted=np.take_along_axis(responses, order, axis=0).astype(np.float32),
        image_indices=order.astype(np.int32),
    )

    (out_dir / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Masked screening of a local image folder with a dualneuron twin"
    )
    ap.add_argument("--folder", required=True, help="image directory")
    ap.add_argument("--out", default=None,
                    help="output directory (default: results/<folder name>)")
    ap.add_argument("--arch", default="v4",
                    choices=["v4", "v4_data_driven", "v4_dino", "v1", "v1_dino", "v4g"])
    ap.add_argument("--area", default="v4", choices=registry.AREAS)
    ap.add_argument("--backbone", default="staged", choices=registry.BACKBONES)
    ap.add_argument("--weights_dir", default=None, help="trained ensemble dir")
    ap.add_argument("--no-ensemble", dest="ensemble", action="store_false", help="single member")
    ap.add_argument("--centered", action="store_true",
                    help="pin the readout to the image center (default: learned readout)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--pattern", default=DEFAULT_PATTERN,
                    help="regex on the file stem (default: numeric names only; '' = all)")
    ap.add_argument("--crop_size", type=int, default=None)
    ap.add_argument("--output_size", type=int, default=None)
    ap.add_argument("--norm", type=float, default=None, help="L2 norm target")
    ap.add_argument("--mask", dest="mask_path", default=None, help="RF mask .npy")
    ap.add_argument("--limit", type=int, default=None, help="only the first N images")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--log_every", type=float, default=10.0)
    args = ap.parse_args(argv)

    registry.check_pair(args.area, args.backbone, ap)

    screen_folder(
        folder=args.folder,
        out_dir=args.out,
        arch=args.arch,
        area=args.area,
        backbone=args.backbone,
        ensemble=args.ensemble,
        centered=args.centered,
        weights_dir=args.weights_dir,
        device=args.device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pattern=args.pattern,
        crop_size=args.crop_size,
        output_size=args.output_size,
        norm=args.norm,
        mask_path=args.mask_path,
        limit=args.limit,
        overwrite=args.overwrite,
        log_every=args.log_every,
    )


if __name__ == "__main__":
    main()
