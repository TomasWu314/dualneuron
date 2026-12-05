"""Cache frozen robust ResNet-50 layer3[0] feature maps on CPU."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from types import ModuleType

import numpy as np
from PIL import Image
import torch


PROJECT = Path(__file__).resolve().parent
FEATURE_FILE = "resnet50_layer3_0.npy"
IMAGE_IDS = range(1, 1001)
INPUT_SIZE = (227, 227)


def load_model(checkpoint_path, image_dir):
    # robustness 1.2 imports a torchvision module removed in newer releases.
    try:
        import torchvision.models.utils
    except ModuleNotFoundError as error:
        if error.name != "torchvision.models.utils":
            raise
        compatibility = ModuleType(error.name)
        compatibility.load_state_dict_from_url = torch.hub.load_state_dict_from_url
        sys.modules[error.name] = compatibility

    from robustness.attacker import AttackerModel
    from robustness.datasets import ImageNet

    dataset = ImageNet(str(image_dir))
    classifier = dataset.get_model("resnet50", pretrained=False)
    model = AttackerModel(classifier, dataset)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = {name.removeprefix("module."): value for name, value in checkpoint["model"].items()}
    model.load_state_dict(state, strict=True)
    torch.testing.assert_close(model.normalizer.new_mean.flatten(), dataset.mean)
    torch.testing.assert_close(model.normalizer.new_std.flatten(), dataset.std)
    return model.eval().requires_grad_(False)


class FeatureLayerReached(Exception):
    """Return the feature map immediately, before the next block runs."""


def stop_at_feature_layer(module, inputs, output):
    raise FeatureLayerReached(output)


def forward_features(model, images):
    try:
        model(images, make_adv=False, with_image=False)
    except FeatureLayerReached as result:
        return result.args[0]
    raise RuntimeError("Forward pass did not reach ResNet layer3[0]")


def read_images(paths):
    batch = np.empty((len(paths), 3, *INPUT_SIZE), dtype=np.uint8)
    for index, path in enumerate(paths):
        with Image.open(path) as image:
            if image.size != INPUT_SIZE:
                raise ValueError(f"{path.name}: expected {INPUT_SIZE}, got {image.size}")
            batch[index] = np.asarray(image.convert("RGB")).transpose(2, 0, 1)
    return torch.from_numpy(batch).to(torch.float32).div_(255)


@torch.inference_mode()
def extract(image_dir, checkpoint_path, output_dir, batch_size):
    image_paths = [image_dir / f"{image_id:04d}.bmp" for image_id in IMAGE_IDS]
    missing = [path.name for path in image_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing natural images: {', '.join(missing)}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    feature_path = output_dir / FEATURE_FILE
    manifest_path = output_dir / "manifest.json"
    if feature_path.exists() or manifest_path.exists():
        raise FileExistsError(f"A feature cache already exists in {output_dir}")

    with checkpoint_path.open("rb") as checkpoint:
        checkpoint_hash = hashlib.file_digest(checkpoint, "sha256").hexdigest()
    model = load_model(checkpoint_path, image_dir)
    print(f"Loaded {checkpoint_path.name}, frozen on CPU", flush=True)

    with TemporaryDirectory(dir=output_dir.parent) as staging_name:
        staging = Path(staging_name)
        with model.model.layer3[0].register_forward_hook(stop_at_feature_layer):
            first_batch = forward_features(model, read_images(image_paths[:batch_size]))
            if first_batch.shape[1:] != (1024, 15, 15) or first_batch.dtype != torch.float32:
                raise ValueError(f"Unexpected layer3[0] output: {first_batch.shape}, {first_batch.dtype}")
            shape = (len(image_paths), *first_batch.shape[1:])
            print(f"layer3[0] cache shape: {shape}", flush=True)
            features = np.lib.format.open_memmap(
                staging / FEATURE_FILE, mode="w+", dtype=np.float32, shape=shape
            )
            try:
                for start in range(0, len(image_paths), batch_size):
                    stop = min(start + batch_size, len(image_paths))
                    maps = first_batch if start == 0 else forward_features(
                        model, read_images(image_paths[start:stop])
                    )
                    if not torch.isfinite(maps).all():
                        raise ValueError(f"Non-finite features in images {start + 1} to {stop}")
                    features[start:stop] = maps.numpy()
                    if stop // 100 > start // 100 or stop == len(image_paths):
                        features.flush()
                        print(f"Cached {stop}/{len(image_paths)} images", flush=True)
            finally:
                del features

        manifest = {
            "feature_file": FEATURE_FILE,
            "feature_layer": "model.layer3[0]",
            "shape": list(shape),
            "dtype": "float32",
            "axes": ["image", "channel", "y", "x"],
            "image_ids": list(IMAGE_IDS),
            "image_filenames": [path.name for path in image_paths],
            "input_size_hw": list(INPUT_SIZE),
            "normalization": "ImageNet mean/std via robustness.AttackerModel",
            "checkpoint": checkpoint_path.name,
            "checkpoint_sha256": checkpoint_hash,
            "device": "cpu",
            "frozen": True,
            "postprocessing": None,
        }
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        output_dir.mkdir(exist_ok=True)
        (staging / FEATURE_FILE).rename(feature_path)
        (staging / "manifest.json").rename(manifest_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", type=Path, default=PROJECT / "StimuliNNN")
    parser.add_argument("--checkpoint", type=Path, default=PROJECT / "weight/resnet50_l2_eps0.1.ckpt")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "feature_map")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1:
        parser.error("--batch-size and --threads must be positive")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    extract(args.image_dir, args.checkpoint, args.output_dir, args.batch_size)
