"""PyTorch access to Triple-N V4 image-response pairs."""

from operator import index as integer_index
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


DEFAULT_DATASET = Path(__file__).resolve().parent / "triple_n_v4" / "responses_single_units.pt"


class TripleNV4Dataset(Dataset):
    """Return one natural image and its V4 response vector by stimulus ID.

    The default data pack contains only single units (UnitType == 1).
    With no transform, image is a uint8 CHW tensor. An optional transform
    receives the full RGB PIL image. response_valid marks finite targets.
    Pass global image IDs (1-based) to reuse a split across all sessions.
    """

    def __init__(
        self, data_path=DEFAULT_DATASET, *, image_root=None, image_ids=None,
        response="response_basic", transform=None,
    ):
        if response not in {"response_basic", "response_best"}:
            raise ValueError(f"Unknown response field: {response}")
        data = torch.load(data_path, map_location="cpu", weights_only=True, mmap=True)
        self.image_root = Path(data["image_root"] if image_root is None else image_root)
        self.image_filenames = data["image_filenames"]
        self.unit_ids = data["unit_ids"]
        self.unit_metadata = data["unit_metadata"]
        self.responses = data[response]
        self.response_valid = data[f"{response}_valid"]
        self.transform = transform
        all_ids = data["image_ids"].tolist()
        row_for_id = {image_id: row for row, image_id in enumerate(all_ids)}
        ids = all_ids if image_ids is None else [integer_index(image_id) for image_id in image_ids]
        if len(ids) != len(set(ids)) or any(image_id not in row_for_id for image_id in ids):
            raise ValueError("image_ids must be unique Triple-N stimulus IDs")
        self.rows = [row_for_id[image_id] for image_id in ids]
        self.image_ids = ids

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.image_root / self.image_filenames[row]) as source:
            image = source.convert("RGB")
        if self.transform is None:
            image = torch.from_numpy(np.array(image)).permute(2, 0, 1).contiguous()
        else:
            image = self.transform(image)
        return {
            "image": image,
            "image_id": self.image_ids[index],
            "response": self.responses[row],
            "response_valid": self.response_valid[row],
        }
