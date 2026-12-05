"""Export the local Triple-N Processed release as image-aligned V4 tensors."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy.io import loadmat
import torch


IMAGE_COUNT = 1000
STIMULUS_COUNT = 1072
DEFAULT_ROOT = Path("D:/本科四年/Triple-N/data")
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "triple_n_v4"
SESSION_PATTERN = re.compile(r"Processed_ses(\d+)_(\d{6})_(M\d+)_(\d+)\.mat")
UNIT_FIELDS = (
    "pos", "UnitType", "reliability_basic", "reliability_best",
    "reliability_find_testset", "best_r_time1", "best_r_time2", "snr", "snrmax",
)
RESPONSE_FIELDS = ("response_basic", "response_best")


def verify_images(image_dir, pool_path):
    pool = loadmat(pool_path, variable_names=["img_pool"])["img_pool"].ravel()
    if len(pool) != STIMULUS_COUNT:
        raise ValueError(f"Unexpected img_pool length: {len(pool)}")

    names = []
    by_hash = defaultdict(list)
    for image_id in range(1, IMAGE_COUNT + 1):
        name = f"{image_id:04d}.bmp"
        with Image.open(image_dir / name) as image:
            rgb = np.asarray(image.convert("RGB"))
        if rgb.shape != (227, 227, 3) or not np.array_equal(rgb, pool[image_id - 1]):
            raise ValueError(f"{name} does not match the corresponding RGB image in img_pool.mat")
        names.append(name)
        by_hash[hashlib.sha256(rgb.tobytes()).hexdigest()].append(image_id)
    duplicates = [ids for ids in by_hash.values() if len(ids) > 1]
    excluded_bmps = len(set(p.name for p in image_dir.glob("*.bmp")) - set(names))
    return names, duplicates, excluded_bmps


def read_v4_intervals(path):
    import xlrd

    workbook = xlrd.open_workbook(path)
    sheet = workbook.sheet_by_index(0)
    header = sheet.row_values(0)
    by_session = defaultdict(list)
    for row_number in range(1, sheet.nrows):
        row = dict(zip(header, sheet.row_values(row_number)))
        if row["AREALABEL"].strip().upper() != "V4":
            continue
        lower, upper = float(row["y1"]), float(row["y2"])
        if not np.isfinite([lower, upper]).all() or not lower < upper:
            raise ValueError(f"Invalid V4 position interval at Excel row {row_number + 1}")
        by_session[int(row["SesIdx"])].append({
            "xls_row_1based": row_number + 1,
            "pos_lower": lower,
            "pos_upper": upper,
            "roi_index": int(row["RoiIndex"]),
        })
    if not by_session:
        raise ValueError("No exact V4 labels in the area table")
    return by_session


def read_responses(processed_dir, intervals):
    all_sessions = []
    unit_rows = []
    responses = {field: [] for field in RESPONSE_FIELDS}
    seen_sessions = set()
    for path in sorted(processed_dir.glob("Processed_*.mat")):
        match = SESSION_PATTERN.fullmatch(path.name)
        if not match:
            raise ValueError(f"Unexpected session file name: {path.name}")
        session_text, date, monkey, recording_group = match.groups()
        session_id = int(session_text)
        if session_id in seen_sessions:
            raise ValueError(f"Duplicate session: {session_id}")
        seen_sessions.add(session_id)

        mat = loadmat(path, variable_names=("UnitNum", *UNIT_FIELDS, *RESPONSE_FIELDS))
        n_units = int(mat["UnitNum"].item())
        values = {field: mat[field].ravel() for field in UNIT_FIELDS}
        if any(len(vector) != n_units for vector in values.values()):
            raise ValueError(f"Unexpected per-unit field length in {path.name}")
        for field in RESPONSE_FIELDS:
            if mat[field].shape != (n_units, STIMULUS_COUNT):
                raise ValueError(f"Unexpected {field} shape in {path.name}: {mat[field].shape}")

        session = {
            "session_id": session_id,
            "monkey": monkey,
            "date_yymmdd": date,
            "recording_group": int(recording_group),
            "source_mat": path.name,
            "processed_units": n_units,
            "v4_units": 0,
            "v4_single_units": 0,
            "v4_mua": 0,
            "v4_non_somatic": 0,
            "v4_missing_basic": 0,
            "v4_missing_best": 0,
            "v4_pos_intervals": json.dumps(intervals.get(session_id, [])),
        }
        all_sessions.append(session)
        positions = values["pos"]
        selected = {}
        for region in intervals.get(session_id, []):
            for row in np.flatnonzero((positions > region["pos_lower"]) & (positions < region["pos_upper"])):
                if row in selected:
                    raise ValueError(f"Overlapping V4 intervals for {path.name} MAT row {row + 1}")
                selected[row] = region

        if not selected:
            continue
        rows = np.array(sorted(selected))
        types = values["UnitType"][rows]
        if not np.isin(types, [1, 2, 3]).all():
            raise ValueError(f"Unknown UnitType in {path.name}")
        session["v4_units"] = len(rows)
        session["v4_single_units"] = int(np.count_nonzero(types == 1))
        session["v4_mua"] = int(np.count_nonzero(types == 2))
        session["v4_non_somatic"] = int(np.count_nonzero(types == 3))
        for field in RESPONSE_FIELDS:
            matrix = mat[field][rows, :IMAGE_COUNT].T.astype(np.float32, order="C")
            valid = np.isfinite(matrix)
            matrix[~valid] = np.nan
            responses[field].append(matrix)
            session[f"v4_missing_{field.removeprefix('response_')}"] = int((~valid).sum())

        for row in rows:
            mat_row = int(row) + 1
            unit_rows.append({
                "column_index_0based": len(unit_rows),
                "unit_id": f"{monkey}_ses{session_id:02d}_row{mat_row:04d}",
                "session_id": session_id,
                "monkey": monkey,
                "source_mat": path.name,
                "mat_row_1based": mat_row,
                **selected[row],
                **{field: values[field][row].item() for field in UNIT_FIELDS},
            })

    if missing := intervals.keys() - seen_sessions:
        raise ValueError(f"No matching Processed MAT for V4 sessions {sorted(missing)}")
    if not unit_rows:
        raise ValueError("No units matched the V4 position intervals")
    return all_sessions, unit_rows, {key: np.concatenate(parts, axis=1) for key, parts in responses.items()}


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def select_single_units(pack):
    """Subset the response columns and their metadata in the same order."""
    metadata = pack["unit_metadata"]
    columns = torch.where(metadata["UnitType"] == 1)[0]
    if columns.numel() == 0:
        raise ValueError("No single units in the V4 response pack")
    column_list = columns.tolist()
    selected = {
        **pack,
        "unit_ids": [pack["unit_ids"][column] for column in column_list],
        "unit_metadata": {
            **{field: values[columns] if torch.is_tensor(values)
               else [values[column] for column in column_list]
               for field, values in metadata.items()},
            "all_units_column_index_0based": columns,
        },
    }
    for field in RESPONSE_FIELDS:
        selected[field] = pack[field].index_select(1, columns)
        mask_field = f"{field}_valid"
        selected[mask_field] = pack[mask_field].index_select(1, columns)
    return selected


def export(data_root, output_dir):
    others = data_root / "others"
    image_dir = (others / "StimuliNNN").resolve()
    names, duplicates, excluded_bmps = verify_images(image_dir, others / "img_pool.mat")
    intervals = read_v4_intervals(others / "exclude_area.xls")
    sessions, units, responses = read_responses(data_root / "Processed", intervals)
    pack = {
        "image_ids": torch.arange(1, IMAGE_COUNT + 1),
        "image_root": str(image_dir),
        "image_filenames": names,
        "unit_ids": [unit["unit_id"] for unit in units],
        "unit_metadata": {
            "monkey": [unit["monkey"] for unit in units],
            **{
                field: torch.tensor([unit[field] for unit in units], dtype=torch.int64)
                for field in ("session_id", "mat_row_1based", "roi_index", "UnitType")
            },
            **{
                field: torch.tensor([unit[field] for unit in units], dtype=torch.float32)
                for field in UNIT_FIELDS if field != "UnitType"
            },
        },
    }
    summary = {
        "image_count": len(names),
        "excluded_bmps": excluded_bmps,
        "pixel_identical_image_ids": duplicates,
        "processed_sessions": len(sessions),
        "processed_units": sum(session["processed_units"] for session in sessions),
        "processed_sessions_by_monkey": dict(Counter(session["monkey"] for session in sessions)),
        "processed_units_by_monkey": {
            monkey: sum(session["processed_units"] for session in sessions if session["monkey"] == monkey)
            for monkey in sorted({session["monkey"] for session in sessions})
        },
        "v4_sessions": [session["session_id"] for session in sessions if session["v4_units"]],
        "v4_units_by_monkey": dict(Counter(unit["monkey"] for unit in units)),
        "v4_units_by_type": dict(Counter(int(unit["UnitType"]) for unit in units)),
        "v4_units_reliability_basic_gt_0_4": sum(unit["reliability_basic"] > 0.4 for unit in units),
        "v4_units_reliability_best_gt_0_4": sum(unit["reliability_best"] > 0.4 for unit in units),
        "response_shape": [len(names), len(units)],
        "trial_level_available": False,
        "responses": {},
    }
    for field, matrix in responses.items():
        valid = np.isfinite(matrix)
        pack[field] = torch.from_numpy(matrix)
        pack[f"{field}_valid"] = torch.from_numpy(valid)
        observed = matrix[valid]
        summary["responses"][field] = {
            "missing_entries": int((~valid).sum()),
            "units_with_missing_images": int((~valid).any(axis=0).sum()),
            "zero_entries": int(np.count_nonzero(matrix == 0)),
            "min_hz": float(observed.min()) if observed.size else None,
            "max_hz": float(observed.max()) if observed.size else None,
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as temporary_dir:
        staging = Path(temporary_dir)
        torch.save(pack, staging / "responses.pt")
        torch.save(select_single_units(pack), staging / "responses_single_units.pt")
        write_csv(staging / "images.csv", [
            {"row_index_0based": row, "image_id": row + 1, "file_name": name}
            for row, name in enumerate(names)
        ])
        write_csv(staging / "units.csv", units)
        write_csv(staging / "sessions.csv", sessions)
        (staging / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        for file in staging.iterdir():
            file.replace(output_dir / file.name)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    export(args.data_root, args.output_dir)
