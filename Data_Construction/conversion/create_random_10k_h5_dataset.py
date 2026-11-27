import json
import random
from pathlib import Path

import h5py

from Convert_Brep_to_h5 import Read_Step_Model


DEFAULT_TRAIN_RATIO = 0.70
DEFAULT_VAL_RATIO = 0.15
def build_split(parts, sample_size, train_ratio, val_ratio, seed):
    if len(parts) < sample_size:
        raise ValueError(f"Only found {len(parts)} unique STEP files, but sample_size={sample_size}.")

    rng = random.Random(seed)
    part_ids = sorted(parts.keys(), key=lambda item: int(item) if item.isdigit() else item)
    sampled_ids = rng.sample(part_ids, sample_size)

    train_count = int(sample_size * train_ratio)
    val_count = int(sample_size * val_ratio)
    test_count = sample_size - train_count - val_count

    split_items = []
    boundaries = {
        "train": train_count,
        "validate": train_count + val_count,
        "test": train_count + val_count + test_count,
    }

    for index, part_id in enumerate(sampled_ids):
        if index < boundaries["train"]:
            split = "train"
        elif index < boundaries["validate"]:
            split = "validate"
        else:
            split = "test"

        split_items.append(
            {
                "sample_index": index,
                "part_id": part_id,
                "split": split,
                "step_path": str(parts[part_id]),
            }
        )

    return split_items


def remove_existing_h5(output_dir):
    for file_name in ["train.h5", "validate.h5", "test.h5"]:
        h5_path = Path(output_dir) / file_name
        if h5_path.exists():
            h5_path.unlink()


def group_exists(h5_path, group_name):
    h5_path = Path(h5_path)
    if not h5_path.exists():
        return False
    with h5py.File(h5_path, "r") as hf:
        return str(group_name) in hf


def count_h5_groups(h5_path):
    h5_path = Path(h5_path)
    if not h5_path.exists():
        return 0
    with h5py.File(h5_path, "r") as hf:
        return len(hf.keys())


def write_progress_status(output_dir, mode_name, current_index, total_count, split_to_file, failures):
    split_counts = {
        split: count_h5_groups(h5_path)
        for split, h5_path in split_to_file.items()
    }
    status = {
        "mode": mode_name,
        "current_index": current_index,
        "total_count": total_count,
        "completed_groups": split_counts,
        "completed_total": sum(split_counts.values()),
        "failure_count": len(failures),
    }
    status_path = Path(output_dir) / "progress_status.json"
    with open(status_path, "w", encoding="utf-8") as f:
        json.dump(status, f, indent=2, ensure_ascii=False)


def convert_split(split_items, output_dir, include_symmetry, overwrite=False):
    output_dir = Path(output_dir)
    if overwrite:
        remove_existing_h5(output_dir)

    split_to_file = {
        "train": output_dir / "train.h5",
        "validate": output_dir / "validate.h5",
        "test": output_dir / "test.h5",
    }

    reader = Read_Step_Model()
    failures = []
    mode_name = "with_symmetry_prior" if include_symmetry else "without_symmetry_prior"

    for index, item in enumerate(split_items, start=1):
        h5_path = split_to_file[item["split"]]
        part_id = item["part_id"]
        step_path = item["step_path"]

        if group_exists(h5_path, part_id):
            write_progress_status(output_dir, mode_name, index, len(split_items), split_to_file, failures)
            print(f"[{mode_name}] skip existing {index}/{len(split_items)}: {part_id}", flush=True)
            continue

        print(f"[{mode_name}] converting {index}/{len(split_items)}: {part_id} -> {item['split']}", flush=True)
        try:
            if include_symmetry:
                reader.create_graphs(str(h5_path), step_path, part_id)
            else:
                reader.create_graphs_no_pair(str(h5_path), step_path, part_id)
        except Exception as error:
            failed_item = dict(item)
            failed_item["error"] = f"{type(error).__name__}: {error}"
            failures.append(failed_item)
            print(f"[{mode_name}] failed: {part_id}: {error}", flush=True)
            write_progress_status(output_dir, mode_name, index, len(split_items), split_to_file, failures)
            continue

        if not group_exists(h5_path, part_id):
            failed_item = dict(item)
            failed_item["error"] = "conversion_returned_without_creating_h5_group"
            failures.append(failed_item)
            print(f"[{mode_name}] failed: {part_id}", flush=True)

        write_progress_status(output_dir, mode_name, index, len(split_items), split_to_file, failures)

    failure_path = output_dir / "conversion_failures.json"
    with open(failure_path, "w", encoding="utf-8") as f:
        json.dump(failures, f, indent=2, ensure_ascii=False)

    if failures:
        print(f"[{mode_name}] finished with {len(failures)} failures. See {failure_path}", flush=True)
        raise RuntimeError(
            f"{mode_name} conversion completed with {len(failures)} failed models. "
            f"See {failure_path}"
        )
    else:
        print(f"[{mode_name}] finished without failures.", flush=True)




