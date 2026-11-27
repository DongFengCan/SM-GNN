from __future__ import print_function

import argparse
import contextlib
import csv
import hashlib
import json
import os
import shutil
import sys
import time
import types
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace


def configure_conda_dll_search_path():
    if os.name != "nt":
        return
    library_bin = Path(sys.prefix) / "Library" / "bin"
    if library_bin.is_dir():
        os.environ["PATH"] = str(library_bin) + os.pathsep + os.environ.get("PATH", "")


configure_conda_dll_search_path()

os.environ["PYTHONWARNINGS"] = "ignore::DeprecationWarning"
warnings.simplefilter("ignore", DeprecationWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

import numpy as np


BRepNet_ROOT = Path(__file__).resolve().parent
if str(BRepNet_ROOT) not in sys.path:
    sys.path.insert(0, str(BRepNet_ROOT))

# The STEP-only preprocessing path does not use BRepNet's optional mesh
# cross-checker, but that module imports igl at import time.
if "igl" not in sys.modules:
    sys.modules["igl"] = types.ModuleType("igl")
if "deprecate" not in sys.modules:
    deprecate_module = types.ModuleType("deprecate")

    def deprecated(*args, **kwargs):
        def decorator(func):
            return func

        if args and callable(args[0]) and len(args) == 1 and not kwargs:
            return args[0]
        return decorator

    deprecate_module.deprecated = deprecated
    sys.modules["deprecate"] = deprecate_module

from pipeline.extract_brepnet_data_from_step import BRepNetExtractor
from pipeline.entity_mapper import EntityMapper
import utils.data_utils as data_utils


def shape_hash_compatible(self, ent):
    if hasattr(ent, "HashCode"):
        return ent.HashCode(2147483647)
    return hash(ent)


EntityMapper.get_hash = shape_hash_compatible


SPLIT_TO_FOLDER = {
    "train": "train",
    "validate": "val",
    "val": "val",
    "test": "test",
}
EXPECTED_SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_manifest(manifest_path, max_per_split=0):
    manifest_path = Path(manifest_path)
    rows = []
    if manifest_path.suffix.lower() == ".json":
        with open(manifest_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        source_rows = data if isinstance(data, list) else data.get("samples", [])
    else:
        with open(manifest_path, "r", encoding="utf-8") as f:
            source_rows = list(csv.DictReader(f))

    counts = {"train": 0, "val": 0, "test": 0}
    for row in source_rows:
        split_name = SPLIT_TO_FOLDER.get(str(row["split"]).lower())
        if split_name is None:
            continue
        if max_per_split and counts[split_name] >= max_per_split:
            continue

        step_path = Path(row["step_path"])
        rows.append(
            {
                "sample_index": int(row.get("sample_index", len(rows))),
                "part_id": str(row.get("part_id", step_path.stem)),
                "split": split_name,
                "step_path": str(step_path),
                "stem": step_path.stem,
            }
        )
        counts[split_name] += 1
    return rows


def validate_manifest(rows, require_full_split=True):
    stems = [row["stem"] for row in rows]
    part_ids = [row["part_id"] for row in rows]
    step_paths = [str(Path(row["step_path"]).resolve()) for row in rows]
    mismatched_ids = [row for row in rows if row["part_id"] != row["stem"]]
    if mismatched_ids:
        raise RuntimeError(
            "Every manifest part_id must equal its STEP filename stem so all comparison "
            "preprocessors use the same model identifier."
        )
    if len(stems) != len(set(stems)) or len(part_ids) != len(set(part_ids)):
        raise RuntimeError("The split manifest contains duplicate parts; this would leak models across splits.")
    if len(step_paths) != len(set(step_paths)):
        raise RuntimeError("The split manifest contains duplicate STEP paths; this would leak models across splits.")
    counts = {split: sum(row["split"] == split for row in rows) for split in ("train", "val", "test")}
    if require_full_split:
        total = len(rows)
        expected = {"train": int(total * 0.70), "val": int(total * 0.15)}
        expected["test"] = total - expected["train"] - expected["val"]
        if counts != expected:
            raise RuntimeError(f"Manifest must use the exact 70%/15%/15% split: expected={expected}, actual={counts}.")
    return counts


def choose_worker_count(requested_workers):
    if requested_workers and requested_workers > 0:
        return int(requested_workers)
    cpu_count = os.cpu_count() or 1
    return max(1, min(16, cpu_count - 2))


def iter_chunks(items, chunk_size):
    chunk_size = max(1, int(chunk_size))
    for start in range(0, len(items), chunk_size):
        yield items[start : start + chunk_size]


def format_duration(seconds):
    seconds = max(0, int(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, seconds = divmod(rem, 60)
    if hours:
        return f"{hours:d}h {minutes:02d}m {seconds:02d}s"
    if minutes:
        return f"{minutes:d}m {seconds:02d}s"
    return f"{seconds:d}s"


def summarize_status_counts(rows):
    status_counts = {}
    for row in rows:
        status_counts[row["status"]] = status_counts.get(row["status"], 0) + 1
    return status_counts


def print_progress(prefix, done_count, total_count, start_time, status_counts, batch_index=None, batch_total=None):
    elapsed = time.time() - start_time
    rate = done_count / elapsed if elapsed > 0 else 0.0
    remaining = max(total_count - done_count, 0)
    eta = remaining / rate if rate > 0 else 0.0
    percent = (done_count / total_count * 100.0) if total_count else 100.0
    batch_text = ""
    if batch_index is not None and batch_total is not None:
        batch_text = f", batch {batch_index}/{batch_total}"
    print(
        f"{prefix}: {done_count}/{total_count} ({percent:.1f}%{batch_text}), "
        f"remaining={remaining}, rate={rate:.2f} samples/s, "
        f"elapsed={format_duration(elapsed)}, eta={format_duration(eta)}, "
        f"status={status_counts}",
        flush=True,
    )


def prune_unlisted_npz(dataset_dir, rows):
    allowed = {
        split: {row["stem"] for row in rows if row["split"] == split}
        for split in ("train", "val", "test")
    }
    removed = 0
    for split, stems in allowed.items():
        for path in (Path(dataset_dir) / split).glob("*.npz"):
            if path.stem not in stems:
                path.unlink()
                removed += 1
    return removed


def refuse_partial_run_in_populated_output(dataset_dir, max_per_split):
    if not max_per_split:
        return
    existing = any(
        any((Path(dataset_dir) / split).glob("*.npz"))
        for split in ("train", "val", "test")
    )
    if existing:
        raise RuntimeError("A partial --max_per_split run must use a separate output_root.")


def read_feature_schema(feature_list_path):
    with open(feature_list_path, "r", encoding="utf-8") as f:
        return json.load(f)


def npz_output_is_current(output_path, step_path, feature_schema):
    output_path = Path(output_path)
    step_path = Path(step_path)
    if not output_path.exists() or not step_path.exists():
        return False
    if output_path.stat().st_mtime_ns < step_path.stat().st_mtime_ns:
        return False
    try:
        data = data_utils.load_npz_data(output_path)
        required = {"face_features", "edge_features", "coedge_features", "labels"}
        return (
            required.issubset(data.keys())
            and len(data["labels"]) == len(data["face_features"])
            and int(data["face_features"].shape[1]) == len(feature_schema["face_features"])
            and int(data["edge_features"].shape[1]) == len(feature_schema["edge_features"])
            and int(data["coedge_features"].shape[1]) == len(feature_schema["coedge_features"])
        )
    except Exception:
        return False


def process_one_step(task):
    os.environ["PYTHONWARNINGS"] = "ignore::DeprecationWarning"
    warnings.simplefilter("ignore", DeprecationWarning)
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    row, dataset_dir, feature_schema, overwrite = task
    step_path = Path(row["step_path"])
    split_dir = Path(dataset_dir) / row["split"]
    split_dir.mkdir(parents=True, exist_ok=True)
    output_path = split_dir / f"{step_path.stem}.npz"

    if not overwrite and npz_output_is_current(output_path, step_path, feature_schema):
        return {**row, "status": "skipped_existing", "npz_path": str(output_path), "error": ""}

    try:
        with open(os.devnull, "w") as devnull:
            with contextlib.redirect_stderr(devnull):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", DeprecationWarning)
                    extractor = BRepNetExtractor(step_path, split_dir, feature_schema)
                    extractor.process()
        if output_path.exists():
            return {**row, "status": "ok", "npz_path": str(output_path), "error": ""}
        return {**row, "status": "failed_no_output", "npz_path": str(output_path), "error": "No npz was written."}
    except Exception as exc:
        if output_path.exists():
            try:
                output_path.unlink()
            except OSError:
                pass
        return {**row, "status": "failed_exception", "npz_path": str(output_path), "error": repr(exc)}


def write_csv(path, rows, fieldnames):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})


def stats_to_json(count, sums, sum_squares):
    means = sums / max(count, 1)
    variances = np.maximum(sum_squares / max(count, 1) - means * means, 0.0)
    stds = np.sqrt(variances)
    return [
        {
            "mean": float(mean),
            "standard_deviation": float(std),
        }
        for mean, std in zip(means, stds)
    ]


def update_stats(arr, stats):
    arr = np.asarray(arr, dtype=np.float64)
    if arr.size == 0:
        return stats
    if stats is None:
        stats = {
            "count": 0,
            "sums": np.zeros(arr.shape[1], dtype=np.float64),
            "sum_squares": np.zeros(arr.shape[1], dtype=np.float64),
        }
    stats["count"] += arr.shape[0]
    stats["sums"] += arr.sum(axis=0)
    stats["sum_squares"] += np.square(arr).sum(axis=0)
    return stats


def build_dataset_file(dataset_dir, dataset_file, processed_rows):
    dataset_dir = Path(dataset_dir)
    split_to_stems = {"train": [], "val": [], "test": []}
    for row in processed_rows:
        if row["status"] not in {"ok", "skipped_existing"}:
            continue
        if Path(row["npz_path"]).exists():
            split_to_stems[row["split"]].append(row["stem"])

    face_stats = None
    edge_stats = None
    coedge_stats = None
    for stem in split_to_stems["train"]:
        npz_path = dataset_dir / "train" / f"{stem}.npz"
        data = data_utils.load_npz_data(npz_path)
        face_stats = update_stats(data["face_features"], face_stats)
        edge_stats = update_stats(data["edge_features"], edge_stats)
        coedge_stats = update_stats(data["coedge_features"], coedge_stats)

    if face_stats is None or edge_stats is None or coedge_stats is None:
        raise RuntimeError("No training NPZ files were available for dataset standardization.")

    dataset_data = {
        "training_set": split_to_stems["train"],
        "validation_set": split_to_stems["val"],
        "test_set": split_to_stems["test"],
        "feature_standardization": {
            "face_features": stats_to_json(face_stats["count"], face_stats["sums"], face_stats["sum_squares"]),
            "edge_features": stats_to_json(edge_stats["count"], edge_stats["sums"], edge_stats["sum_squares"]),
            "coedge_features": stats_to_json(
                coedge_stats["count"],
                coedge_stats["sums"],
                coedge_stats["sum_squares"],
            ),
        },
    }
    data_utils.save_json_data(dataset_file, dataset_data)
    return dataset_data


def compute_dataset_signature(dataset_dir, dataset_file, dataset_data, feature_list_path, kernel_path):
    dataset_dir = Path(dataset_dir)
    dataset_file = Path(dataset_file)
    records = []
    for split, key in (("train", "training_set"), ("val", "validation_set"), ("test", "test_set")):
        for stem in sorted(dataset_data[key]):
            path = dataset_dir / split / f"{stem}.npz"
            stat = path.stat()
            records.append((split, path.name, stat.st_size, stat.st_mtime_ns))
    records.append(("dataset_file", dataset_file.read_text(encoding="utf-8")))
    records.append(("feature_list", Path(feature_list_path).read_text(encoding="utf-8")))
    records.append(("kernel", Path(kernel_path).read_text(encoding="utf-8")))
    payload = json.dumps(records, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def warm_brepnet_cache(dataset_dir, dataset_file, kernel_path, feature_list_path):
    from dataloaders.brepnet_dataset_mine import BRepNetDataset

    opts = SimpleNamespace(
        dataset_file=str(dataset_file),
        dataset_dir=str(dataset_dir),
        kernel=str(kernel_path),
        input_features=str(feature_list_path),
    )
    for split_key in ["training_set", "validation_set", "test_set"]:
        dataset = BRepNetDataset(opts, split_key)
        start = time.time()
        for index in range(len(dataset)):
            _ = dataset[index]
            if (index + 1) % 100 == 0 or index + 1 == len(dataset):
                elapsed = time.time() - start
                rate = (index + 1) / elapsed if elapsed > 0 else 0.0
                print(f"Cache {split_key}: {index + 1}/{len(dataset)} ({rate:.2f} samples/s)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        default=str(Path(__file__).resolve().parents[2] / 'data' / 'split_records' / 'split_manifest.csv'),
    )
    parser.add_argument(
        "--output_root",
        default=str(Path(__file__).resolve().parents[2] / 'data' / 'brepnet_step_native'),
    )
    parser.add_argument(
        "--feature_list",
        default=str(BRepNet_ROOT / "feature_lists" / "all.json"),
    )
    parser.add_argument(
        "--kernel",
        default=str(BRepNet_ROOT / "kernels" / "winged_edge.json"),
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="STEP preprocessing worker processes. 0 means auto, capped at 16.",
    )
    parser.add_argument(
        "--task_batch_size",
        type=int,
        default=200,
        help="Submit this many STEP files per worker pool batch to keep process memory bounded.",
    )
    parser.add_argument(
        "--progress_interval_sec",
        type=float,
        default=10.0,
        help="Print preprocessing progress at least this often while worker results are arriving.",
    )
    parser.add_argument("--max_per_split", type=int, default=0)
    parser.add_argument(
        "--overwrite_npz",
        action="store_true",
        default=False,
        help="Regenerate all NPZ files listed by the current manifest.",
    )
    parser.add_argument(
        "--keep_existing_npz",
        action="store_false",
        dest="overwrite_npz",
        help="Reuse valid existing NPZ files instead of regenerating them.",
    )
    parser.add_argument(
        "--build_cache",
        action="store_true",
        default=False,
        help="Build BRepNet tensor cache after NPZ preprocessing. Disabled by default to save disk space.",
    )
    parser.add_argument(
        "--keep_tensor_cache",
        action="store_true",
        default=False,
        help="Keep an existing datasets/cache directory. Default removes it to avoid filling the disk.",
    )
    parser.add_argument("--no_build_cache", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    output_root = Path(args.output_root)
    dataset_dir = output_root / "datasets"
    logs_dir = output_root / "preprocess_logs"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    for folder in ["train", "val", "test"]:
        (dataset_dir / folder).mkdir(parents=True, exist_ok=True)

    feature_schema = read_feature_schema(args.feature_list)
    rows = load_manifest(args.manifest, max_per_split=args.max_per_split)
    validate_manifest(rows, require_full_split=not args.max_per_split)
    refuse_partial_run_in_populated_output(dataset_dir, args.max_per_split)
    removed = prune_unlisted_npz(dataset_dir, rows) if not args.max_per_split else 0
    if removed:
        print(f"Removed {removed} stale BRepNet NPZ files not listed in the current manifest.")
    tasks = [(row, str(dataset_dir), feature_schema, args.overwrite_npz) for row in rows]
    worker_count = choose_worker_count(args.num_workers)

    print(f"Loaded {len(rows)} STEP records from {args.manifest}")
    print(f"NPZ output directory: {dataset_dir}")
    print(f"Workers: {worker_count}")
    print(f"Task batch size: {args.task_batch_size}")
    print(f"Reuse existing NPZ: {not args.overwrite_npz}")
    print(f"Build tensor cache: {args.build_cache}")

    processed_rows = []
    start = time.time()
    done_count = 0
    total_count = len(tasks)
    batch_total = (total_count + max(1, args.task_batch_size) - 1) // max(1, args.task_batch_size)
    last_progress_time = start
    if worker_count > 1:
        for batch_index, batch in enumerate(iter_chunks(tasks, args.task_batch_size), start=1):
            with ProcessPoolExecutor(max_workers=worker_count) as executor:
                futures = [executor.submit(process_one_step, task) for task in batch]
                for future in as_completed(futures):
                    result = future.result()
                    processed_rows.append(result)
                    done_count += 1
                    now = time.time()
                    if (
                        done_count == total_count
                        or now - last_progress_time >= args.progress_interval_sec
                        or done_count % 100 == 0
                    ):
                        print_progress(
                            "STEP preprocessing",
                            done_count,
                            total_count,
                            start,
                            summarize_status_counts(processed_rows),
                            batch_index=batch_index,
                            batch_total=batch_total,
                        )
                        last_progress_time = now
            print_progress(
                "STEP preprocessing batch complete",
                done_count,
                total_count,
                start,
                summarize_status_counts(processed_rows),
                batch_index=batch_index,
                batch_total=batch_total,
            )
    else:
        for task in tasks:
            result = process_one_step(task)
            processed_rows.append(result)
            done_count += 1
            now = time.time()
            if (
                done_count == total_count
                or now - last_progress_time >= args.progress_interval_sec
                or done_count % 20 == 0
            ):
                print_progress(
                    "STEP preprocessing",
                    done_count,
                    total_count,
                    start,
                    summarize_status_counts(processed_rows),
                )
                last_progress_time = now

    failures = [row for row in processed_rows if row["status"] not in {"ok", "skipped_existing"}]
    status_counts = summarize_status_counts(processed_rows)

    processed_rows.sort(key=lambda item: item["sample_index"])
    write_csv(
        logs_dir / "preprocess_records.csv",
        processed_rows,
        ["sample_index", "part_id", "split", "stem", "step_path", "npz_path", "status", "error"],
    )
    write_csv(
        logs_dir / "preprocess_failures.csv",
        failures,
        ["sample_index", "part_id", "split", "stem", "step_path", "npz_path", "status", "error"],
    )

    actual_split_counts = {
        split: sum(
            1
            for row in processed_rows
            if row["split"] == split
            and row["status"] in {"ok", "skipped_existing"}
            and Path(row["npz_path"]).exists()
        )
        for split in ("train", "val", "test")
    }
    expected_split_counts = {
        split: sum(1 for row in rows if row["split"] == split)
        for split in ("train", "val", "test")
    }
    if failures or actual_split_counts != expected_split_counts:
        save_json(
            logs_dir / "preprocess_status.json",
            {
                "manifest": str(args.manifest),
                "status_counts": status_counts,
                "expected_split_counts": expected_split_counts,
                "actual_split_counts": actual_split_counts,
                "complete": False,
            },
        )
        raise RuntimeError(
            f"BRepNet preprocessing is incomplete: failures={len(failures)}, "
            f"expected={expected_split_counts}, actual={actual_split_counts}. See {logs_dir}."
        )

    dataset_file = dataset_dir / "step_dataset.json"
    dataset_data = build_dataset_file(dataset_dir, dataset_file, processed_rows)
    cache_dir = dataset_dir / "cache"
    if cache_dir.exists() and not args.keep_tensor_cache:
        shutil.rmtree(cache_dir)
        print(f"Removed stale BRepNet tensor cache: {cache_dir}")

    status = {
        "manifest": str(args.manifest),
        "output_root": str(output_root),
        "dataset_dir": str(dataset_dir),
        "dataset_file": str(dataset_file),
        "feature_list": str(args.feature_list),
        "kernel": str(args.kernel),
        "num_workers": worker_count,
        "task_batch_size": args.task_batch_size,
        "max_per_split": args.max_per_split,
        "overwrite_npz": args.overwrite_npz,
        "build_cache": args.build_cache,
        "keep_tensor_cache": args.keep_tensor_cache,
        "status_counts": status_counts,
        "split_counts": {
            "train": len(dataset_data["training_set"]),
            "val": len(dataset_data["validation_set"]),
            "test": len(dataset_data["test_set"]),
        },
        "elapsed_sec": time.time() - start,
    }
    save_json(logs_dir / "preprocess_status.json", status)

    print(f"Dataset file written to {dataset_file}")
    print(f"Processed split counts: {status['split_counts']}")
    print(f"Status counts: {status_counts}")

    if args.build_cache:
        print("Building BRepNet tensor cache now, so training does not spend the first epoch doing it.")
        warm_brepnet_cache(dataset_dir, dataset_file, args.kernel, args.feature_list)
        cache_dir = dataset_dir / "cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        (cache_dir / "dataset_signature.txt").write_text(
            compute_dataset_signature(dataset_dir, dataset_file, dataset_data, args.feature_list, args.kernel),
            encoding="utf-8",
        )
    else:
        print("Skipped BRepNet tensor cache build to save disk space.")

    print(f"Preprocessing completed. Logs written to {logs_dir}")


if __name__ == "__main__":
    main()


