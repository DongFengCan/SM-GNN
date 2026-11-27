from __future__ import annotations

import argparse
import contextlib
import csv
import json
import os
import shutil
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np

os.environ["PYTHONWARNINGS"] = "ignore::DeprecationWarning"
warnings.simplefilter("ignore", DeprecationWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*BRep_Tool_Surface.*", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*breptools_UVBounds.*", category=DeprecationWarning)


DEFAULT_DATASET_ROOT = Path(
    r"data"
)
DEFAULT_MODEL_ROOT = Path(str(Path(__file__).resolve().parents[2] / 'data' / 'SM_CAD_Model'))
DEFAULT_STEP_MANIFEST = DEFAULT_MODEL_ROOT / "split_records" / "split_manifest.csv"
BASE_FACE_VECTOR_DIM = 10
EDGE_COUNT_FEATURE_NAMES = (
    "num_convex_edges",
    "num_concave_edges",
    "num_smooth_edges",
)
UPGRADED_FACE_VECTOR_DIM = BASE_FACE_VECTOR_DIM + len(EDGE_COUNT_FEATURE_NAMES)
SPLIT_FILENAMES = {
    "train": "train.h5",
    "validate": "validate.h5",
    "val": "validate.h5",
    "test": "test.h5",
}
MODE_NAMES = {
    "with": "with_symmetry_prior",
    "without": "without_symmetry_prior",
}
SPLIT_ALIASES = {"train": "train", "validate": "validate", "val": "validate", "test": "test"}


def edge_signature_for_count(edge_vector: np.ndarray) -> tuple:
    edge = np.asarray(edge_vector, dtype=np.float64)
    core = tuple(np.round(edge[:4], 6).tolist())
    wire_pair = tuple(sorted(np.round(edge[4:6], 6).tolist()))
    return core + wire_pair


def compute_face_edge_count_features(
    edge_index: np.ndarray,
    edges_vector: np.ndarray,
    num_faces: int,
) -> np.ndarray:
    counts = np.zeros((num_faces, len(EDGE_COUNT_FEATURE_NAMES)), dtype=np.float32)
    edge_index = np.asarray(edge_index)
    edges_vector = np.asarray(edges_vector)
    if edge_index.size == 0 or edges_vector.size == 0:
        return counts

    pairs = edge_index.T if edge_index.ndim == 2 and edge_index.shape[0] == 2 else edge_index
    if pairs.ndim != 2 or pairs.shape[1] < 2:
        raise ValueError(f"Unexpected edge_index shape: {edge_index.shape}")

    seen_edges = set()
    for edge_pos, (src, dst) in enumerate(pairs[:, :2].astype(np.int64)):
        if edge_pos >= edges_vector.shape[0]:
            break
        edge_vector = edges_vector[edge_pos]
        if edge_vector.shape[0] == 0 or int(round(float(edge_vector[-1]))) == -1:
            continue
        if src < 0 or dst < 0 or src >= num_faces or dst >= num_faces:
            continue

        edge_key = (min(int(src), int(dst)), max(int(src), int(dst)), edge_signature_for_count(edge_vector))
        if edge_key in seen_edges:
            continue
        seen_edges.add(edge_key)

        convexity = int(round(float(edge_vector[0])))
        if convexity not in (1, 2, 3):
            continue
        counts[int(src), convexity - 1] += 1.0
        counts[int(dst), convexity - 1] += 1.0
    return counts


def upgrade_faces_vector(faces_vector: np.ndarray, edge_index: np.ndarray, edges_vector: np.ndarray) -> np.ndarray:
    faces_vector = np.asarray(faces_vector, dtype=np.float32)
    if faces_vector.ndim != 2:
        raise ValueError(f"Unexpected Faces_vector shape: {faces_vector.shape}")
    if faces_vector.shape[1] < BASE_FACE_VECTOR_DIM:
        raise ValueError(f"Faces_vector has fewer than {BASE_FACE_VECTOR_DIM} columns: {faces_vector.shape}")

    base_faces = faces_vector[:, :BASE_FACE_VECTOR_DIM]
    counts = compute_face_edge_count_features(edge_index, edges_vector, base_faces.shape[0])
    return np.concatenate([base_faces, counts], axis=1).astype(np.float32)


def copy_attrs(source, target) -> None:
    for key, value in source.attrs.items():
        target.attrs[key] = value


def create_dataset_like(group: h5py.Group, name: str, source_dataset: h5py.Dataset, data) -> None:
    kwargs = {}
    if np.asarray(data).shape:
        kwargs["compression"] = source_dataset.compression or "gzip"
    dataset = group.create_dataset(name, data=data, **kwargs)
    copy_attrs(source_dataset, dataset)


def real_edge_mask(edges_vector: np.ndarray) -> np.ndarray:
    edges_vector = np.asarray(edges_vector)
    if edges_vector.size == 0:
        return np.zeros((0,), dtype=bool)
    return edges_vector[:, -1] != -1


def copy_group_with_upgraded_features(
    source_group: h5py.Group,
    target_file: h5py.File,
    drop_symmetry_edges: bool,
    symmetry_virtual_edges_state: str | None = None,
) -> tuple[int, int, int]:
    group = target_file.create_group(source_group.name.rsplit("/", 1)[-1])
    copy_attrs(source_group, group)

    faces_vector = np.asarray(source_group["Faces_vector"])
    edges_vector = np.asarray(source_group["Edges_vector"])
    edges_u_list = np.asarray(source_group["Edges_u_list"])
    edge_index = np.asarray(source_group["edge_index"])

    if drop_symmetry_edges:
        mask = real_edge_mask(edges_vector)
        edge_axis_mask = mask
        edges_vector = edges_vector[edge_axis_mask]
        if edges_u_list.shape[0] == edge_axis_mask.shape[0]:
            edges_u_list = edges_u_list[edge_axis_mask]
        if edge_index.ndim == 2 and edge_index.shape[0] == 2:
            edge_index = edge_index[:, edge_axis_mask]
        elif edge_index.ndim == 2 and edge_index.shape[1] == 2:
            edge_index = edge_index[edge_axis_mask]
        else:
            raise ValueError(f"Unexpected edge_index shape: {edge_index.shape}")

    upgraded_faces = upgrade_faces_vector(faces_vector, edge_index, edges_vector)

    for dataset_name, source_dataset in source_group.items():
        if dataset_name == "Faces_vector":
            create_dataset_like(group, dataset_name, source_dataset, upgraded_faces)
        elif dataset_name == "Edges_vector":
            create_dataset_like(group, dataset_name, source_dataset, edges_vector.astype(np.float32))
        elif dataset_name == "Edges_u_list":
            create_dataset_like(group, dataset_name, source_dataset, edges_u_list.astype(np.float32))
        elif dataset_name == "edge_index":
            create_dataset_like(group, dataset_name, source_dataset, edge_index.astype(np.int32))
        else:
            create_dataset_like(group, dataset_name, source_dataset, np.asarray(source_dataset))

    group.attrs["face_vector_base_dim"] = BASE_FACE_VECTOR_DIM
    group.attrs["face_vector_dim"] = UPGRADED_FACE_VECTOR_DIM
    group.attrs["added_face_features"] = json.dumps(EDGE_COUNT_FEATURE_NAMES)
    symmetry_state = symmetry_virtual_edges_state or ("none" if drop_symmetry_edges else "bidirectional")
    group.attrs["symmetry_virtual_edges"] = symmetry_state
    return int(upgraded_faces.shape[0]), int(edges_vector.shape[0]), int(np.count_nonzero(edges_vector[:, -1] == -1))


def convert_h5_file(source_h5: Path, output_h5: Path, drop_symmetry_edges: bool) -> dict:
    output_h5.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "source_h5": str(source_h5),
        "output_h5": str(output_h5),
        "drop_symmetry_edges": drop_symmetry_edges,
        "groups": 0,
        "faces": 0,
        "edges": 0,
        "symmetry_virtual_edges": 0,
    }
    with h5py.File(source_h5, "r") as source, h5py.File(output_h5, "w") as target:
        copy_attrs(source, target)
        for key in sorted(source.keys()):
            face_count, edge_count, virtual_count = copy_group_with_upgraded_features(
                source_group=source[key],
                target_file=target,
                drop_symmetry_edges=drop_symmetry_edges,
            )
            summary["groups"] += 1
            summary["faces"] += face_count
            summary["edges"] += edge_count
            summary["symmetry_virtual_edges"] += virtual_count

        target.attrs["face_vector_base_dim"] = BASE_FACE_VECTOR_DIM
        target.attrs["face_vector_dim"] = UPGRADED_FACE_VECTOR_DIM
        target.attrs["added_face_features"] = json.dumps(EDGE_COUNT_FEATURE_NAMES)
        target.attrs["symmetry_virtual_edges"] = "none" if drop_symmetry_edges else "bidirectional"
    return summary


def normalise_split_name(split: str) -> str:
    split_key = str(split).strip().lower()
    if split_key not in SPLIT_ALIASES:
        raise ValueError(f"Unknown split: {split}")
    return SPLIT_ALIASES[split_key]


def split_sort_key(row: dict) -> tuple:
    sample_index = str(row.get("sample_index", "")).strip()
    if sample_index.isdigit():
        return (0, int(sample_index))
    part_id = str(row.get("part_id", ""))
    return (1, part_id.lower())


def read_step_manifest(manifest_path: Path, requested_splits: list[str]) -> dict[str, list[dict]]:
    requested = {normalise_split_name(split) for split in requested_splits}
    splits = {"train": [], "validate": [], "test": []}
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            split = normalise_split_name(row.get("split", ""))
            if split not in requested:
                continue
            part_id = row.get("part_id") or row.get("model_id") or row.get("id")
            step_path = row.get("step_path") or row.get("path") or row.get("file_path")
            if not part_id or not step_path:
                raise ValueError(f"Manifest row lacks part_id or step_path: {row}")
            row = dict(row)
            row["split"] = split
            row["part_id"] = str(part_id)
            row["step_path"] = str(step_path)
            splits[split].append(row)

    for split in list(splits):
        splits[split].sort(key=split_sort_key)
    selected_total = sum(len(rows) for rows in splits.values())
    if selected_total == 0:
        raise ValueError(f"No selected STEP rows found in manifest: {manifest_path}")
    return splits


def choose_worker_count(requested_workers: int) -> int:
    if requested_workers and requested_workers > 0:
        return requested_workers
    cpu_count = os.cpu_count() or 1
    return max(1, min(16, cpu_count - 2))


def safe_stem(value: str) -> str:
    clean = "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in str(value))
    return clean or "part"


def output_mode_names(convert: str) -> list[str]:
    if convert == "both":
        return [MODE_NAMES["with"], MODE_NAMES["without"]]
    return [MODE_NAMES[convert]]


def make_step_conversion_tasks(
    split_rows: dict[str, list[dict]],
    temp_root: Path,
    modes: list[str],
    resume_tmp: bool,
) -> list[dict]:
    tasks = []
    for mode_name in modes:
        for split, rows in split_rows.items():
            if not rows:
                continue
            for local_index, row in enumerate(rows):
                part_id = str(row["part_id"])
                task_stem = f"{local_index:06d}_{safe_stem(part_id)}"
                tasks.append(
                    {
                        "mode_name": mode_name,
                        "split": split,
                        "part_id": part_id,
                        "step_path": row["step_path"],
                        "raw_h5": str(temp_root / mode_name / split / f"{task_stem}.h5"),
                        "resume_tmp": resume_tmp,
                    }
                )
    return tasks


def temp_h5_has_group(raw_h5: Path, part_id: str) -> bool:
    if not raw_h5.exists():
        return False
    try:
        with h5py.File(raw_h5, "r") as handle:
            if part_id not in handle:
                return False
            group = handle[part_id]
            return all(name in group for name in ("Faces_vector", "Edges_vector", "Edges_u_list", "edge_index"))
    except (OSError, KeyError, ValueError):
        return False


def target_h5_has_upgraded_group(target_h5: Path, part_id: str) -> bool:
    if not target_h5.exists():
        return False
    try:
        with h5py.File(target_h5, "r") as handle:
            if part_id not in handle:
                return False
            group = handle[part_id]
            if "Faces_vector" not in group:
                return False
            return int(group["Faces_vector"].shape[1]) >= UPGRADED_FACE_VECTOR_DIM
    except (OSError, KeyError, ValueError):
        return False


def convert_one_step_to_temp_h5(task: dict) -> dict:
    os.environ["PYTHONWARNINGS"] = "ignore::DeprecationWarning"
    warnings.simplefilter("ignore", DeprecationWarning)
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings("ignore", message=".*BRep_Tool_Surface.*", category=DeprecationWarning)
    warnings.filterwarnings("ignore", message=".*breptools_UVBounds.*", category=DeprecationWarning)
    from Convert_Brep_to_h5 import Read_Step_Model

    raw_h5 = Path(task["raw_h5"])
    raw_h5.parent.mkdir(parents=True, exist_ok=True)
    stderr_log = raw_h5.with_suffix(".stderr.log")
    mode_name = task["mode_name"]
    part_id = str(task["part_id"])
    step_path = str(task["step_path"])
    result = dict(task)

    if task.get("resume_tmp", True) and temp_h5_has_group(raw_h5, part_id):
        result["status"] = "reused_tmp"
        result["stderr_log"] = str(stderr_log)
        return result

    if raw_h5.exists():
        raw_h5.unlink()
    if stderr_log.exists():
        stderr_log.unlink()

    reader = Read_Step_Model()
    with stderr_log.open("w", encoding="utf-8", errors="ignore") as stderr_handle:
        with contextlib.redirect_stderr(stderr_handle):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                warnings.filterwarnings("ignore", message=".*BRep_Tool_Surface.*", category=DeprecationWarning)
                warnings.filterwarnings("ignore", message=".*breptools_UVBounds.*", category=DeprecationWarning)
                if mode_name == "with_symmetry_prior":
                    reader.create_graphs(str(raw_h5), step_path, part_id)
                elif mode_name == "without_symmetry_prior":
                    reader.create_graphs_no_pair(str(raw_h5), step_path, part_id)
                else:
                    raise ValueError(f"Unknown conversion mode: {mode_name}")

    with h5py.File(raw_h5, "r") as handle:
        if part_id not in handle:
            raise RuntimeError(f"Temporary H5 lacks group {part_id}: {raw_h5}")
    result["status"] = "ok"
    result["stderr_log"] = str(stderr_log)
    return result


def iter_chunks(items: list[dict], chunk_size: int):
    chunk_size = max(1, int(chunk_size))
    for start in range(0, len(items), chunk_size):
        yield items[start : start + chunk_size]


def initialise_stream_target_h5(target_h5: Path, mode_name: str) -> None:
    target_h5.parent.mkdir(parents=True, exist_ok=True)
    symmetry_state = "bidirectional" if mode_name == "with_symmetry_prior" else "none"
    with h5py.File(target_h5, "a") as target:
        target.attrs["face_vector_base_dim"] = BASE_FACE_VECTOR_DIM
        target.attrs["face_vector_dim"] = UPGRADED_FACE_VECTOR_DIM
        target.attrs["added_face_features"] = json.dumps(EDGE_COUNT_FEATURE_NAMES)
        target.attrs["symmetry_virtual_edges"] = symmetry_state
        target.attrs["source_conversion"] = "step_manifest_parallel_streaming"


def append_temp_results_to_target(results: list[dict], target_h5: Path, mode_name: str) -> dict:
    target_h5.parent.mkdir(parents=True, exist_ok=True)
    symmetry_state = "bidirectional" if mode_name == "with_symmetry_prior" else "none"
    summary = {
        "mode": mode_name,
        "split": target_h5.stem if target_h5.stem != "validate" else "validate",
        "h5_path": str(target_h5),
        "groups": 0,
        "faces": 0,
        "edges": 0,
        "symmetry_virtual_edges": 0,
    }

    with h5py.File(target_h5, "a") as target:
        target.attrs["face_vector_base_dim"] = BASE_FACE_VECTOR_DIM
        target.attrs["face_vector_dim"] = UPGRADED_FACE_VECTOR_DIM
        target.attrs["added_face_features"] = json.dumps(EDGE_COUNT_FEATURE_NAMES)
        target.attrs["symmetry_virtual_edges"] = symmetry_state
        target.attrs["source_conversion"] = "step_manifest_parallel_streaming"

        for result in sorted(results, key=split_sort_key):
            raw_h5 = Path(result["raw_h5"])
            part_id = str(result["part_id"])
            if part_id in target:
                continue
            with h5py.File(raw_h5, "r") as source:
                face_count, edge_count, virtual_count = copy_group_with_upgraded_features(
                    source_group=source[part_id],
                    target_file=target,
                    drop_symmetry_edges=False,
                    symmetry_virtual_edges_state=symmetry_state,
                )
            summary["groups"] += 1
            summary["faces"] += face_count
            summary["edges"] += edge_count
            summary["symmetry_virtual_edges"] += virtual_count
    return summary


def cleanup_temp_results(results: list[dict]) -> int:
    removed = 0
    for result in results:
        for path_key in ("raw_h5", "stderr_log"):
            path_value = result.get(path_key)
            if not path_value:
                continue
            path = Path(path_value)
            if path.exists():
                try:
                    path.unlink()
                    removed += 1
                except OSError:
                    pass
    return removed


def write_step_manifest_records(output_root: Path, split_rows: dict[str, list[dict]], args: argparse.Namespace) -> None:
    records_dir = output_root / "split_records"
    records_dir.mkdir(parents=True, exist_ok=True)
    rows = [row for split in ("train", "validate", "test") for row in split_rows.get(split, [])]
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    if fieldnames:
        with (records_dir / "split_manifest.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    (records_dir / "split_manifest.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = {
        "source_mode": "step_manifest",
        "model_root": str(args.model_root),
        "manifest_path": str(args.manifest_path),
        "output_root": str(output_root),
        "split_counts": {split: len(split_rows.get(split, [])) for split in ("train", "validate", "test")},
    }
    (records_dir / "split_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


def merge_temp_results_for_split(
    results: list[dict],
    target_h5: Path,
    mode_name: str,
    overwrite: bool,
) -> dict:
    target_h5.parent.mkdir(parents=True, exist_ok=True)
    temp_target = target_h5.with_suffix(target_h5.suffix + ".tmp_merge")
    if temp_target.exists():
        temp_target.unlink()
    if target_h5.exists() and not overwrite:
        raise FileExistsError(f"Output H5 already exists. Use --overwrite_h5 or remove it: {target_h5}")

    summary = {
        "mode": mode_name,
        "split": target_h5.stem if target_h5.stem != "validate" else "validate",
        "h5_path": str(target_h5),
        "groups": 0,
        "faces": 0,
        "edges": 0,
        "symmetry_virtual_edges": 0,
    }
    symmetry_state = "bidirectional" if mode_name == "with_symmetry_prior" else "none"

    with h5py.File(temp_target, "w") as target:
        for result in sorted(results, key=lambda item: (item["split"], split_sort_key(item))):
            raw_h5 = Path(result["raw_h5"])
            part_id = str(result["part_id"])
            with h5py.File(raw_h5, "r") as source:
                face_count, edge_count, virtual_count = copy_group_with_upgraded_features(
                    source_group=source[part_id],
                    target_file=target,
                    drop_symmetry_edges=False,
                    symmetry_virtual_edges_state=symmetry_state,
                )
            summary["groups"] += 1
            summary["faces"] += face_count
            summary["edges"] += edge_count
            summary["symmetry_virtual_edges"] += virtual_count

        target.attrs["face_vector_base_dim"] = BASE_FACE_VECTOR_DIM
        target.attrs["face_vector_dim"] = UPGRADED_FACE_VECTOR_DIM
        target.attrs["added_face_features"] = json.dumps(EDGE_COUNT_FEATURE_NAMES)
        target.attrs["symmetry_virtual_edges"] = symmetry_state
        target.attrs["source_conversion"] = "step_manifest_parallel"

    if target_h5.exists():
        target_h5.unlink()
    os.replace(temp_target, target_h5)
    return summary


def convert_step_manifest_files(args: argparse.Namespace) -> list[dict]:
    output_root = args.dataset_root
    modes = output_mode_names(args.convert)
    split_rows = read_step_manifest(args.manifest_path, args.splits)
    if args.max_per_split and args.max_per_split > 0:
        split_rows = {split: rows[: args.max_per_split] for split, rows in split_rows.items()}
    write_step_manifest_records(output_root, split_rows, args)

    temp_root = args.tmp_root or (output_root / "_tmp_parallel_full_model_edgecount")
    temp_root = Path(temp_root)
    if temp_root.exists() and args.restart_tmp:
        shutil.rmtree(temp_root)
    temp_root.mkdir(parents=True, exist_ok=True)

    for mode_name in modes:
        mode_root = output_root / mode_name
        mode_root.mkdir(parents=True, exist_ok=True)
        if args.restart_output_h5:
            for filename in {"train.h5", "validate.h5", "test.h5"}:
                h5_path = mode_root / filename
                if h5_path.exists():
                    h5_path.unlink()
        for split in ("train", "validate", "test"):
            initialise_stream_target_h5(mode_root / SPLIT_FILENAMES[split], mode_name)

    tasks = make_step_conversion_tasks(split_rows, temp_root, modes, resume_tmp=args.resume_tmp)
    pending_tasks = []
    skipped_output_count = 0
    removed_merged_tmp_count = 0
    for task in tasks:
        target_h5 = output_root / task["mode_name"] / SPLIT_FILENAMES[task["split"]]
        task["target_h5"] = str(target_h5)
        if target_h5_has_upgraded_group(target_h5, str(task["part_id"])):
            skipped_output_count += 1
            if not args.keep_tmp:
                removed_merged_tmp_count += cleanup_temp_results(
                    [
                        {
                            "raw_h5": task.get("raw_h5"),
                            "stderr_log": str(Path(task["raw_h5"]).with_suffix(".stderr.log")),
                        }
                    ]
                )
            continue
        pending_tasks.append(task)

    worker_count = choose_worker_count(args.num_workers)
    print(f"STEP manifest: {args.manifest_path}", flush=True)
    print(f"Output root: {output_root}", flush=True)
    print(f"Temporary H5 root: {temp_root}", flush=True)
    print(f"Resume temporary H5 files: {args.resume_tmp}", flush=True)
    print(f"Modes: {', '.join(modes)}", flush=True)
    print(f"Tasks: {len(tasks)}; pending={len(pending_tasks)}; already_merged={skipped_output_count}; workers={worker_count}", flush=True)
    print(f"Streaming merge batch size: {args.merge_batch_size}", flush=True)
    if removed_merged_tmp_count:
        print(f"Removed {removed_merged_tmp_count} temp files already present in final H5.", flush=True)

    start_time = time.time()
    summaries = []
    failures = []
    reused_tmp_count = 0
    processed_count = 0
    merged_group_count = skipped_output_count
    removed_temp_count = removed_merged_tmp_count

    for mode_name in modes:
        for split in ("train", "validate", "test"):
            split_tasks = [
                task for task in pending_tasks if task["mode_name"] == mode_name and task["split"] == split
            ]
            if not split_tasks:
                continue
            target_h5 = output_root / mode_name / SPLIT_FILENAMES[split]
            for batch_index, batch_tasks in enumerate(iter_chunks(split_tasks, args.merge_batch_size), start=1):
                batch_completed = []
                with ProcessPoolExecutor(max_workers=worker_count) as executor:
                    future_to_task = {
                        executor.submit(convert_one_step_to_temp_h5, task): task for task in batch_tasks
                    }
                    for future in as_completed(future_to_task):
                        task = future_to_task[future]
                        try:
                            result = future.result()
                            batch_completed.append(result)
                            if result.get("status") == "reused_tmp":
                                reused_tmp_count += 1
                        except Exception as error:
                            failed = dict(task)
                            failed["error"] = f"{type(error).__name__}: {error}"
                            failures.append(failed)
                            print(
                                f"[failed] {task['mode_name']} {task['split']} {task['part_id']}: {error}",
                                flush=True,
                            )

                if batch_completed:
                    batch_summary = append_temp_results_to_target(batch_completed, target_h5, mode_name)
                    summaries.append(batch_summary)
                    merged_group_count += batch_summary["groups"]
                    if not args.keep_tmp:
                        removed_temp_count += cleanup_temp_results(batch_completed)

                processed_count += len(batch_tasks)
                elapsed = time.time() - start_time
                rate = processed_count / elapsed if elapsed > 0 else 0.0
                remaining = (len(pending_tasks) - processed_count) / rate if rate > 0 else 0.0
                print(
                    f"[{mode_name}/{split}] batch {batch_index}: "
                    f"processed={processed_count}/{len(pending_tasks)}, "
                    f"merged_total={merged_group_count}/{len(tasks)}, failures={len(failures)}, "
                    f"reused_tmp={reused_tmp_count}, removed_temp_files={removed_temp_count}, "
                    f"eta={remaining / 60:.1f} min",
                    flush=True,
                )

    failure_path = output_root / "full_model_step_to_h5_edgecount_failures.json"
    failure_path.write_text(json.dumps(failures, indent=2, ensure_ascii=False), encoding="utf-8")

    summary_path = args.summary_path or (output_root / "full_model_step_to_h5_edgecount_summary.json")
    summary_payload = {
        "source_mode": "step_manifest",
        "model_root": str(args.model_root),
        "manifest_path": str(args.manifest_path),
        "output_root": str(output_root),
        "tmp_root": str(temp_root),
        "num_workers": worker_count,
        "resume_tmp": args.resume_tmp,
        "streaming_merge": True,
        "merge_batch_size": args.merge_batch_size,
        "skipped_output_count": skipped_output_count,
        "merged_group_count": merged_group_count,
        "reused_tmp_count": reused_tmp_count,
        "removed_temp_file_count": removed_temp_count,
        "added_face_features": EDGE_COUNT_FEATURE_NAMES,
        "summaries": summaries,
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    if failures:
        raise RuntimeError(f"STEP conversion finished with {len(failures)} failures. See {failure_path}")

    if not args.keep_tmp and temp_root.exists() and not any(temp_root.rglob("*.h5")):
        shutil.rmtree(temp_root)
    print(f"Saved summary: {summary_path}", flush=True)
    return summaries


def install_converted_file(temp_h5: Path, target_h5: Path, backup: bool) -> None:
    backup_h5 = target_h5.with_suffix(target_h5.suffix + ".before_edgecount.bak")
    if backup and target_h5.exists() and not backup_h5.exists():
        os.replace(target_h5, backup_h5)
    elif target_h5.exists():
        target_h5.unlink()
    os.replace(temp_h5, target_h5)


def convert_split_files(args: argparse.Namespace) -> list[dict]:
    dataset_root = args.dataset_root
    with_root = dataset_root / "with_symmetry_prior"
    without_root = dataset_root / "without_symmetry_prior"
    summaries = []

    for split in args.splits:
        filename = SPLIT_FILENAMES[split]
        source_h5 = with_root / filename
        if not source_h5.exists():
            raise FileNotFoundError(f"Missing source H5: {source_h5}")

        temp_with = with_root / f".{filename}.edgecount.tmp"
        summary_with = convert_h5_file(source_h5, temp_with, drop_symmetry_edges=False)
        if args.in_place:
            install_converted_file(temp_with, source_h5, backup=not args.no_backup)
            summary_with["installed_h5"] = str(source_h5)
        else:
            dry_output = with_root / f"{Path(filename).stem}_edgecount.h5"
            if dry_output.exists():
                dry_output.unlink()
            os.replace(temp_with, dry_output)
            summary_with["installed_h5"] = str(dry_output)
        summaries.append(summary_with)

        temp_without = without_root / f".{filename}.edgecount.tmp"
        output_without = without_root / filename
        summary_without = convert_h5_file(source_h5, temp_without, drop_symmetry_edges=True)
        if args.in_place:
            install_converted_file(temp_without, output_without, backup=not args.no_backup)
            summary_without["installed_h5"] = str(output_without)
        else:
            dry_output_without = without_root / f"{Path(filename).stem}_edgecount.h5"
            if dry_output_without.exists():
                dry_output_without.unlink()
            os.replace(temp_without, dry_output_without)
            summary_without["installed_h5"] = str(dry_output_without)
        summaries.append(summary_without)

    summary_path = args.summary_path or (dataset_root / "edge_count_h5_conversion_summary.json")
    summary_path.write_text(json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved summary: {summary_path}", flush=True)
    return summaries


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build or upgrade Full Model H5 files by appending num_convex_edges, "
            "num_concave_edges, and num_smooth_edges to Faces_vector. The default "
            "mode reads SM_CAD_Model split_manifest.csv and writes with/without "
            "symmetry-prior H5 files."
        )
    )
    parser.add_argument(
        "--source_mode",
        choices=["step_manifest", "existing_h5"],
        default="step_manifest",
        help="step_manifest converts STEP files first; existing_h5 upgrades existing with_symmetry_prior H5 files.",
    )
    parser.add_argument("--model_root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--manifest_path", type=Path, default=DEFAULT_STEP_MANIFEST)
    parser.add_argument(
        "--dataset_root",
        "--output_root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help="Output dataset root containing with_symmetry_prior and without_symmetry_prior.",
    )
    parser.add_argument("--splits", nargs="+", default=["train", "validate", "test"], choices=sorted(SPLIT_FILENAMES))
    parser.add_argument(
        "--convert",
        choices=["with", "without", "both"],
        default="both",
        help="Only used by source_mode=step_manifest.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="Parallel STEP conversion workers. 0 means auto, capped at 16.",
    )
    parser.add_argument(
        "--tmp_root",
        type=Path,
        default=None,
        help=(
            "Directory for per-model temporary H5 files. Use this to put "
            "_tmp_parallel_full_model_edgecount on a drive with sufficient space."
        ),
    )
    parser.add_argument(
        "--resume_tmp",
        action="store_true",
        default=True,
        help="Reuse complete per-model temporary H5 files from a previous interrupted run.",
    )
    parser.add_argument(
        "--no_resume_tmp",
        action="store_false",
        dest="resume_tmp",
        help="Ignore existing temporary H5 files and reconvert every model.",
    )
    parser.add_argument(
        "--restart_tmp",
        action="store_true",
        help="Delete tmp_root before converting. Use only when you want to discard previous temporary H5 files.",
    )
    parser.add_argument(
        "--restart_output_h5",
        action="store_true",
        help="Delete existing final train/validate/test H5 files before converting. Do not use for resume.",
    )
    parser.add_argument(
        "--max_per_split",
        type=int,
        default=0,
        help="Debug only: limit rows per split. 0 converts all selected rows.",
    )
    parser.add_argument(
        "--merge_batch_size",
        type=int,
        default=200,
        help=(
            "Number of per-model temporary H5 files to convert before streaming "
            "them into the final split H5 and deleting the batch cache."
        ),
    )
    parser.add_argument("--overwrite_h5", action="store_true", default=True)
    parser.add_argument(
        "--keep_existing_h5",
        action="store_false",
        dest="overwrite_h5",
        help="Do not overwrite existing output H5 files.",
    )
    parser.add_argument("--keep_tmp", action="store_true", help="Keep per-model temporary H5 files after successful merging.")
    parser.add_argument("--in_place", action="store_true", default=True, help="Replace train/validate/test H5 files.")
    parser.add_argument("--dry_run_outputs", action="store_false", dest="in_place", help="Write *_edgecount.h5 outputs.")
    parser.add_argument("--no_backup", action="store_true", help="Do not keep *.before_edgecount.bak backups.")
    parser.add_argument("--summary_path", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.source_mode == "step_manifest":
        convert_step_manifest_files(args)
    else:
        convert_split_files(args)


if __name__ == "__main__":
    main()

