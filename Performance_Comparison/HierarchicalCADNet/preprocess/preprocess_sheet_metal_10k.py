"""Preprocess the fixed 10k sheet-metal split for Hierarchical CADNet.

Run this file directly from PyCharm. The pipeline is resumable:
1. Convert each STEP model into an independent hierarchical graph H5.
2. Merge valid model H5 files into one graph H5 per split.
3. Generate one Hierarchical CADNet batch H5 per split.
"""

import argparse
import csv
import hashlib
import json
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np


# Direct-run configuration. These values can be edited before clicking Run.
DEFAULT_MANIFEST = Path(
    "data/split_records/split_manifest.csv"
)
DEFAULT_OUTPUT_ROOT = Path(
    "data/hierarchical_cadnet_step_native"
)
DEFAULT_NUM_WORKERS = 2
DEFAULT_VERTICES_PER_BATCH = 10000
DEFAULT_MAX_PER_SPLIT = 0  # 0 processes every model listed in the current split manifest.
PROGRESS_EVERY = 10
EXPECTED_SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
MIN_LABEL = 0
MAX_LABEL = 12
EPSILON = 1e-6

SPLIT_ORDER = ("train", "val", "test")
REQUIRED_GRAPH_DATASETS = {
    "V_1",
    "V_2",
    "labels",
    "A_1_idx",
    "A_1_values",
    "A_1_shape",
    "E_1_idx",
    "E_1_values",
    "E_1_shape",
    "E_2_idx",
    "E_2_values",
    "E_2_shape",
    "E_3_idx",
    "E_3_values",
    "E_3_shape",
    "A_2_idx",
    "A_2_values",
    "A_2_shape",
    "A_3_idx",
    "A_3_values",
    "A_3_shape",
}


def compute_pipeline_signature():
    root = Path(__file__).resolve().parent
    source_paths = [
        Path(__file__).resolve(),
        root / "generate_hier_graphs.py",
        root / "generate_batches.py",
        root / "src" / "brep_operations.py",
        root / "src" / "mesh_operations.py",
        root / "src" / "write_hier_graphs.py",
    ]
    digest = hashlib.sha256()
    for path in source_paths:
        digest.update(str(path.relative_to(root)).encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


PIPELINE_SIGNATURE = compute_pipeline_signature()


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_runtime_dependencies():
    try:
        import OCC
        import generate_hier_graphs  # noqa: F401
        import generate_batches  # noqa: F401
        import src.brep_operations  # noqa: F401
        import src.mesh_operations  # noqa: F401
        import src.write_hier_graphs  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Hierarchical B-Rep preprocessing dependencies are unavailable in the current "
            "Python interpreter. Use an environment containing pythonocc-core, h5py, and "
            "NumPy; on this workstation use the sheet_metal_AFR interpreter."
        ) from exc
    return getattr(OCC, "VERSION", "unknown")


def normalize_split(split):
    value = str(split).strip().lower()
    if value == "validate":
        return "val"
    if value not in SPLIT_ORDER:
        raise ValueError("Unsupported split: %s" % split)
    return value


def load_manifest(manifest_path, max_per_split=0):
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        raise FileNotFoundError("Manifest does not exist: %s" % manifest_path)

    if manifest_path.suffix.lower() == ".json":
        with manifest_path.open("r", encoding="utf-8") as handle:
            source_rows = json.load(handle)
        if isinstance(source_rows, dict):
            source_rows = source_rows.get("samples", [])
    else:
        with manifest_path.open("r", newline="", encoding="utf-8") as handle:
            source_rows = list(csv.DictReader(handle))

    counts = {split: 0 for split in SPLIT_ORDER}
    rows = []
    for source_row in source_rows:
        split = normalize_split(source_row["split"])
        if max_per_split and counts[split] >= max_per_split:
            continue
        step_path = Path(source_row["step_path"])
        part_id = str(source_row.get("part_id", step_path.stem))
        rows.append(
            {
                "sample_index": int(source_row.get("sample_index", len(rows))),
                "part_id": part_id,
                "split": split,
                "step_path": str(step_path),
            }
        )
        counts[split] += 1
    return rows


def validate_split_ratios(rows):
    total = len(rows)
    counts = {split: sum(row["split"] == split for row in rows) for split in SPLIT_ORDER}
    expected = {
        split: int(total * ratio)
        for split, ratio in EXPECTED_SPLIT_RATIOS.items()
    }
    expected["test"] = total - expected["train"] - expected["val"]
    if counts != expected:
        raise RuntimeError(
            "Manifest must use the exact 70.00%%/15.00%%/15.00%% split. "
            "Expected %s, found %s." % (expected, counts)
        )
    return counts


def validate_test_only_split(rows):
    total = len(rows)
    counts = {split: sum(row["split"] == split for row in rows) for split in SPLIT_ORDER}
    expected = {"train": 0, "val": 0, "test": total}
    if counts != expected:
        raise RuntimeError(
            "Test-only challenge preprocessing requires all models to be assigned to the test split. "
            "Expected %s, found %s." % (expected, counts)
        )
    return counts


def validate_manifest_identifiers(rows):
    mismatched = [
        row for row in rows
        if str(row["part_id"]) != Path(row["step_path"]).stem
    ]
    if mismatched:
        raise RuntimeError(
            "Every manifest part_id must equal its STEP filename stem so all comparison "
            "preprocessors use the same model identifier."
        )


def _validate_sparse_group(group, prefix, expected_shape):
    indices = np.asarray(group[prefix + "_idx"])
    values = np.asarray(group[prefix + "_values"])
    shape = np.asarray(group[prefix + "_shape"]).reshape(-1)
    if shape.shape != (2,) or tuple(shape.astype(int)) != tuple(expected_shape):
        return False, "%s shape mismatch" % prefix
    if indices.ndim != 2 or indices.shape[1] != 2 or indices.shape[0] != values.shape[0]:
        return False, "%s sparse index/value mismatch" % prefix
    if not np.isfinite(values).all():
        return False, "%s contains non-finite values" % prefix
    if indices.size:
        if np.any(indices < 0) or np.any(indices[:, 0] >= expected_shape[0]) or np.any(
            indices[:, 1] >= expected_shape[1]
        ):
            return False, "%s contains out-of-bounds indices" % prefix
    return True, ""


def validate_graph_file(graph_path, part_id):
    graph_path = Path(graph_path)
    if not graph_path.exists():
        return False, "file does not exist"
    try:
        with h5py.File(str(graph_path), "r") as handle:
            if str(part_id) not in handle:
                return False, "missing graph group"
            group = handle[str(part_id)]
            missing = REQUIRED_GRAPH_DATASETS.difference(group.keys())
            if missing:
                return False, "missing datasets: %s" % ", ".join(sorted(missing))
            if group["V_1"].ndim != 2 or group["V_1"].shape[0] == 0:
                return False, "invalid V_1"
            if group["V_2"].ndim != 2 or group["V_2"].shape[0] == 0:
                return False, "invalid V_2"
            if group["labels"].shape[0] != group["V_1"].shape[0]:
                return False, "face-label count mismatch"
            v_1 = np.asarray(group["V_1"])
            v_2 = np.asarray(group["V_2"])
            labels = np.asarray(group["labels"]).reshape(-1)
            if not np.isfinite(v_1).all() or not np.isfinite(v_2).all():
                return False, "node features contain non-finite values"
            if not np.isfinite(labels).all():
                return False, "labels contain non-finite values"
            if not np.allclose(labels, np.round(labels)):
                return False, "labels must be integers"
            if np.any(labels < MIN_LABEL) or np.any(labels > MAX_LABEL):
                return False, "labels must be in [%d, %d]" % (MIN_LABEL, MAX_LABEL)

            face_count = v_1.shape[0]
            facet_count = v_2.shape[0]
            expected_shapes = {
                "A_1": (face_count, face_count),
                "E_1": (face_count, face_count),
                "E_2": (face_count, face_count),
                "E_3": (face_count, face_count),
                "A_2": (facet_count, facet_count),
                "A_3": (facet_count, face_count),
            }
            for prefix, expected_shape in expected_shapes.items():
                valid, reason = _validate_sparse_group(group, prefix, expected_shape)
                if not valid:
                    return False, reason
    except Exception as exc:
        return False, repr(exc)
    return True, ""


def graph_path_for_row(output_root, row):
    return Path(output_root) / "model_graphs" / row["split"] / ("%s.h5" % row["part_id"])


def graph_output_is_current(graph_path, step_path, part_id):
    step_path = Path(step_path)
    valid, _ = validate_graph_file(graph_path, part_id)
    if not valid or not step_path.exists():
        return False
    step_stat = step_path.stat()
    try:
        with h5py.File(str(graph_path), "r") as handle:
            group = handle[str(part_id)]
            required_attrs = {
                "pipeline_signature",
                "source_step_mtime_ns",
                "source_step_size",
                "source_step_sha256",
            }
            if not required_attrs.issubset(group.attrs.keys()):
                return False
            return (
                group.attrs.get("pipeline_signature", "") == PIPELINE_SIGNATURE
                and int(group.attrs.get("source_step_mtime_ns", -1)) == step_stat.st_mtime_ns
                and int(group.attrs.get("source_step_size", -1)) == step_stat.st_size
                and group.attrs.get("source_step_sha256", "") == file_sha256(step_path)
            )
    except Exception:
        return False


def write_graph_provenance(graph_path, part_id, step_path):
    step_stat = Path(step_path).stat()
    with h5py.File(str(graph_path), "a") as handle:
        group = handle[str(part_id)]
        group.attrs["pipeline_signature"] = PIPELINE_SIGNATURE
        group.attrs["source_step_mtime_ns"] = step_stat.st_mtime_ns
        group.attrs["source_step_size"] = step_stat.st_size
        group.attrs["source_step_sha256"] = file_sha256(step_path)


def reconcile_model_graphs(rows, output_root):
    output_root = Path(output_root)
    expected = {
        split: {str(row["part_id"]) + ".h5" for row in rows if row["split"] == split}
        for split in SPLIT_ORDER
    }
    removed = 0
    for split in SPLIT_ORDER:
        split_dir = output_root / "model_graphs" / split
        if not split_dir.exists():
            continue
        for path in split_dir.glob("*.h5"):
            if path.name not in expected[split]:
                path.unlink()
                removed += 1
    return removed


def prepare_output_for_run(output_root, max_per_split):
    output_root = Path(output_root)
    derived_paths = []
    for directory in ("merged_graphs", "batches", "sub_batches"):
        root = output_root / directory
        if root.exists():
            derived_paths.extend(path for path in root.glob("*.h5") if path.is_file())
    summary_path = output_root / "preprocess_summary.json"
    if summary_path.exists():
        derived_paths.append(summary_path)

    if max_per_split and derived_paths:
        raise RuntimeError(
            "A partial --max_per_split run must use a separate output_root so it cannot "
            "overwrite or invalidate an existing complete dataset."
        )
    for path in derived_paths:
        path.unlink()
    return len(derived_paths)


def build_one_graph(task):
    row, output_root, overwrite = task
    started = time.time()
    graph_path = graph_path_for_row(output_root, row)
    graph_path.parent.mkdir(parents=True, exist_ok=True)
    step_path = Path(row["step_path"])

    if not overwrite and graph_output_is_current(graph_path, step_path, row["part_id"]):
        return dict(
            row,
            graph_path=str(graph_path),
            status="skipped_existing",
            elapsed_seconds=time.time() - started,
            error="",
        )

    if not step_path.exists():
        return dict(
            row,
            graph_path=str(graph_path),
            status="failed_missing_step",
            elapsed_seconds=time.time() - started,
            error="STEP file does not exist.",
        )

    temp_path = graph_path.with_suffix(".tmp.%s.h5" % os.getpid())
    try:
        if temp_path.exists():
            temp_path.unlink()

        import generate_hier_graphs as graph_generator
        from src.brep_operations import get_brep_information
        from src.mesh_operations import get_mesh_information
        from src.write_hier_graphs import write_h5_file

        graph_generator.os = os
        shape, label_map, topo = graph_generator.read_step_with_labels(str(step_path))
        if graph_generator.check_face_in_map(topo, label_map):
            raise RuntimeError("One or more B-Rep faces have no STEP label.")

        graph_generator.triangulate_shape(shape)
        work_faces, work_edges, _ = get_brep_information(shape, label_map)
        facets, facet_edges, _, _ = get_mesh_information(shape)
        write_h5_file(
            str(temp_path),
            row["part_id"],
            work_faces,
            facets,
            work_edges,
            facet_edges,
        )
        write_graph_provenance(temp_path, row["part_id"], step_path)

        valid, reason = validate_graph_file(temp_path, row["part_id"])
        if not valid:
            raise RuntimeError("Generated graph validation failed: %s" % reason)
        os.replace(str(temp_path), str(graph_path))
        return dict(
            row,
            graph_path=str(graph_path),
            status="ok",
            elapsed_seconds=time.time() - started,
            error="",
        )
    except Exception as exc:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass
        return dict(
            row,
            graph_path=str(graph_path),
            status="failed_exception",
            elapsed_seconds=time.time() - started,
            error=repr(exc),
        )


def save_json(path, value):
    path = Path(path)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)
    os.replace(str(temp_path), str(path))


def save_csv(path, rows):
    fieldnames = [
        "sample_index",
        "part_id",
        "split",
        "step_path",
        "graph_path",
        "status",
        "elapsed_seconds",
        "error",
    ]
    path = Path(path)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})
    os.replace(str(temp_path), str(path))


def status_counts(records):
    counts = {}
    for record in records:
        status = record["status"]
        counts[status] = counts.get(status, 0) + 1
    return counts


def write_progress(output_root, records, total, started):
    log_dir = Path(output_root) / "preprocess_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    ordered = sorted(records, key=lambda item: item["sample_index"])
    failures = [record for record in ordered if record["status"].startswith("failed")]
    counts = status_counts(ordered)
    elapsed = time.time() - started
    completed = len(ordered)
    rate = completed / elapsed if elapsed > 0 else 0.0
    remaining = max(total - completed, 0)
    progress = {
        "total": total,
        "completed_this_run": completed,
        "remaining_this_run": remaining,
        "status_counts": counts,
        "elapsed_seconds": elapsed,
        "models_per_second": rate,
        "estimated_remaining_seconds": remaining / rate if rate > 0 else None,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    save_csv(log_dir / "preprocess_records.csv", ordered)
    save_csv(log_dir / "preprocess_failures.csv", failures)
    save_json(log_dir / "progress_status.json", progress)
    return progress


def print_progress(progress):
    elapsed_minutes = progress["elapsed_seconds"] / 60.0
    remaining_seconds = progress["estimated_remaining_seconds"]
    remaining_text = "unknown"
    if remaining_seconds is not None:
        remaining_text = "%.1f min" % (remaining_seconds / 60.0)
    print(
        "[%s] %d/%d | %.1f min elapsed | ETA %s | %s"
        % (
            progress["updated_at"],
            progress["completed_this_run"],
            progress["total"],
            elapsed_minutes,
            remaining_text,
            progress["status_counts"],
        ),
        flush=True,
    )


def convert_models(rows, output_root, num_workers, overwrite):
    started = time.time()
    records = []
    tasks = [(row, str(output_root), overwrite) for row in rows]
    print("Converting %d STEP models with %d worker(s)." % (len(tasks), num_workers))

    if num_workers == 1:
        result_iterator = (build_one_graph(task) for task in tasks)
        for record in result_iterator:
            records.append(record)
            if len(records) % PROGRESS_EVERY == 0 or len(records) == len(tasks):
                print_progress(write_progress(output_root, records, len(tasks), started))
        return records

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        future_to_row = {executor.submit(build_one_graph, task): task[0] for task in tasks}
        for future in as_completed(future_to_row):
            row = future_to_row[future]
            try:
                record = future.result()
            except Exception as exc:
                record = dict(
                    row,
                    graph_path=str(graph_path_for_row(output_root, row)),
                    status="failed_worker",
                    elapsed_seconds=0.0,
                    error=repr(exc),
                )
            records.append(record)
            if len(records) % PROGRESS_EVERY == 0 or len(records) == len(tasks):
                print_progress(write_progress(output_root, records, len(tasks), started))
    return records


def merge_split_graphs(records, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    if temp_path.exists():
        temp_path.unlink()

    copied = 0
    try:
        with h5py.File(str(temp_path), "w") as destination:
            for record in records:
                graph_path = Path(record["graph_path"])
                part_id = str(record["part_id"])
                valid, reason = validate_graph_file(graph_path, part_id)
                if not valid:
                    raise RuntimeError("Invalid graph %s: %s" % (graph_path, reason))
                with h5py.File(str(graph_path), "r") as source:
                    source.copy(part_id, destination, name=part_id)
                copied += 1
                if copied % 100 == 0:
                    print("Merged %d/%d graphs into %s" % (copied, len(records), output_path.name))
        os.replace(str(temp_path), str(output_path))
    except Exception:
        if temp_path.exists():
            temp_path.unlink()
        raise
    return copied


def merge_all_splits(rows, output_root):
    graph_dir = Path(output_root) / "merged_graphs"
    outputs = {}
    for split in SPLIT_ORDER:
        split_records = []
        for row in rows:
            if row["split"] != split:
                continue
            graph_path = graph_path_for_row(output_root, row)
            valid, _ = validate_graph_file(graph_path, row["part_id"])
            if valid:
                split_records.append(dict(row, graph_path=str(graph_path)))
        output_path = graph_dir / ("%s_graphs.h5" % split)
        print("Merging %d valid %s graphs." % (len(split_records), split))
        merge_split_graphs(split_records, output_path)
        outputs[split] = str(output_path)
    return outputs


def validate_merged_completeness(graph_path, rows, split):
    expected = {str(row["part_id"]) for row in rows if row["split"] == split}
    with h5py.File(str(graph_path), "r") as handle:
        actual = set(handle.keys())
    missing = expected - actual
    extra = actual - expected
    if missing or extra:
        raise RuntimeError(
            "%s merged graphs are incomplete: missing %d, extra %d."
            % (split, len(missing), len(extra))
        )
    return len(actual)


def validate_batch_completeness(batch_path, rows, split):
    expected = {str(row["part_id"]) for row in rows if row.get("split", split) == split}
    names = []
    with h5py.File(str(batch_path), "r") as handle:
        for key in handle.keys():
            names.extend(value[0].decode("utf-8") for value in handle[key]["names"][()])
    actual = set(names)
    missing = expected - actual
    extra = actual - expected
    duplicates = len(names) - len(actual)
    if missing or extra or duplicates:
        raise RuntimeError(
            "%s batches are incomplete: missing %d, extra %d, duplicate %d."
            % (split, len(missing), len(extra), duplicates)
        )
    return len(names)


def sparse_to_dense(group, prefix):
    indices = np.asarray(group[prefix + "_idx"], dtype=np.int64)
    values = np.asarray(group[prefix + "_values"], dtype=np.float32)
    shape = tuple(np.asarray(group[prefix + "_shape"], dtype=np.int64).tolist())
    dense = np.zeros(shape, dtype=np.float32)
    if indices.size:
        dense[indices[:, 0], indices[:, 1]] = values
    return dense


def dense_to_sparse(matrix):
    indices = np.transpose(np.nonzero(matrix)).astype(np.int32)
    values = matrix[tuple(indices.T)].astype(np.float32) if indices.size else np.zeros((0,), dtype=np.float32)
    return {
        "indices": indices,
        "values": values,
        "shape": np.asarray(matrix.shape, dtype=np.int32),
    }


def normalize_data(data):
    data = np.asarray(data, dtype=np.float32)
    if data.size == 0:
        return data
    return (data - data.min(axis=0)) / (data.max(axis=0) - data.min(axis=0) + EPSILON)


def partition_face_indices(face_count, concave_edge_indices):
    adjacency = {index: set() for index in range(face_count)}
    for src, dst in np.asarray(concave_edge_indices, dtype=np.int64):
        if src == dst:
            continue
        adjacency[int(src)].add(int(dst))
        adjacency[int(dst)].add(int(src))

    visited = set()
    partitions = []
    for start in range(face_count):
        if start in visited or not adjacency[start]:
            continue
        stack = [start]
        component = []
        visited.add(start)
        while stack:
            node = stack.pop()
            component.append(node)
            for neighbour in adjacency[node]:
                if neighbour not in visited:
                    visited.add(neighbour)
                    stack.append(neighbour)
        partitions.append(sorted(component))

    remainder = [index for index in range(face_count) if index not in visited]
    if remainder:
        partitions.append(remainder)
    return partitions


def build_sub_partition(source_group, face_indices):
    face_indices = np.asarray(face_indices, dtype=np.int64)
    v1 = np.asarray(source_group["V_1"], dtype=np.float32)[face_indices]
    labels = np.asarray(source_group["labels"], dtype=np.int16)[face_indices]
    a1 = sparse_to_dense(source_group, "A_1")[np.ix_(face_indices, face_indices)]
    a2_full = sparse_to_dense(source_group, "A_2")
    a3_columns = sparse_to_dense(source_group, "A_3")[:, face_indices]
    facet_indices = np.flatnonzero(np.any(a3_columns != 0, axis=1))
    v2 = np.asarray(source_group["V_2"], dtype=np.float32)[facet_indices]
    a2 = a2_full[np.ix_(facet_indices, facet_indices)]
    a3 = a3_columns[facet_indices, :]

    surface_type = v1[:, -1:].copy() / (11.0 + EPSILON)
    v1 = np.concatenate([normalize_data(v1[:, :-1]), surface_type], axis=1)
    v2 = normalize_data(v2)

    return {
        "V_1": v1,
        "V_2": v2,
        "labels": labels,
        "A_1": dense_to_sparse(a1),
        "A_2": dense_to_sparse(a2),
        "A_3": dense_to_sparse(a3),
    }


def append_sparse_indices(parts, row_offset, column_offset):
    indices = parts["indices"].copy()
    if indices.size:
        indices[:, 0] += row_offset
        indices[:, 1] += column_offset
    return indices


def write_sparse(group, prefix, data):
    group.create_dataset(prefix + "_idx", data=data["indices"])
    group.create_dataset(prefix + "_values", data=data["values"])
    group.create_dataset(prefix + "_shape", data=data["shape"])


def write_sub_batch(destination, batch_index, partitions):
    face_offset = 0
    facet_offset = 0
    a1_indices = []
    a2_indices = []
    a3_indices = []
    for partition in partitions:
        a1_indices.append(append_sparse_indices(partition["A_1"], face_offset, face_offset))
        a2_indices.append(append_sparse_indices(partition["A_2"], facet_offset, facet_offset))
        a3_indices.append(append_sparse_indices(partition["A_3"], facet_offset, face_offset))
        face_offset += partition["V_1"].shape[0]
        facet_offset += partition["V_2"].shape[0]

    group = destination.create_group(str(batch_index))
    group.create_dataset("V_1", data=np.concatenate([item["V_1"] for item in partitions], axis=0))
    group.create_dataset("V_2", data=np.concatenate([item["V_2"] for item in partitions], axis=0))
    group.create_dataset("labels", data=np.concatenate([item["labels"] for item in partitions], axis=0))
    group.create_dataset("names", data=np.asarray([[item["model_name"]] for item in partitions], dtype="S"))
    group.create_dataset(
        "partition_face_counts",
        data=np.asarray([item["V_1"].shape[0] for item in partitions], dtype=np.int32),
    )
    sparse_parts = {
        "A_1": (
            a1_indices,
            [item["A_1"]["values"] for item in partitions],
            np.asarray([face_offset, face_offset], dtype=np.int32),
        ),
        "A_2": (
            a2_indices,
            [item["A_2"]["values"] for item in partitions],
            np.asarray([facet_offset, facet_offset], dtype=np.int32),
        ),
        "A_3": (
            a3_indices,
            [item["A_3"]["values"] for item in partitions],
            np.asarray([facet_offset, face_offset], dtype=np.int32),
        ),
    }
    for prefix, (indices, values, shape) in sparse_parts.items():
        write_sparse(
            group,
            prefix,
            {
                "indices": np.concatenate(indices, axis=0),
                "values": np.concatenate(values, axis=0),
                "shape": shape,
            },
        )


def generate_sub_batch_split(source_path, output_path, vertices_per_batch):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    if temp_path.exists():
        temp_path.unlink()

    subgraph_count = 0
    batch_count = 0
    face_count = 0
    pending = []
    pending_vertices = 0
    try:
        with h5py.File(str(source_path), "r") as source, h5py.File(str(temp_path), "w") as destination:
            for part_index, part_id in enumerate(source.keys()):
                group = source[part_id]
                partitions = partition_face_indices(
                    int(group["V_1"].shape[0]),
                    np.asarray(group["E_2_idx"], dtype=np.int64),
                )
                model_partitions = []
                model_vertices = 0
                for indices in partitions:
                    partition = build_sub_partition(group, indices)
                    partition["model_name"] = part_id
                    vertices = partition["V_1"].shape[0] + partition["V_2"].shape[0]
                    model_partitions.append(partition)
                    model_vertices += vertices
                    subgraph_count += 1
                    face_count += len(indices)
                if pending and pending_vertices + model_vertices > vertices_per_batch:
                    write_sub_batch(destination, batch_count, pending)
                    batch_count += 1
                    pending = []
                    pending_vertices = 0
                pending.extend(model_partitions)
                pending_vertices += model_vertices
                if pending_vertices >= vertices_per_batch:
                    write_sub_batch(destination, batch_count, pending)
                    batch_count += 1
                    pending = []
                    pending_vertices = 0
                if (part_index + 1) % 100 == 0:
                    print("Prepared Sub graphs for %d models in %s." % (part_index + 1, output_path.name), flush=True)
            if pending:
                write_sub_batch(destination, batch_count, pending)
                batch_count += 1
        os.replace(str(temp_path), str(output_path))
    except Exception:
        if temp_path.exists():
            temp_path.unlink()
        raise
    return {"subgraph_count": subgraph_count, "batch_count": batch_count, "face_count": face_count}


def generate_sub_batches(graph_paths, output_root, vertices_per_batch):
    sub_batch_dir = Path(output_root) / "sub_batches"
    sub_batch_dir.mkdir(parents=True, exist_ok=True)
    outputs = {}
    stats = {}
    for split in SPLIT_ORDER:
        output_path = sub_batch_dir / ("%s_sub_batches.h5" % split)
        print("Generating %s Sub batches." % split)
        split_stats = generate_sub_batch_split(
            graph_paths[split],
            output_path,
            vertices_per_batch=vertices_per_batch,
        )
        outputs[split] = str(output_path)
        stats[split] = split_stats
    save_json(sub_batch_dir / "sub_preprocess_summary.json", stats)
    return outputs, stats


def validate_sub_batch_completeness(batch_path, graph_path, split):
    with h5py.File(str(graph_path), "r") as graph_handle:
        graph_names = set(graph_handle.keys())
        expected_faces = sum(int(group["labels"].shape[0]) for group in graph_handle.values())

    names = []
    actual_faces = 0
    with h5py.File(str(batch_path), "r") as batch_handle:
        for key, group in batch_handle.items():
            if "names" not in group:
                raise RuntimeError("%s Sub batch %s is missing model names." % (split, key))
            names.extend(
                value.decode("utf-8") if isinstance(value, bytes) else str(value)
                for value in group["names"][()].reshape(-1)
            )
            actual_faces += int(group["labels"].shape[0])

    batch_name_set = set(names)
    missing = graph_names - batch_name_set
    extra = batch_name_set - graph_names
    if missing or extra or actual_faces != expected_faces:
        raise RuntimeError(
            "%s Sub batches are incomplete: missing models %d, extra models %d, "
            "expected faces %d, actual faces %d."
            % (split, len(missing), len(extra), expected_faces, actual_faces)
        )
    return {
        "models": len(graph_names),
        "faces": actual_faces,
        "subgraphs": len(names),
    }


def generate_batches(graph_paths, output_root, vertices_per_batch):
    from generate_batches import generate_h5_batch_file

    batch_dir = Path(output_root) / "batches"
    batch_dir.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for split in SPLIT_ORDER:
        output_path = batch_dir / ("%s_batches.h5" % split)
        temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
        if temp_path.exists():
            temp_path.unlink()
        random.seed(20260524)
        with h5py.File(str(graph_paths[split]), "r") as merged_graphs:
            graph_count = len(merged_graphs.keys())
        if graph_count == 0:
            print("Generating empty %s batches." % split)
            with h5py.File(str(temp_path), "w"):
                pass
            os.replace(str(temp_path), str(output_path))
            outputs[split] = str(output_path)
            continue
        print("Generating %s batches." % split)
        generate_h5_batch_file(
            graph_paths[split],
            str(temp_path),
            vertices_per_batch=vertices_per_batch,
        )
        os.replace(str(temp_path), str(output_path))
        outputs[split] = str(output_path)
    return outputs


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--output_root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--num_workers", type=int, default=DEFAULT_NUM_WORKERS)
    parser.add_argument("--vertices_per_batch", type=int, default=DEFAULT_VERTICES_PER_BATCH)
    parser.add_argument("--max_per_split", type=int, default=DEFAULT_MAX_PER_SPLIT)
    parser.add_argument("--overwrite_models", action="store_true")
    parser.add_argument("--graph_only", action="store_true")
    parser.add_argument(
        "--skip_sub_batches",
        action="store_true",
        help="Only generate normal Hierarchical CADNet batches; skip the Sub variant input files.",
    )
    parser.add_argument(
        "--allow_test_only_manifest",
        action="store_true",
        help="Allow a challenge/robustness-test manifest with train=0, val=0, and all models in test.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    rows = load_manifest(args.manifest, max_per_split=args.max_per_split)
    validate_manifest_identifiers(rows)
    part_ids = [row["part_id"] for row in rows]
    if len(part_ids) != len(set(part_ids)):
        raise RuntimeError("The split manifest contains duplicate part IDs; this would leak models across splits.")
    step_paths = [str(Path(row["step_path"]).resolve()) for row in rows]
    if len(step_paths) != len(set(step_paths)):
        raise RuntimeError("The split manifest contains duplicate STEP paths; this would leak models across splits.")
    if args.allow_test_only_manifest:
        split_counts = validate_test_only_split(rows)
    else:
        split_counts = (
            validate_split_ratios(rows)
            if not args.max_per_split
            else {split: sum(row["split"] == split for row in rows) for split in SPLIT_ORDER}
        )
    pythonocc_version = validate_runtime_dependencies()
    derived_outputs_removed = prepare_output_for_run(output_root, args.max_per_split)
    stale_graphs_removed = (
        reconcile_model_graphs(rows, output_root)
        if not args.max_per_split
        else 0
    )
    config = {
        "manifest": str(Path(args.manifest)),
        "output_root": str(output_root),
        "num_workers": args.num_workers,
        "vertices_per_batch": args.vertices_per_batch,
        "max_per_split": args.max_per_split,
        "overwrite_models": args.overwrite_models,
        "graph_only": args.graph_only,
        "skip_sub_batches": args.skip_sub_batches,
        "split_counts": split_counts,
        "pipeline_signature": PIPELINE_SIGNATURE,
        "stale_graphs_removed": stale_graphs_removed,
        "derived_outputs_removed": derived_outputs_removed,
        "pythonocc_version": pythonocc_version,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    save_json(output_root / "preprocess_config.json", config)
    print("Configuration:")
    print(json.dumps(config, indent=2, ensure_ascii=False))

    records = convert_models(rows, output_root, args.num_workers, args.overwrite_models)
    failures = [record for record in records if record["status"].startswith("failed")]
    if failures:
        print(
            "Conversion finished with %d failure(s). Fix them and run this script again."
            % len(failures)
        )
        return 1

    graph_paths = merge_all_splits(rows, output_root)
    merged_counts = {
        split: validate_merged_completeness(graph_paths[split], rows, split)
        for split in SPLIT_ORDER
    }
    summary = {
        "split_counts": split_counts,
        "merged_counts": merged_counts,
        "graph_paths": graph_paths,
        "batch_paths": {},
        "batch_counts": {},
        "pipeline_signature": PIPELINE_SIGNATURE,
        "stale_graphs_removed": stale_graphs_removed,
        "derived_outputs_removed": derived_outputs_removed,
        "pythonocc_version": pythonocc_version,
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if not args.graph_only:
        summary["batch_paths"] = generate_batches(
            graph_paths,
            output_root,
            args.vertices_per_batch,
        )
        summary["batch_counts"] = {
            split: validate_batch_completeness(summary["batch_paths"][split], rows, split)
            for split in SPLIT_ORDER
        }
        if not args.skip_sub_batches:
            sub_batch_paths, sub_batch_stats = generate_sub_batches(
                graph_paths,
                output_root,
                args.vertices_per_batch,
            )
            summary["sub_batch_paths"] = sub_batch_paths
            summary["sub_batch_stats"] = sub_batch_stats
            summary["sub_batch_counts"] = {
                split: validate_sub_batch_completeness(
                    sub_batch_paths[split],
                    graph_paths[split],
                    split,
                )
                for split in SPLIT_ORDER
            }
    save_json(output_root / "preprocess_summary.json", summary)
    print("Preprocessing completed successfully.")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


