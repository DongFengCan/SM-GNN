from __future__ import print_function

import argparse
import contextlib
import csv
import gc
import json
import os
import signal
import sys
import time
import types
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


def configure_conda_dll_search_path():
    if os.name != "nt":
        return
    library_bin = Path(sys.prefix) / "Library" / "bin"
    if library_bin.is_dir():
        os.environ["PATH"] = str(library_bin) + os.pathsep + os.environ.get("PATH", "")


configure_conda_dll_search_path()

os.environ.setdefault("DGLBACKEND", "pytorch")
os.environ["PYTHONWARNINGS"] = "ignore::DeprecationWarning,ignore::FutureWarning"
warnings.simplefilter("ignore", DeprecationWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.simplefilter("ignore", FutureWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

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

import dgl
import numpy as np
import torch
from OCC.Core.IFSelect import IFSelect_RetDone
from OCC.Core.STEPControl import STEPControl_Reader
from OCC.Core.StepRepr import StepRepr_RepresentationItem
from OCC.Extend.TopologyUtils import TopologyExplorer
from occwl.graph import face_adjacency
from occwl.io import load_step
from occwl.uvgrid import ugrid, uvgrid


SPLIT_TO_FOLDER = {
    "train": "train",
    "validate": "val",
    "val": "val",
    "test": "test",
}


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_manifest(manifest_path, max_per_split=0):
    manifest_path = Path(manifest_path)
    if manifest_path.suffix.lower() == ".json":
        with open(manifest_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        source_rows = data if isinstance(data, list) else data.get("samples", [])
    else:
        with open(manifest_path, "r", encoding="utf-8") as f:
            source_rows = list(csv.DictReader(f))

    rows = []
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
    chunk_size = len(items) if not chunk_size or chunk_size <= 0 else int(chunk_size)
    chunk_size = max(1, chunk_size)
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


def refuse_partial_run_in_populated_output(graphs_root, max_per_split):
    if not max_per_split:
        return
    existing = any(
        any((Path(graphs_root) / split).glob("*.bin"))
        for split in ("train", "val", "test")
    )
    if existing:
        raise RuntimeError("A partial --max_per_split run must use a separate output_root.")


def extract_face_labels(step_path):
    reader = STEPControl_Reader()
    status = reader.ReadFile(str(step_path))
    if status != IFSelect_RetDone:
        raise ValueError(f"Unable to read STEP file: {step_path}")

    reader.TransferRoots()
    shape = reader.OneShape()
    transfer_reader = reader.WS().TransferReader()
    topo = TopologyExplorer(shape)

    labels = []
    for face in topo.faces():
        item = transfer_reader.EntityFromShapeResult(face, 1)
        if item is None:
            raise ValueError(f"Face label entity missing in {step_path}")
        item = StepRepr_RepresentationItem.DownCast(item)
        face_name = item.Name().ToCString()
        if not face_name:
            raise ValueError(f"Empty face label in {step_path}")
        labels.append(np.int64(face_name))
    return np.asarray(labels, dtype=np.int64)


def build_uvnet_graph(step_path, curve_samples, surface_u_samples, surface_v_samples):
    labels = extract_face_labels(step_path)
    solid = load_step(step_path)[0]
    nx_graph = face_adjacency(solid)

    face_features = []
    for face_index in nx_graph.nodes:
        face = nx_graph.nodes[face_index]["face"]
        points = uvgrid(face, method="point", num_u=surface_u_samples, num_v=surface_v_samples)
        normals = uvgrid(face, method="normal", num_u=surface_u_samples, num_v=surface_v_samples)
        visibility_status = uvgrid(
            face,
            method="visibility_status",
            num_u=surface_u_samples,
            num_v=surface_v_samples,
        )
        mask = np.logical_or(visibility_status == 0, visibility_status == 2)
        face_features.append(np.concatenate((points, normals, mask), axis=-1))
    face_features = np.asarray(face_features, dtype=np.float32)

    edges = list(nx_graph.edges)
    edge_features = []
    for edge_index in edges:
        edge = nx_graph.edges[edge_index]["edge"]
        if edge.has_curve():
            points = ugrid(edge, method="point", num_u=curve_samples)
            tangents = ugrid(edge, method="tangent", num_u=curve_samples)
            edge_features.append(np.concatenate((points, tangents), axis=-1))
        else:
            edge_features.append(np.zeros((curve_samples, 6), dtype=np.float32))
    edge_features = np.asarray(edge_features, dtype=np.float32)

    if labels.shape[0] != face_features.shape[0]:
        raise ValueError(
            f"Face label count {labels.shape[0]} != UV-Net graph node count {face_features.shape[0]} for {step_path}"
        )

    src = [edge[0] for edge in edges]
    dst = [edge[1] for edge in edges]
    graph = dgl.graph((src, dst), num_nodes=len(nx_graph.nodes))
    graph.ndata["x"] = torch.from_numpy(face_features)
    graph.ndata["y"] = torch.from_numpy(labels)
    graph.edata["x"] = torch.from_numpy(edge_features)
    return graph


def graph_output_is_current(output_path, step_path, curve_samples, surface_u_samples, surface_v_samples):
    output_path = Path(output_path)
    step_path = Path(step_path)
    if not output_path.exists() or not step_path.exists():
        return False
    if output_path.stat().st_mtime_ns < step_path.stat().st_mtime_ns:
        return False
    try:
        graphs, _ = dgl.data.utils.load_graphs(str(output_path))
        if len(graphs) != 1:
            return False
        graph = graphs[0]
        return (
            graph.num_nodes() > 0
            and graph.num_edges() > 0
            and "x" in graph.ndata
            and "y" in graph.ndata
            and "x" in graph.edata
            and int(graph.ndata["y"].numel()) == int(graph.num_nodes())
            and int(graph.edata["x"].shape[0]) == int(graph.num_edges())
            and tuple(graph.ndata["x"].shape[1:]) == (surface_u_samples, surface_v_samples, 7)
            and tuple(graph.edata["x"].shape[1:]) == (curve_samples, 6)
        )
    except Exception:
        return False


def process_one_step(task):
    os.environ["PYTHONWARNINGS"] = "ignore::DeprecationWarning,ignore::FutureWarning"
    warnings.simplefilter("ignore", DeprecationWarning)
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.simplefilter("ignore", FutureWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    row, output_root, curve_samples, surface_u_samples, surface_v_samples, overwrite = task
    step_path = Path(row["step_path"])
    split_dir = Path(output_root) / "graphs" / row["split"]
    split_dir.mkdir(parents=True, exist_ok=True)
    output_path = split_dir / f"{step_path.stem}.bin"

    if not overwrite and graph_output_is_current(
        output_path,
        step_path,
        curve_samples,
        surface_u_samples,
        surface_v_samples,
    ):
        return {**row, "status": "skipped_existing", "graph_path": str(output_path), "error": ""}

    try:
        with open(os.devnull, "w") as devnull:
            with contextlib.redirect_stderr(devnull):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", DeprecationWarning)
                    warnings.simplefilter("ignore", FutureWarning)
                    graph = build_uvnet_graph(step_path, curve_samples, surface_u_samples, surface_v_samples)
        if graph.num_edges() == 0:
            raise ValueError("UV-Net graph has no face-adjacency edges.")
        num_faces = int(graph.num_nodes())
        num_edges = int(graph.num_edges())
        dgl.data.utils.save_graphs(str(output_path), [graph])
        del graph
        gc.collect()
        return {
            **row,
            "status": "ok",
            "graph_path": str(output_path),
            "num_faces": num_faces,
            "num_edges": num_edges,
            "error": "",
        }
    except Exception as exc:
        gc.collect()
        if output_path.exists():
            try:
                output_path.unlink()
            except OSError:
                pass
        return {
            **row,
            "status": "failed_exception",
            "graph_path": str(output_path),
            "num_faces": "",
            "num_edges": "",
            "error": repr(exc),
        }


def write_csv(path, rows, fieldnames):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})


def initializer():
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def retry_failures_serial(processed_rows, tasks, progress_interval_sec):
    failures = [row for row in processed_rows if row["status"] not in {"ok", "skipped_existing"}]
    if not failures:
        return processed_rows

    task_by_index = {int(task[0]["sample_index"]): task for task in tasks}
    failed_indices = {int(row["sample_index"]) for row in failures}
    retained_rows = [row for row in processed_rows if int(row["sample_index"]) not in failed_indices]
    retry_results = []
    retry_start = time.time()
    last_progress_time = retry_start

    print(
        f"Retrying {len(failures)} failed UV-Net conversions serially to reduce OCC memory pressure.",
        flush=True,
    )
    for retry_index, failed_row in enumerate(failures, start=1):
        sample_index = int(failed_row["sample_index"])
        task = task_by_index.get(sample_index)
        if task is None:
            retry_result = {
                **failed_row,
                "status": "failed_missing_retry_task",
                "error": "Original task not found for serial retry.",
            }
        else:
            row, output_root, curve_samples, surface_u_samples, surface_v_samples, _overwrite = task
            retry_task = (
                row,
                output_root,
                curve_samples,
                surface_u_samples,
                surface_v_samples,
                True,
            )
            retry_result = process_one_step(retry_task)
        retry_results.append(retry_result)
        gc.collect()

        now = time.time()
        if (
            retry_index == len(failures)
            or now - last_progress_time >= progress_interval_sec
            or retry_index % 5 == 0
        ):
            print_progress(
                "UV-Net serial retry",
                retry_index,
                len(failures),
                retry_start,
                summarize_status_counts(retry_results),
            )
            last_progress_time = now

    return retained_rows + retry_results


def prune_unlisted_graphs(graphs_root, rows):
    allowed = {
        split: {row["stem"] for row in rows if row["split"] == split}
        for split in ("train", "val", "test")
    }
    removed = 0
    for split, stems in allowed.items():
        for path in (Path(graphs_root) / split).glob("*.bin"):
            if path.stem not in stems:
                path.unlink()
                removed += 1
    return removed


def main():
    parser = argparse.ArgumentParser("Convert split STEP files to native UV-Net DGL graph BIN files")
    parser.add_argument(
        "--manifest",
        default=str(Path(__file__).resolve().parents[2] / 'data' / 'split_records' / 'split_manifest.csv'),
    )
    parser.add_argument(
        "--output_root",
        default=str(Path(__file__).resolve().parents[2] / 'data' / 'uvnet_step_native'),
    )
    parser.add_argument("--curve_samples", type=int, default=10)
    parser.add_argument("--surface_u_samples", type=int, default=10)
    parser.add_argument("--surface_v_samples", type=int, default=10)
    parser.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="Number of CPU worker processes. Use 0 to auto-select from CPU cores.",
    )
    parser.add_argument(
        "--task_batch_size",
        type=int,
        default=256,
        help="Number of STEP files submitted to the process pool at once. Use 0 to submit all.",
    )
    parser.add_argument(
        "--progress_interval_sec",
        type=float,
        default=30.0,
        help="Minimum seconds between progress prints.",
    )
    parser.add_argument("--max_per_split", type=int, default=0)
    parser.add_argument("--overwrite_graphs", action="store_true")
    parser.add_argument(
        "--disable_serial_retry",
        action="store_true",
        help="Disable the final single-process retry pass for failed STEP files.",
    )
    args = parser.parse_args()
    worker_count = choose_worker_count(args.num_workers)

    output_root = Path(args.output_root)
    logs_dir = output_root / "preprocess_logs"
    graphs_root = output_root / "graphs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    for folder in ["train", "val", "test"]:
        (graphs_root / folder).mkdir(parents=True, exist_ok=True)

    rows = load_manifest(args.manifest, max_per_split=args.max_per_split)
    validate_manifest(rows, require_full_split=not args.max_per_split)
    refuse_partial_run_in_populated_output(graphs_root, args.max_per_split)
    removed = prune_unlisted_graphs(graphs_root, rows) if not args.max_per_split else 0
    if removed:
        print(f"Removed {removed} stale UV-Net graph files not listed in the current manifest.")
    tasks = [
        (
            row,
            str(output_root),
            args.curve_samples,
            args.surface_u_samples,
            args.surface_v_samples,
            args.overwrite_graphs,
        )
        for row in rows
    ]

    print(f"Loaded {len(rows)} STEP records from {args.manifest}")
    print(f"UV-Net graph output directory: {graphs_root}")
    print(f"Workers: {worker_count}")
    print(f"Task batch size: {args.task_batch_size}")

    processed_rows = []
    start = time.time()
    done_count = 0
    total_count = len(tasks)
    last_progress_time = start
    if worker_count > 1:
        task_batches = list(iter_chunks(tasks, args.task_batch_size))
        batch_total = len(task_batches)
        with ProcessPoolExecutor(max_workers=worker_count, initializer=initializer) as executor:
            for batch_index, task_batch in enumerate(task_batches, start=1):
                future_to_task = {executor.submit(process_one_step, task): task for task in task_batch}
                for future in as_completed(future_to_task):
                    task = future_to_task[future]
                    try:
                        result = future.result()
                    except Exception as exc:
                        row = task[0]
                        result = {
                            **row,
                            "status": "failed_worker_exception",
                            "graph_path": str(Path(args.output_root) / "graphs" / row["split"] / f"{row['stem']}.bin"),
                            "num_faces": "",
                            "num_edges": "",
                            "error": repr(exc),
                        }
                    processed_rows.append(result)
                    done_count += 1
                    now = time.time()
                    if (
                        done_count == total_count
                        or now - last_progress_time >= args.progress_interval_sec
                        or done_count % 20 == 0
                    ):
                        print_progress(
                            "UV-Net preprocessing",
                            done_count,
                            total_count,
                            start,
                            summarize_status_counts(processed_rows),
                            batch_index=batch_index,
                            batch_total=batch_total,
                        )
                        last_progress_time = now
                print_progress(
                    "UV-Net preprocessing batch complete",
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
                    "UV-Net preprocessing",
                    done_count,
                    total_count,
                    start,
                    summarize_status_counts(processed_rows),
                )
                last_progress_time = now

    if not args.disable_serial_retry:
        processed_rows = retry_failures_serial(
            processed_rows,
            tasks,
            args.progress_interval_sec,
        )

    processed_rows.sort(key=lambda item: item["sample_index"])
    failures = [row for row in processed_rows if row["status"] not in {"ok", "skipped_existing"}]
    status_counts = {}
    split_counts = {"train": 0, "val": 0, "test": 0}
    for row in processed_rows:
        status_counts[row["status"]] = status_counts.get(row["status"], 0) + 1
        if row["status"] in {"ok", "skipped_existing"} and Path(row["graph_path"]).exists():
            split_counts[row["split"]] += 1

    write_csv(
        logs_dir / "preprocess_records.csv",
        processed_rows,
        [
            "sample_index",
            "part_id",
            "split",
            "stem",
            "step_path",
            "graph_path",
            "num_faces",
            "num_edges",
            "status",
            "error",
        ],
    )
    write_csv(
        logs_dir / "preprocess_failures.csv",
        failures,
        [
            "sample_index",
            "part_id",
            "split",
            "stem",
            "step_path",
            "graph_path",
            "num_faces",
            "num_edges",
            "status",
            "error",
        ],
    )

    manifest = {
        "source_manifest": str(args.manifest),
        "output_root": str(output_root),
        "graphs_root": str(graphs_root),
        "curve_samples": args.curve_samples,
        "surface_u_samples": args.surface_u_samples,
        "surface_v_samples": args.surface_v_samples,
        "num_workers": worker_count,
        "task_batch_size": args.task_batch_size,
        "max_per_split": args.max_per_split,
        "overwrite_graphs": args.overwrite_graphs,
        "serial_retry_enabled": not args.disable_serial_retry,
        "status_counts": status_counts,
        "split_counts": split_counts,
        "split_stems": {
            split: sorted(row["stem"] for row in rows if row["split"] == split)
            for split in ("train", "val", "test")
        },
        "elapsed_sec": time.time() - start,
    }
    save_json(output_root / "uvnet_dataset_manifest.json", manifest)
    save_json(logs_dir / "preprocess_status.json", manifest)

    print(f"Processed split counts: {split_counts}")
    print(f"Status counts: {status_counts}")
    expected_split_counts = {
        split: sum(1 for row in rows if row["split"] == split)
        for split in ("train", "val", "test")
    }
    if failures or split_counts != expected_split_counts:
        raise RuntimeError(
            f"UV-Net preprocessing is incomplete: failures={len(failures)}, "
            f"expected={expected_split_counts}, actual={split_counts}. See {logs_dir}."
        )
    print(f"Preprocessing completed. Logs written to {logs_dir}")


if __name__ == "__main__":
    main()


