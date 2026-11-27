from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import h5py
from OCC.Core.STEPControl import STEPControl_Reader
from OCC.Core.StepRepr import StepRepr_RepresentationItem
from OCC.Extend.TopologyUtils import TopologyExplorer


THIS_DIR = Path(__file__).resolve().parent
SMCAD_PRETREATMENT_DIR = THIS_DIR / "smcad"
if str(SMCAD_PRETREATMENT_DIR) not in sys.path:
    sys.path.insert(0, str(SMCAD_PRETREATMENT_DIR))

from get_information import get_brep_information  # noqa: E402
from write_h5_file import write_h5_file  # noqa: E402


DEFAULT_MODEL_ROOT = Path(str(Path(__file__).resolve().parents[2] / 'data' / 'SM_CAD_Model'))
DEFAULT_MANIFEST = DEFAULT_MODEL_ROOT / "split_records" / "split_manifest.csv"
DEFAULT_OUTPUT_ROOT = Path(
    str(Path(__file__).resolve().parents[2] / 'data' / 'sheetmetalnet_native')
)
DEFAULT_LOCAL_DATA_ROOT = Path("data")
OLD_DATA_ROOT_PREFIXES = ()
STEP_SUFFIXES = {".step", ".stp"}
SPLIT_ALIASES = {"train": "train", "validate": "validate", "val": "validate", "test": "test"}


def normalise_split_name(split: str) -> str:
    split_key = str(split).strip().lower()
    if split_key not in SPLIT_ALIASES:
        raise ValueError(f"Unknown split: {split}")
    return SPLIT_ALIASES[split_key]


def natural_sort_key(path: Path):
    stem = path.stem
    if stem.isdigit():
        return (0, int(stem), stem.lower())
    return (1, stem.lower())


def relocate_step_path(step_path: str, local_data_root: Path = DEFAULT_LOCAL_DATA_ROOT) -> Path:
    candidate = Path(step_path)
    if candidate.exists():
        return candidate

    normalized = step_path.replace("/", "\\")
    for prefix in OLD_DATA_ROOT_PREFIXES:
        if normalized.lower().startswith(prefix.lower()):
            relative = normalized[len(prefix):].lstrip("\\")
            return local_data_root / relative
    return candidate


def read_manifest(manifest_path: Path) -> dict[str, list[dict[str, str]]]:
    splits = {"train": [], "validate": [], "test": []}
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            split = normalise_split_name(row.get("split", ""))
            part_id = row.get("part_id") or row.get("model_id") or row.get("id")
            step_path = row.get("step_path") or row.get("path") or row.get("file_path")
            if not part_id or not step_path:
                raise ValueError(f"Manifest row lacks part_id or step_path: {row}")
            splits[split].append({"part_id": str(part_id), "step_path": step_path})
    validate_split_rows(splits, source=str(manifest_path))
    return splits


def scan_split_folders(input_root: Path) -> dict[str, list[dict[str, str]]]:
    splits = {"train": [], "validate": [], "test": []}
    for split in splits:
        split_dir = input_root / split
        if not split_dir.exists():
            raise FileNotFoundError(f"Missing split folder: {split_dir}")
        step_paths = sorted(
            (
                path
                for path in split_dir.rglob("*")
                if path.is_file() and path.suffix.lower() in STEP_SUFFIXES
            ),
            key=natural_sort_key,
        )
        splits[split] = [
            {"part_id": path.stem, "step_path": str(path)}
            for path in step_paths
        ]
    validate_split_rows(splits, source=str(input_root))
    return splits


def validate_split_rows(splits: dict[str, list[dict[str, str]]], source: str) -> None:
    for split, rows in splits.items():
        seen = set()
        duplicates = []
        for row in rows:
            part_id = str(row["part_id"])
            if part_id in seen:
                duplicates.append(part_id)
            seen.add(part_id)
        if duplicates:
            raise RuntimeError(
                f"Duplicate part_id values in {split} split from {source}: {sorted(set(duplicates))[:10]}"
            )


def load_split_rows(input_root: Path, manifest_path: Path | None, prefer_manifest: bool) -> tuple[dict, dict]:
    input_root = Path(input_root)
    if manifest_path is None:
        candidate_manifest = input_root / "split_records" / "split_manifest.csv"
    else:
        candidate_manifest = Path(manifest_path)
        if prefer_manifest and not candidate_manifest.exists():
            raise FileNotFoundError(f"Manifest file not found: {candidate_manifest}")

    if prefer_manifest and candidate_manifest.exists():
        splits = read_manifest(candidate_manifest)
        source = {"mode": "manifest", "path": str(candidate_manifest)}
    else:
        splits = scan_split_folders(input_root)
        source = {"mode": "split_folders", "path": str(input_root)}
    return splits, source


def check_face_in_map(topo: TopologyExplorer, face_label: dict) -> bool:
    return any(face not in face_label for face in topo.faces())


def _parse_label(label_text: str) -> int:
    try:
        return int(label_text)
    except ValueError:
        return int(float(label_text))


def read_step_with_labels(step_path: Path):
    if not step_path.exists():
        raise FileNotFoundError(f"STEP file not found: {step_path}")

    reader = STEPControl_Reader()
    status = reader.ReadFile(str(step_path))
    if status != 1:
        raise RuntimeError(f"Cannot read STEP file: {step_path}")
    reader.TransferRoots()
    shape = reader.OneShape()
    transfer_reader = reader.WS().TransferReader()

    label_map = {}
    topo = TopologyExplorer(shape)
    for face in topo.faces():
        item = transfer_reader.EntityFromShapeResult(face, 1)
        if item is None:
            continue
        item = StepRepr_RepresentationItem.DownCast(item)
        name = item.Name().ToCString()
        if name:
            label_map[face] = _parse_label(name)
    return shape, topo, label_map


def convert_step_to_native_h5(h5_path: Path, part_id: str, step_path: Path) -> None:
    shape, topo, label_map = read_step_with_labels(step_path)
    if check_face_in_map(topo, label_map):
        raise RuntimeError(f"At least one face has no label in STEP file: {step_path}")
    work_faces, work_edges, _ = get_brep_information(shape, label_map)
    write_h5_file(str(h5_path), str(part_id), work_faces, work_edges)


def choose_worker_count(num_workers: int) -> int:
    if num_workers > 0:
        return int(num_workers)
    cpu_count = os.cpu_count() or 1
    return max(1, min(16, cpu_count - 2))


def _convert_part_to_temp_h5(task: dict) -> dict:
    temp_h5_path = Path(task["temp_h5_path"])
    try:
        temp_h5_path.parent.mkdir(parents=True, exist_ok=True)
        if temp_h5_path.exists():
            temp_h5_path.unlink()
        step_path = relocate_step_path(task["step_path"])
        convert_step_to_native_h5(temp_h5_path, task["part_id"], step_path)
        return {
            "ok": True,
            "part_id": task["part_id"],
            "step_path": str(step_path),
            "temp_h5_path": str(temp_h5_path),
            "index": int(task["index"]),
        }
    except Exception as exc:
        temp_h5_path.unlink(missing_ok=True)
        return {
            "ok": False,
            "part_id": task["part_id"],
            "step_path": str(task["step_path"]),
            "error": repr(exc),
            "index": int(task["index"]),
        }


def copy_single_group(source_h5_path: Path, target_h5, part_id: str) -> None:
    with h5py.File(source_h5_path, "r") as source_h5:
        if str(part_id) not in source_h5:
            raise KeyError(f"Temporary H5 lacks expected group {part_id}: {source_h5_path}")
        if str(part_id) in target_h5:
            del target_h5[str(part_id)]
        source_h5.copy(source_h5[str(part_id)], target_h5, name=str(part_id))


def convert_split(
    split_name: str,
    rows: list[dict[str, str]],
    output_root: Path,
    overwrite: bool,
    max_parts: int,
    num_workers: int = 1,
) -> dict:
    output_root.mkdir(parents=True, exist_ok=True)
    h5_name = "validate.h5" if split_name == "validate" else f"{split_name}.h5"
    h5_path = output_root / h5_name
    if h5_path.exists():
        if overwrite:
            h5_path.unlink()
        else:
            raise FileExistsError(f"Output H5 already exists: {h5_path}. Use --overwrite.")

    failures = []
    converted = 0
    selected_rows = rows[:max_parts] if max_parts else rows

    if num_workers <= 1 or len(selected_rows) <= 1:
        for index, row in enumerate(selected_rows, start=1):
            part_id = row["part_id"]
            step_path = relocate_step_path(row["step_path"])
            try:
                convert_step_to_native_h5(h5_path, part_id, step_path)
                converted += 1
            except Exception as exc:
                failures.append({"part_id": part_id, "step_path": str(step_path), "error": repr(exc)})
            if index == 1 or index % 100 == 0 or index == len(selected_rows):
                print(
                    f"[{split_name}] processed {index}/{len(selected_rows)}, "
                    f"converted={converted}, failures={len(failures)}",
                    flush=True,
                )
    else:
        temp_root = output_root / "_tmp_parallel_preprocess" / split_name
        if temp_root.exists():
            shutil.rmtree(temp_root)
        temp_root.mkdir(parents=True, exist_ok=True)
        tasks = [
            {
                "index": index,
                "part_id": row["part_id"],
                "step_path": row["step_path"],
                "temp_h5_path": str(temp_root / f"{index:08d}.h5"),
            }
            for index, row in enumerate(selected_rows, start=1)
        ]

        completed = 0
        try:
            with h5py.File(h5_path, "a") as target_h5:
                with ProcessPoolExecutor(max_workers=num_workers) as executor:
                    futures = [executor.submit(_convert_part_to_temp_h5, task) for task in tasks]
                    for future in as_completed(futures):
                        result = future.result()
                        completed += 1
                        if result.get("ok"):
                            temp_h5_path = Path(result["temp_h5_path"])
                            try:
                                copy_single_group(temp_h5_path, target_h5, result["part_id"])
                                converted += 1
                            except Exception as exc:
                                failures.append(
                                    {
                                        "part_id": result["part_id"],
                                        "step_path": result["step_path"],
                                        "error": "merge:" + repr(exc),
                                    }
                                )
                            finally:
                                temp_h5_path.unlink(missing_ok=True)
                        else:
                            failures.append(
                                {
                                    "part_id": result["part_id"],
                                    "step_path": result["step_path"],
                                    "error": result["error"],
                                }
                            )

                        if completed == 1 or completed % 100 == 0 or completed == len(selected_rows):
                            print(
                                f"[{split_name}] processed {completed}/{len(selected_rows)}, "
                                f"converted={converted}, failures={len(failures)}, workers={num_workers}",
                                flush=True,
                            )
        finally:
            if temp_root.exists():
                shutil.rmtree(temp_root, ignore_errors=True)
            temp_parent = output_root / "_tmp_parallel_preprocess"
            try:
                temp_parent.rmdir()
            except OSError:
                pass

    return {
        "split": split_name,
        "h5_path": str(h5_path),
        "requested": len(rows),
        "selected": len(selected_rows),
        "converted": converted,
        "failures": failures,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate SheetMetalNet-native SMCAD H5 files from labelled STEP files. "
            "By default it reads data/SM_CAD_Model/train|validate|test."
        )
    )
    parser.add_argument(
        "--input_root",
        type=Path,
        default=DEFAULT_MODEL_ROOT,
        help="Root containing train/validate/test STEP folders and optionally split_records/split_manifest.csv.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional split_manifest.csv. If omitted, input_root/split_records/split_manifest.csv is used when present.",
    )
    parser.add_argument(
        "--scan_split_folders",
        action="store_true",
        help="Ignore manifest files and scan input_root/train, input_root/validate, input_root/test directly.",
    )
    parser.add_argument("--output_root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--splits", nargs="+", default=["train", "validate", "test"])
    parser.add_argument("--max_per_split", type=int, default=0, help="Debug option; 0 converts all parts.")
    parser.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="Parallel STEP conversion workers. 0 selects a conservative automatic worker count; 1 disables multiprocessing.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest_splits, split_source = load_split_rows(
        input_root=args.input_root,
        manifest_path=args.manifest,
        prefer_manifest=not args.scan_split_folders,
    )
    print(
        "Loaded SheetMetalNet source splits from {mode}: {path}".format(**split_source),
        flush=True,
    )
    num_workers = choose_worker_count(args.num_workers)
    print(f"SheetMetalNet native preprocessing workers: {num_workers}", flush=True)
    summaries = []
    for split in args.splits:
        split_key = normalise_split_name(split)
        if split_key not in manifest_splits:
            raise ValueError(f"Unknown split: {split}")
        summaries.append(
            convert_split(
                split_name=split_key,
                rows=manifest_splits[split_key],
                output_root=args.output_root,
                overwrite=args.overwrite,
                max_parts=args.max_per_split,
                num_workers=num_workers,
            )
        )

    summary_path = args.output_root / "sheetmetalnet_native_preprocess_summary.json"
    summary = {
        "input_root": str(args.input_root),
        "split_source": split_source,
        "output_root": str(args.output_root),
        "num_workers": num_workers,
        "summaries": summaries,
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved summary: {summary_path}", flush=True)


if __name__ == "__main__":
    main()


