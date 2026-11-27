import csv
import hashlib
import json
import os
import random
import time
import uuid
from pathlib import Path

import h5py
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score


EPOCH_FIELDS = [
    "epoch",
    "train_loss",
    "train_predict_loss",
    "train_consistency_loss",
    "train_overall_accuracy",
    "train_mean_class_accuracy",
    "train_f1_score",
    "train_online_loss",
    "train_online_overall_accuracy",
    "train_online_mean_class_accuracy",
    "train_online_f1_score",
    "train_eval_loss",
    "train_eval_predict_loss",
    "train_eval_overall_accuracy",
    "train_eval_mean_class_accuracy",
    "train_eval_f1_score",
    "val_loss",
    "val_predict_loss",
    "val_consistency_loss",
    "val_overall_accuracy",
    "val_mean_class_accuracy",
    "val_f1_score",
    "train_optimizer_steps",
    "train_time_sec",
    "train_eval_time_sec",
    "val_time_sec",
    "epoch_time_sec",
]


def configure_windows_dll_paths():
    prefix = Path(os.environ.get("CONDA_PREFIX", Path(os.sys.executable).parent))
    paths = [prefix, prefix / "Library" / "bin", prefix / "Scripts"]
    os.environ["PATH"] = os.pathsep.join([str(path) for path in paths]) + os.pathsep + os.environ.get("PATH", "")
    if hasattr(os, "add_dll_directory"):
        for path in paths:
            if path.exists():
                try:
                    os.add_dll_directory(str(path))
                except OSError:
                    pass


def seed_everything(seed, tf_module=None):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if tf_module is not None:
        tf_module.random.set_seed(seed)


def collect_metrics(labels, predictions, loss, num_classes):
    labels = np.asarray(labels, dtype=np.int64)
    predictions = np.asarray(predictions, dtype=np.int64)
    matrix = confusion_matrix(labels, predictions, labels=list(range(num_classes)))
    class_totals = matrix.sum(axis=1)
    class_correct = np.diag(matrix)
    valid = class_totals > 0
    class_accuracy = np.zeros(num_classes, dtype=np.float64)
    class_accuracy[valid] = class_correct[valid] / class_totals[valid]
    return {
        "loss": float(loss),
        "overall_accuracy": float(np.mean(labels == predictions)) if labels.size else 0.0,
        "mean_class_accuracy": float(class_accuracy[valid].mean()) if np.any(valid) else 0.0,
        "f1_score": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "confusion_matrix": matrix.tolist(),
        "per_class_accuracy": class_accuracy.tolist(),
        "sample_count": int(labels.size),
    }


def _unique_temp_path(path):
    return path.with_name("%s.%s.tmp" % (path.name, uuid.uuid4().hex))


def _replace_with_retry(temp, path, attempts=20, delay_sec=0.05):
    for attempt in range(attempts):
        try:
            os.replace(str(temp), str(path))
            return
        except PermissionError:
            if attempt + 1 == attempts:
                raise
            time.sleep(delay_sec)


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = _unique_temp_path(path)
    try:
        with temp.open("w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, ensure_ascii=False)
        _replace_with_retry(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def load_history(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_epoch_metrics_csv(path, history):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = _unique_temp_path(path)
    try:
        with temp.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=EPOCH_FIELDS)
            writer.writeheader()
            for row in history:
                writer.writerow({field: row.get(field) for field in EPOCH_FIELDS})
        _replace_with_retry(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def compute_dataset_signature(paths):
    records = []
    for split, path in sorted(paths.items()):
        path = Path(path)
        stat = path.stat()
        records.append((split, str(path.resolve()), stat.st_size, stat.st_mtime_ns))
    payload = json.dumps(records, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def validate_normal_batch_completeness(data_root):
    data_root = Path(data_root)
    stats = {}
    for split in ("train", "val", "test"):
        graph_path = data_root / "merged_graphs" / ("%s_graphs.h5" % split)
        batch_path = data_root / "batches" / ("%s_batches.h5" % split)
        with h5py.File(str(graph_path), "r") as handle:
            graph_names = set(handle.keys())
        batch_names = []
        with h5py.File(str(batch_path), "r") as handle:
            for group in handle.values():
                batch_names.extend(
                    value.decode("utf-8") if isinstance(value, bytes) else str(value)
                    for value in group["names"][()].reshape(-1)
                )

        batch_name_set = set(batch_names)
        missing = graph_names - batch_name_set
        extra = batch_name_set - graph_names
        duplicate_count = len(batch_names) - len(batch_name_set)
        if missing or extra or duplicate_count:
            raise RuntimeError(
                "%s batches are incomplete: missing %d, extra %d, duplicate %d. "
                "Regenerate batches with preprocess_sheet_metal_10k.py before training."
                % (split, len(missing), len(extra), duplicate_count)
            )
        stats[split] = len(graph_names)
    return stats


def validate_sub_batch_completeness(data_root):
    data_root = Path(data_root)
    stats = {}
    for split in ("train", "val", "test"):
        graph_path = data_root / "merged_graphs" / ("%s_graphs.h5" % split)
        batch_path = data_root / "sub_batches" / ("%s_sub_batches.h5" % split)
        with h5py.File(str(graph_path), "r") as handle:
            graph_names = set(handle.keys())
            expected_faces = sum(int(group["labels"].shape[0]) for group in handle.values())

        batch_names = []
        actual_faces = 0
        with h5py.File(str(batch_path), "r") as handle:
            for key, group in handle.items():
                if "names" not in group:
                    raise RuntimeError("%s Sub batch %s is missing model names." % (split, key))
                batch_names.extend(
                    value.decode("utf-8") if isinstance(value, bytes) else str(value)
                    for value in group["names"][()].reshape(-1)
                )
                actual_faces += int(group["labels"].shape[0])

        batch_name_set = set(batch_names)
        missing = graph_names - batch_name_set
        extra = batch_name_set - graph_names
        if missing or extra or actual_faces != expected_faces:
            raise RuntimeError(
                "%s Sub batches are incomplete: missing models %d, extra models %d, "
                "expected faces %d, actual faces %d. Regenerate Sub batches."
                % (split, len(missing), len(extra), expected_faces, actual_faces)
            )
        stats[split] = {
            "models": len(graph_names),
            "faces": actual_faces,
            "subgraphs": len(batch_names),
        }
    return stats


def batch_file_has_model_names(path):
    path = Path(path)
    if not path.exists():
        return False
    with h5py.File(str(path), "r") as handle:
        keys = list(handle.keys())
        return bool(keys) and all("names" in handle[key] for key in keys)


def build_comparison_run_name(variant, seed, models_per_update, learning_rate):
    return "hierarchical_cadnet_%s_bs%d_lr%.0e_seed%d" % (
        variant,
        models_per_update,
        learning_rate,
        seed,
    )


