from __future__ import division
from __future__ import print_function

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import confusion_matrix, f1_score
from torch.utils.data import DataLoader
from torch_geometric.data import Batch, Data

from models import Classifier, SMNetEncoder


EPSILON = 1e-6
NATIVE_FACE_FEATURE_DIM = 7
NATIVE_EDGE_FEATURE_DIM = 3
NATIVE_H5_FIELDS = ("V_1", "A_1_idx", "V_2", "labels")
NATIVE_EDGE_FEATURE_ORDER = ("convexity", "curve_length", "edge_type")


def normalize_data(data):
    data = np.asarray(data, dtype=np.float32)
    data_max = np.max(data, axis=0)
    data_min = np.min(data, axis=0)
    return (data - data_min) / (data_max - data_min + EPSILON)


def normalize_surface_labels(data, num_surface_types=11):
    return np.asarray(data, dtype=np.float32) / (num_surface_types + EPSILON)


def normalize_curve_labels(data, num_curve_types=9):
    return np.asarray(data, dtype=np.float32) / (num_curve_types + EPSILON)


def normalize_edge_convexity(data, num_edge_convex=3):
    return np.asarray(data, dtype=np.float32) / (num_edge_convex + EPSILON)


def prepare_native_sheetmetalnet_features(group):
    missing = [name for name in NATIVE_H5_FIELDS if name not in group]
    if missing:
        raise ValueError(
            "Sheet-metalNet native preprocessing requires H5 fields "
            f"{NATIVE_H5_FIELDS}, but missing {missing}. "
            "Do not use the Full Model without_symmetry_prior H5 files here."
        )

    v_1 = np.asarray(group["V_1"], dtype=np.float32)
    v_2 = np.asarray(group["V_2"], dtype=np.float32)
    labels = np.asarray(group["labels"], dtype=np.int64)
    edge_index = np.asarray(group["A_1_idx"], dtype=np.int64)

    surface_types = v_1[:, -1].reshape(-1, 1)
    v_1_body = v_1[:, :-1]
    edge_convexity = v_2[:, 0].reshape(-1, 1)
    curve_length = v_2[:, 1].reshape(-1, 1)
    curve_types = v_2[:, 2].reshape(-1, 1)

    v_1_prepared = np.concatenate(
        (
            normalize_data(v_1_body),
            normalize_surface_labels(surface_types),
        ),
        axis=1,
    ).astype(np.float32)
    v_2_prepared = np.concatenate(
        (
            normalize_edge_convexity(edge_convexity),
            normalize_data(curve_length),
            normalize_curve_labels(curve_types),
        ),
        axis=1,
    ).astype(np.float32)

    if edge_index.ndim != 2 or edge_index.shape[1] != 2:
        raise ValueError(f"Unexpected A_1_idx shape: {edge_index.shape}")
    return v_1_prepared, edge_index.T, v_2_prepared, labels


def seed_everything(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def print_device_info(device):
    print(f"Training device: {device}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"PyTorch CUDA version: {torch.version.cuda}")
    if torch.cuda.is_available():
        current_id = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(current_id)
        print(f"GPU name: {torch.cuda.get_device_name(current_id)}")
        print(f"GPU total memory: {props.total_memory / 1024 ** 3:.2f} GB")
        print(f"cuDNN enabled: {torch.backends.cudnn.enabled}")


class H5Dataset(torch.utils.data.Dataset):
    def __init__(self, file_path):
        self.file_path = file_path
        self.hf = None
        with h5py.File(file_path, "r") as hf:
            self.keys = sorted(hf.keys())

    def __len__(self):
        return len(self.keys)

    def _get_h5_file(self):
        if self.hf is None:
            self.hf = h5py.File(self.file_path, "r")
        return self.hf

    def __getitem__(self, idx):
        key = self.keys[idx]
        group = self._get_h5_file().get(key)
        faces_vector, edge_index, edges_vector, face_labels = prepare_native_sheetmetalnet_features(group)

        return Data(
            x=torch.tensor(faces_vector, dtype=torch.float),
            edge_index=torch.tensor(edge_index, dtype=torch.long),
            edge_attr=torch.tensor(edges_vector, dtype=torch.float),
            y=torch.tensor(face_labels, dtype=torch.long),
            num_nodes=faces_vector.shape[0],
        )

    def close(self):
        if hasattr(self, "hf") and self.hf:
            self.hf.close()
            self.hf = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["hf"] = None
        return state

    def __del__(self):
        self.close()


def collect_metrics(labels, preds, loss, class_num):
    labels = np.asarray(labels)
    preds = np.asarray(preds)
    cm = confusion_matrix(labels, preds, labels=list(range(class_num)))
    total = cm.sum()
    overall_acc = float(np.trace(cm) / total) if total > 0 else 0.0

    class_totals = cm.sum(axis=1)
    valid_classes = class_totals > 0
    class_acc = np.zeros(class_num, dtype=np.float64)
    class_acc[valid_classes] = np.diag(cm)[valid_classes] / class_totals[valid_classes]
    mean_class_acc = float(class_acc[valid_classes].mean()) if valid_classes.any() else 0.0

    return {
        "loss": float(loss),
        "overall_accuracy": overall_acc,
        "mean_class_accuracy": mean_class_acc,
        "f1_score": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "per_class_accuracy": class_acc.tolist(),
    }


def run_forward(encoder, classifier, batch_data):
    embeddings = encoder(batch_data.x, batch_data.edge_index, batch_data.edge_attr)
    return classifier(embeddings)


def train_one_epoch(
    encoder,
    classifier,
    optimizer_encoder,
    optimizer_classifier,
    loader,
    device,
    class_num,
    max_batches=0,
):
    encoder.train()
    classifier.train()

    all_labels = []
    all_preds = []
    total_loss = 0.0
    total_nodes = 0
    optimizer_steps = 0

    for batch_index, batch_data in enumerate(loader):
        if max_batches and batch_index >= max_batches:
            break

        batch_data = batch_data.to(device)
        optimizer_encoder.zero_grad()
        optimizer_classifier.zero_grad()

        logits = run_forward(encoder, classifier, batch_data)
        loss = F.cross_entropy(logits, batch_data.y)
        loss.backward()

        optimizer_encoder.step()
        optimizer_classifier.step()
        optimizer_steps += 1

        node_count = int(batch_data.y.numel())
        total_loss += float(loss.item()) * node_count
        total_nodes += node_count

        preds = logits.argmax(dim=1).detach().cpu().numpy()
        labels = batch_data.y.detach().cpu().numpy()
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.tolist())

    avg_loss = total_loss / total_nodes if total_nodes > 0 else 0.0
    metrics = collect_metrics(all_labels, all_preds, avg_loss, class_num)
    metrics["predict_loss"] = avg_loss
    metrics["consistency_loss"] = 0.0
    metrics["optimizer_steps"] = optimizer_steps
    return metrics


@torch.no_grad()
def evaluate(encoder, classifier, loader, device, class_num, max_batches=0):
    encoder.eval()
    classifier.eval()

    all_labels = []
    all_preds = []
    total_loss = 0.0
    total_nodes = 0

    for batch_index, batch_data in enumerate(loader):
        if max_batches and batch_index >= max_batches:
            break

        batch_data = batch_data.to(device)
        logits = run_forward(encoder, classifier, batch_data)
        loss = F.cross_entropy(logits, batch_data.y)

        node_count = int(batch_data.y.numel())
        total_loss += float(loss.item()) * node_count
        total_nodes += node_count

        preds = logits.argmax(dim=1).detach().cpu().numpy()
        labels = batch_data.y.detach().cpu().numpy()
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.tolist())

    avg_loss = total_loss / total_nodes if total_nodes > 0 else 0.0
    metrics = collect_metrics(all_labels, all_preds, avg_loss, class_num)
    metrics["predict_loss"] = avg_loss
    metrics["consistency_loss"] = 0.0
    return metrics


def save_epoch_metrics_csv(path, history):
    fieldnames = [
        "epoch",
        "train_loss",
        "train_predict_loss",
        "train_consistency_loss",
        "train_overall_accuracy",
        "train_mean_class_accuracy",
        "train_f1_score",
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
        "val_overall_accuracy",
        "val_mean_class_accuracy",
        "val_f1_score",
        "train_optimizer_steps",
        "train_time_sec",
        "train_eval_time_sec",
        "val_time_sec",
        "epoch_time_sec",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in history:
            writer.writerow({name: row.get(name) for name in fieldnames})


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_history(path):
    if not path.exists():
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as error:
        print(
            f"Warning: failed to read {path}: {error}. "
            "Resume will recover history from latest_checkpoint.pth when available.",
            flush=True,
        )
        return []


def validate_resume_protocol(checkpoint, args):
    saved_args = checkpoint.get("args", {})
    for name in (
        "lr",
        "weight_decay",
        "batch_size",
        "hidden",
        "num_layers",
        "fea_vec_dim",
        "edge_vec_dim",
        "label_class_num",
    ):
        if saved_args.get(name) != getattr(args, name):
            raise RuntimeError(
                f"Cannot resume with a different {name}: checkpoint={saved_args.get(name)}, current={getattr(args, name)}. "
                "Start a fresh aligned comparison run."
            )


def compute_time_min_sec(start_time):
    elapsed_time = time.time() - start_time
    return int(elapsed_time // 60), int(elapsed_time % 60)


def format_duration(seconds):
    seconds = max(0, int(round(float(seconds))))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours} h {minutes} min {seconds} sec"
    return f"{minutes} min {seconds} sec"


def build_loader(file_path, batch_size, shuffle, num_workers, pin_memory):
    dataset = H5Dataset(file_path)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=Batch.from_data_list,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )
    return dataset, loader


def resolve_h5_paths(data_root):
    data_root = Path(data_root)
    if any(part.lower() == "with_symmetry_prior" for part in data_root.parts):
        raise ValueError(
            "Sheet-metalNet comparison must use native SheetMetalNet preprocessing, "
            "not Full Model with_symmetry_prior. "
            f"Got data_root={data_root}"
        )
    if any(part.lower() == "without_symmetry_prior" for part in data_root.parts):
        raise ValueError(
            "Sheet-metalNet comparison must use native SheetMetalNet preprocessing. "
            "The without_symmetry_prior H5 files still use the Full Model feature schema. "
            f"Got data_root={data_root}"
        )
    train_path = data_root / "train.h5"
    val_path = data_root / "validate.h5"
    if not val_path.exists():
        val_path = data_root / "val.h5"
    test_path = data_root / "test.h5"

    missing = [str(path) for path in [train_path, val_path, test_path] if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing H5 files: {missing}")

    return str(train_path), str(val_path), str(test_path)


def validate_h5_splits(paths, label_class_num):
    split_keys = {}
    split_stats = {}
    for split, file_path in zip(("train", "val", "test"), paths):
        with h5py.File(file_path, "r") as hf:
            keys = set(hf.keys())
            if not keys:
                raise RuntimeError(f"Sheet-metalNet {split} split is empty: {file_path}")
            face_count = 0
            edge_count = 0
            for key in keys:
                group = hf[key]
                missing = [name for name in NATIVE_H5_FIELDS if name not in group]
                if missing:
                    raise RuntimeError(
                        f"Sheet-metalNet native H5 fields are missing in {file_path}, "
                        f"group {key}: {missing}"
                    )
                faces, edge_index, edges, labels = prepare_native_sheetmetalnet_features(group)
                if labels.size == 0 or labels.min() < 0 or labels.max() >= label_class_num:
                    raise RuntimeError(f"Invalid face labels in {file_path}, group {key}")
                if faces.shape[1] != NATIVE_FACE_FEATURE_DIM:
                    raise RuntimeError(f"Expected V_1 dim {NATIVE_FACE_FEATURE_DIM}, got {faces.shape[1]}")
                if edges.shape[1] != NATIVE_EDGE_FEATURE_DIM:
                    raise RuntimeError(f"Expected V_2 dim {NATIVE_EDGE_FEATURE_DIM}, got {edges.shape[1]}")
                if edge_index.ndim != 2 or edge_index.shape[0] != 2:
                    raise RuntimeError(f"Invalid A_1_idx shape after transpose: {edge_index.shape}")
                face_count += int(labels.size)
                edge_count += int(edges.shape[0])
            split_keys[split] = keys
            split_stats[split] = {"models": len(keys), "faces": face_count, "edges": edge_count}
    overlaps = {
        "train_val": sorted(split_keys["train"] & split_keys["val"]),
        "train_test": sorted(split_keys["train"] & split_keys["test"]),
        "val_test": sorted(split_keys["val"] & split_keys["test"]),
    }
    if any(overlaps.values()):
        raise RuntimeError(f"Sheet-metalNet data leakage detected between splits: {overlaps}")
    return split_stats


def compute_dataset_signature(paths):
    records = []
    for split, file_path in zip(("train", "val", "test"), paths):
        path = Path(file_path)
        stat = path.stat()
        records.append((split, str(path.resolve()), stat.st_size, stat.st_mtime_ns))
    payload = json.dumps(records, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def read_saved_dataset_signature(run_dir):
    dataset_paths_path = Path(run_dir) / "dataset_paths.json"
    if not dataset_paths_path.exists():
        return None
    try:
        with dataset_paths_path.open("r", encoding="utf-8") as handle:
            return json.load(handle).get("dataset_signature")
    except (OSError, ValueError, TypeError):
        return None


def archive_stale_run(run_dir):
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    archived_run_dir = run_dir.with_name(f"{run_dir.name}_stale_dataset_{timestamp}")
    suffix = 1
    while archived_run_dir.exists():
        archived_run_dir = run_dir.with_name(
            f"{run_dir.name}_stale_dataset_{timestamp}_{suffix}"
        )
        suffix += 1
    run_dir.rename(archived_run_dir)
    print(f"Dataset changed; archived the previous run at {archived_run_dir}.")
    return archived_run_dir


def resolve_run_mode(run_dir, args, dataset_signature):
    latest_checkpoint_path = run_dir / "latest_checkpoint.pth"
    if args.resume and args.overwrite_output:
        raise ValueError("--resume and --overwrite_output cannot be used together.")
    if args.resume:
        if not latest_checkpoint_path.exists():
            raise FileNotFoundError(f"Resume requested, but checkpoint not found: {latest_checkpoint_path}")
    elif run_dir.exists() and args.overwrite_output:
        shutil.rmtree(run_dir)
    elif run_dir.exists() and latest_checkpoint_path.exists():
        saved_signature = read_saved_dataset_signature(run_dir)
        if saved_signature != dataset_signature:
            archive_stale_run(run_dir)
        else:
            args.resume = True
            print(f"Existing interrupted run detected; automatically resuming from {latest_checkpoint_path}.")
    elif run_dir.exists():
        raise FileExistsError(
            f"Run directory exists but has no latest checkpoint: {run_dir}. "
            "Use --overwrite_output to start a fresh run, or choose another experiment name."
        )
    run_dir.mkdir(parents=True, exist_ok=True)


def format_train_ratio_tag(train_ratio):
    return f"train{int(round(train_ratio * 100))}"


def parse_train_ratios(ratios_text):
    ratios = []
    for raw in ratios_text.split(","):
        value = raw.strip()
        if not value:
            continue
        ratio = float(value)
        if ratio <= 0.0 or ratio > 1.0:
            raise ValueError(f"Train ratio must be in (0, 1], got {ratio}")
        ratios.append(ratio)
    if not ratios:
        raise ValueError("No valid train ratios were provided.")
    return ratios


def copy_h5_subset(source_path, target_path, train_ratio, seed, overwrite):
    source_path = Path(source_path)
    target_path = Path(target_path)
    if target_path.exists() and not overwrite:
        source_stat = source_path.stat()
        with h5py.File(target_path, "r") as existing:
            current = (
                str(existing.attrs.get("source_h5", "")) == str(source_path)
                and float(existing.attrs.get("train_ratio", -1.0)) == float(train_ratio)
                and int(existing.attrs.get("seed", -1)) == int(seed)
                and int(existing.attrs.get("source_size", -1)) == int(source_stat.st_size)
                and int(existing.attrs.get("source_mtime_ns", -1)) == int(source_stat.st_mtime_ns)
            )
        if current:
            return
    if target_path.exists():
        target_path.unlink()

    source_stat = source_path.stat()
    with h5py.File(source_path, "r") as src:
        keys = sorted(src.keys())
        rng = random.Random(seed)
        rng.shuffle(keys)
        subset_count = max(1, int(len(keys) * train_ratio))
        selected_keys = sorted(keys[:subset_count])

        target_path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(target_path, "w") as dst:
            for key in selected_keys:
                src.copy(key, dst)
            dst.attrs["source_h5"] = str(source_path)
            dst.attrs["train_ratio"] = train_ratio
            dst.attrs["seed"] = seed
            dst.attrs["selected_count"] = subset_count
            dst.attrs["source_count"] = len(keys)
            dst.attrs["source_size"] = source_stat.st_size
            dst.attrs["source_mtime_ns"] = source_stat.st_mtime_ns


def ensure_not_low_data_subset_source(source_root):
    source_root = Path(source_root)
    manifest_path = source_root / "low_data_split.json"
    if manifest_path.exists():
        raise RuntimeError(
            "Refusing to build a low-data subset from an existing low-data subset: "
            f"{source_root}. Use the original H5 dataset root as the source root."
        )


def copy_h5_file_if_needed(source_path, target_path, overwrite):
    source_path = Path(source_path)
    target_path = Path(target_path)
    should_copy = overwrite or not target_path.exists()
    if target_path.exists() and not should_copy:
        source_stat = source_path.stat()
        target_stat = target_path.stat()
        should_copy = (
            target_stat.st_size != source_stat.st_size
            or int(target_stat.st_mtime_ns) != int(source_stat.st_mtime_ns)
        )
    if should_copy:
        if target_path.exists():
            target_path.unlink()
        shutil.copy2(source_path, target_path)


def prepare_low_data_root(source_root, output_root, train_ratio, seed, overwrite):
    source_root = Path(source_root)
    ensure_not_low_data_subset_source(source_root)
    output_root = Path(output_root)
    train_path, val_path, test_path = resolve_h5_paths(source_root)
    ratio_tag = format_train_ratio_tag(train_ratio)
    target_root = output_root / f"{source_root.name}_{ratio_tag}_seed{seed}"
    target_root.mkdir(parents=True, exist_ok=True)

    copy_h5_subset(train_path, target_root / "train.h5", train_ratio, seed, overwrite)
    for source_file, target_name in ((val_path, "validate.h5"), (test_path, "test.h5")):
        target_path = target_root / target_name
        copy_h5_file_if_needed(source_file, target_path, overwrite)

    save_json(
        target_root / "low_data_split.json",
        {
            "source_root": str(source_root),
            "target_root": str(target_root),
            "train_ratio": train_ratio,
            "seed": seed,
            "train_h5": str(target_root / "train.h5"),
            "val_h5": str(target_root / "validate.h5"),
            "test_h5": str(target_root / "test.h5"),
        },
    )
    return target_root


def resolve_low_data_run_state(run_dir, expected_dataset_signature=None):
    run_dir = Path(run_dir)
    if expected_dataset_signature is not None and run_dir.exists():
        dataset_paths_path = run_dir / "dataset_paths.json"
        if not dataset_paths_path.exists():
            return "fresh"
        with dataset_paths_path.open("r", encoding="utf-8") as handle:
            saved_dataset = json.load(handle)
        if saved_dataset.get("dataset_signature") != expected_dataset_signature:
            return "fresh"
    if (run_dir / "summary.json").exists():
        return "complete"
    if (run_dir / "latest_checkpoint.pth").exists():
        return "resume"
    return "fresh"


def run_low_data_command(base_cmd, run_dir, expected_dataset_signature):
    run_dir = Path(run_dir)
    state = resolve_low_data_run_state(run_dir, expected_dataset_signature)
    if state == "complete":
        print(f"Skipping completed low-data SheetMetalNet experiment: {run_dir.name}", flush=True)
        return
    cmd = list(base_cmd)
    if state == "resume":
        cmd.append("--resume")
    else:
        cmd.append("--overwrite_output")
    print(f"Launching {run_dir.name}: state={state}", flush=True)
    result = subprocess.run(cmd, cwd=str(Path(__file__).resolve().parent))
    if result.returncode != 0:
        raise RuntimeError(f"Low-data SheetMetalNet experiment failed: {run_dir.name}, exit code={result.returncode}")


def run_low_data_sheet_metal_net_experiments(args):
    train_ratios = parse_train_ratios(args.low_data_train_ratios)
    low_data_root = Path(args.low_data_dataset_root)
    script_path = Path(__file__).resolve()

    print("Running low-data SheetMetalNet experiments sequentially.", flush=True)
    print(f"Train ratios: {', '.join(format_train_ratio_tag(ratio) for ratio in train_ratios)}", flush=True)
    print(f"Epochs: {args.low_data_epochs}; batch size: {args.low_data_batch_size}", flush=True)

    for train_ratio in train_ratios:
        ratio_tag = format_train_ratio_tag(train_ratio)
        data_root = prepare_low_data_root(
            args.data_root,
            low_data_root,
            train_ratio,
            args.seed,
            args.overwrite_low_data_h5,
        )
        h5_paths = resolve_h5_paths(data_root)
        expected_dataset_signature = compute_dataset_signature(h5_paths)
        experiment_name = f"{args.low_data_experiment_prefix}_{ratio_tag}"
        run_dir = Path(args.output_root) / args.dataset / f"{experiment_name}_seed{args.seed}"
        base_cmd = [
            sys.executable,
            str(script_path),
            "--data_root", str(data_root),
            "--seed", str(args.seed),
            "--epochs", str(args.low_data_epochs),
            "--lr", str(args.lr),
            "--weight_decay", str(args.weight_decay),
            "--batch_size", str(args.low_data_batch_size),
            "--num_workers", str(args.num_workers),
            "--max_train_batches", str(args.max_train_batches),
            "--max_eval_batches", str(args.max_eval_batches),
            "--hidden", str(args.hidden),
            "--fea_vec_dim", str(args.fea_vec_dim),
            "--edge_vec_dim", str(args.edge_vec_dim),
            "--num_layers", str(args.num_layers),
            "--dataset", args.dataset,
            "--experiment_name", experiment_name,
            "--label_class_num", str(args.label_class_num),
            "--selection_metric", args.selection_metric,
            "--output_root", args.output_root,
        ]
        if args.pin_memory:
            base_cmd.append("--pin_memory")
        if args.skip_train_eval_metrics:
            base_cmd.append("--skip_train_eval_metrics")
        else:
            base_cmd.append("--run_train_eval_metrics")
        print(f"\n===== SheetMetalNet low-data {ratio_tag} =====", flush=True)
        run_low_data_command(base_cmd, run_dir, expected_dataset_signature)

    print("\nAll low-data SheetMetalNet experiments finished.", flush=True)


def parse_five_seed_values(seed_text, base_seed):
    if seed_text:
        seeds = [int(item.strip()) for item in seed_text.split(",") if item.strip()]
    else:
        seeds = [int(base_seed) + offset for offset in range(5)]
    if len(seeds) != 5:
        raise ValueError(f"--run_five_seeds requires exactly 5 seeds, got {len(seeds)}: {seeds}")
    if len(set(seeds)) != 5:
        raise ValueError(f"--run_five_seeds requires 5 different seeds, got {seeds}")
    return seeds


def build_five_seed_single_run_command(args, seed):
    script_path = Path(__file__).resolve()
    command = [
        sys.executable,
        str(script_path),
        "--seed", str(seed),
        "--epochs", str(args.epochs),
        "--lr", str(args.lr),
        "--weight_decay", str(args.weight_decay),
        "--hidden", str(args.hidden),
        "--num_layers", str(args.num_layers),
        "--fea_vec_dim", str(args.fea_vec_dim),
        "--edge_vec_dim", str(args.edge_vec_dim),
        "--batch_size", str(args.batch_size),
        "--num_workers", str(args.num_workers),
        "--max_train_batches", str(args.max_train_batches),
        "--max_eval_batches", str(args.max_eval_batches),
        "--dataset", args.dataset,
        "--experiment_name", args.experiment_name,
        "--label_class_num", str(args.label_class_num),
        "--selection_metric", args.selection_metric,
        "--output_root", args.output_root,
        "--data_root", args.data_root,
    ]
    if args.pin_memory:
        command.append("--pin_memory")
    if args.skip_train_eval_metrics:
        command.append("--skip_train_eval_metrics")
    else:
        command.append("--run_train_eval_metrics")
    if args.overwrite_output:
        command.append("--overwrite_output")
    if args.resume:
        command.append("--resume")
    return command


def write_five_seed_summary(args, seeds):
    summary_dir = Path(args.output_root) / args.dataset / f"{args.experiment_name}_five_seed_summary"
    summary_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for seed in seeds:
        run_dir = Path(args.output_root) / args.dataset / f"{args.experiment_name}_seed{seed}"
        summary_path = run_dir / "summary.json"
        if not summary_path.exists():
            raise FileNotFoundError(f"Missing seed summary after training: {summary_path}")
        with summary_path.open("r", encoding="utf-8") as handle:
            summary = json.load(handle)
        test_metrics = summary["test_metrics"]
        rows.append(
            {
                "seed": seed,
                "run_dir": str(run_dir),
                "best_epoch": summary.get("best_epoch"),
                "best_val_score": summary.get("best_val_score"),
                "test_loss": test_metrics.get("loss"),
                "test_overall_accuracy": test_metrics.get("overall_accuracy"),
                "test_mean_class_accuracy": test_metrics.get("mean_class_accuracy"),
                "test_f1_score": test_metrics.get("f1_score"),
            }
        )

    metric_names = [
        "test_loss",
        "test_overall_accuracy",
        "test_mean_class_accuracy",
        "test_f1_score",
        "best_val_score",
    ]
    aggregate = {}
    for metric_name in metric_names:
        values = np.asarray([float(row[metric_name]) for row in rows], dtype=np.float64)
        aggregate[metric_name] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
            "mean_pm_std": "{:.6f} +/- {:.6f}".format(
                float(values.mean()),
                float(values.std(ddof=1)) if values.size > 1 else 0.0,
            ),
            "values": values.tolist(),
        }

    fieldnames = [
        "seed",
        "run_dir",
        "best_epoch",
        "best_val_score",
        "test_loss",
        "test_overall_accuracy",
        "test_mean_class_accuracy",
        "test_f1_score",
    ]
    csv_path = summary_dir / "five_seed_test_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary_payload = {
        "experiment_name": args.experiment_name,
        "dataset": args.dataset,
        "data_root": args.data_root,
        "output_root": args.output_root,
        "seeds": seeds,
        "runs": rows,
        "aggregate": aggregate,
        "report_metrics": {
            "OA": aggregate["test_overall_accuracy"]["mean_pm_std"],
            "MCA": aggregate["test_mean_class_accuracy"]["mean_pm_std"],
            "F1": aggregate["test_f1_score"]["mean_pm_std"],
            "loss": aggregate["test_loss"]["mean_pm_std"],
        },
    }
    json_path = summary_dir / "five_seed_test_metrics_summary.json"
    save_json(json_path, summary_payload)
    print(f"\nFive-seed summary saved to {json_path}", flush=True)
    print(f"Five-seed CSV saved to {csv_path}", flush=True)
    print(
        "Five-seed Test OA: {OA}; MCA: {MCA}; F1: {F1}; loss: {loss}".format(
            **summary_payload["report_metrics"]
        ),
        flush=True,
    )
    return summary_payload


def run_five_seed_experiments(args):
    seeds = parse_five_seed_values(args.five_seed_values, args.seed)
    print("Running SheetMetalNet five-seed comparison.", flush=True)
    print(f"Seeds: {seeds}", flush=True)
    for index, seed in enumerate(seeds, start=1):
        print(f"\n===== SheetMetalNet seed {seed} ({index}/5) =====", flush=True)
        command = build_five_seed_single_run_command(args, seed)
        result = subprocess.run(command, cwd=str(Path(__file__).resolve().parent))
        if result.returncode != 0:
            raise RuntimeError(f"SheetMetalNet seed {seed} failed with exit code {result.returncode}")
    return write_five_seed_summary(args, seeds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=5e-4) 
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=13)
    parser.add_argument("--fea_vec_dim", type=int, default=NATIVE_FACE_FEATURE_DIM)
    parser.add_argument("--edge_vec_dim", type=int, default=NATIVE_EDGE_FEATURE_DIM)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--pin_memory", action="store_true")
    parser.add_argument("--max_train_batches", type=int, default=0)
    parser.add_argument("--max_eval_batches", type=int, default=0)
    parser.add_argument(
        "--skip_train_eval_metrics",
        action="store_true",
        default=True,
        help="Skip the extra eval-mode pass over the training set after each epoch.",
    )
    parser.add_argument(
        "--run_train_eval_metrics",
        action="store_false",
        dest="skip_train_eval_metrics",
        help="Run the extra eval-mode pass over the training set after each epoch.",
    )
    parser.add_argument("--dataset", default="sheet_metal")
    parser.add_argument("--experiment_name", default="sheet_metal_net_native_10k_edgefix")
    parser.add_argument("--label_class_num", type=int, default=13)
    parser.add_argument(
        "--selection_metric",
        default="val_overall_accuracy",
        choices=["val_overall_accuracy", "val_mean_class_accuracy", "val_f1_score"],
    )
    parser.add_argument("--overwrite_output", action="store_true")
    parser.add_argument(
        "--keep_existing_output",
        action="store_false",
        dest="overwrite_output",
        help="Keep an existing run directory instead of deleting it before training.",
    )
    parser.set_defaults(overwrite_output=False)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--output_root",
        default=str(Path(__file__).resolve().parents[2] / 'data' / 'training_results'),
    )
    parser.add_argument(
        "--data_root",
        default=str(Path(__file__).resolve().parents[2] / 'data' / 'sheetmetalnet_native'),
    )
    parser.add_argument(
        "--low_data_sheet_metal_net",
        action="store_true",
        help="Run SheetMetalNet low-data experiments for all configured train ratios.",
    )
    parser.add_argument(
        "--low_data_train_ratios",
        default="0.10,0.20,0.30",
        help="Comma-separated train ratios for low-data experiments.",
    )
    parser.add_argument("--low_data_epochs", type=int, default=100)
    parser.add_argument("--low_data_batch_size", type=int, default=64)
    parser.add_argument(
        "--low_data_experiment_prefix",
        default="low_data_sheet_metal_net",
    )
    parser.add_argument(
        "--low_data_dataset_root",
        default=str(Path(__file__).resolve().parents[2] / 'data' / 'sheetmetalnet_native_low_data_subsets'),
    )
    parser.add_argument("--overwrite_low_data_h5", action="store_true", default=False)
    parser.add_argument(
        "--keep_existing_low_data_h5",
        action="store_false",
        dest="overwrite_low_data_h5",
        help="Reuse existing low-data H5 subsets if present.",
    )
    parser.add_argument(
        "--run_five_seeds",
        action="store_true",
        help="Run five complete trainings with different seeds and report test mean +/- std.",
    )
    parser.add_argument(
        "--five_seed_values",
        default="",
        help="Optional comma-separated five seeds. Default: seed, seed+1, ..., seed+4.",
    )

    args = parser.parse_args()
    if args.low_data_sheet_metal_net:
        run_low_data_sheet_metal_net_experiments(args)
        sys.exit(0)
    if args.run_five_seeds:
        run_five_seed_experiments(args)
        sys.exit(0)

    args.use_incremental_learning = False
    args.use_pretrained_model = False
    args.training_initialization = "random_from_scratch"
    seed_everything(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print_device_info(device)
    print("Training protocol: standard supervised Sheet-metalNet comparison.")
    print("Incremental learning: disabled.")
    print("Pretrained model loading: disabled.")

    run_dir = Path(args.output_root) / args.dataset / f"{args.experiment_name}_seed{args.seed}"
    train_h5_file_path, val_h5_file_path, test_h5_file_path = resolve_h5_paths(args.data_root)
    h5_paths = (train_h5_file_path, val_h5_file_path, test_h5_file_path)
    split_stats = validate_h5_splits(h5_paths, args.label_class_num)
    dataset_signature = compute_dataset_signature(h5_paths)
    resolve_run_mode(run_dir, args, dataset_signature)

    if not args.resume:
        save_json(run_dir / "config.json", vars(args))
        save_json(
            run_dir / "dataset_paths.json",
            {
                "train_h5_file_path": train_h5_file_path,
                "val_h5_file_path": val_h5_file_path,
                "test_h5_file_path": test_h5_file_path,
                "uses_symmetry_prior": False,
                "preprocessing": "sheetmetalnet_native_smcad",
                "native_h5_fields": list(NATIVE_H5_FIELDS),
                "face_feature_dim": NATIVE_FACE_FEATURE_DIM,
                "edge_feature_dim": NATIVE_EDGE_FEATURE_DIM,
                "edge_feature_order": list(NATIVE_EDGE_FEATURE_ORDER),
                "model": "Sheet-metalNet",
                "training_protocol": "standard_supervised",
                "uses_incremental_learning": False,
                "uses_pretrained_model": False,
                "initialization": "random_from_scratch",
                "split_stats": split_stats,
                "dataset_signature": dataset_signature,
            },
        )

    train_dataset, train_loader = build_loader(
        train_h5_file_path,
        args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
    )
    val_dataset, val_loader = build_loader(
        val_h5_file_path,
        args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
    )
    test_dataset, test_loader = build_loader(
        test_h5_file_path,
        args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
    )

    encoder = SMNetEncoder(
        in_channels=args.fea_vec_dim,
        hidden_channels=args.hidden,
        num_layers=args.num_layers,
        edge_vec_dim=args.edge_vec_dim,
    ).to(device)
    classifier = Classifier(hidden_channels=args.hidden, class_num=args.label_class_num).to(device)

    optimizer_encoder = optim.Adam(encoder.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    optimizer_classifier = optim.Adam(classifier.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    latest_checkpoint_path = run_dir / "latest_checkpoint.pth"
    history = load_history(run_dir / "epoch_metrics.json") if args.resume else []
    best_val_score = -1.0
    best_epoch = 0
    best_checkpoint_path = run_dir / "best_model.pth"
    start_epoch = 0

    if args.resume:
        print("Resume mode: loading only this run's latest checkpoint for crash continuation.")
        if not latest_checkpoint_path.exists():
            raise FileNotFoundError(f"Resume requested, but checkpoint not found: {latest_checkpoint_path}")
        checkpoint = torch.load(latest_checkpoint_path, map_location=device)
        validate_resume_protocol(checkpoint, args)
        if checkpoint.get("dataset_signature") != dataset_signature:
            raise RuntimeError(
                "Cannot resume because the Sheet-metalNet dataset has changed. "
                "Use --overwrite_output to start a fresh run on the new dataset."
            )
        encoder.load_state_dict(checkpoint["encoder_state_dict"])
        classifier.load_state_dict(checkpoint["classifier_state_dict"])
        optimizer_encoder.load_state_dict(checkpoint["optimizer_encoder_state_dict"])
        optimizer_classifier.load_state_dict(checkpoint["optimizer_classifier_state_dict"])
        best_val_score = checkpoint["best_val_score"]
        best_epoch = checkpoint["best_epoch"]
        start_epoch = checkpoint["epoch"] + 1
        history = checkpoint.get("history", history)
        print(f"Resumed from epoch {checkpoint['epoch']}; next epoch is {start_epoch}.")

    start = time.time()

    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.time()
        print(f"------- Epoch {epoch} -------")

        train_start = time.time()
        train_metrics = train_one_epoch(
            encoder,
            classifier,
            optimizer_encoder,
            optimizer_classifier,
            train_loader,
            device,
            args.label_class_num,
            max_batches=args.max_train_batches,
        )
        train_time = time.time() - train_start

        if args.skip_train_eval_metrics:
            train_eval_metrics = None
            train_eval_time = 0.0
        else:
            train_eval_start = time.time()
            train_eval_metrics = evaluate(
                encoder,
                classifier,
                train_loader,
                device,
                args.label_class_num,
                max_batches=args.max_eval_batches,
            )
            train_eval_time = time.time() - train_eval_start

        val_start = time.time()
        val_metrics = evaluate(
            encoder,
            classifier,
            val_loader,
            device,
            args.label_class_num,
            max_batches=args.max_eval_batches,
        )
        val_time = time.time() - val_start

        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_predict_loss": train_metrics["predict_loss"],
            "train_consistency_loss": train_metrics["consistency_loss"],
            "train_overall_accuracy": train_eval_metrics["overall_accuracy"] if train_eval_metrics else train_metrics["overall_accuracy"],
            "train_mean_class_accuracy": train_eval_metrics["mean_class_accuracy"] if train_eval_metrics else train_metrics["mean_class_accuracy"],
            "train_f1_score": train_eval_metrics["f1_score"] if train_eval_metrics else train_metrics["f1_score"],
            "train_online_overall_accuracy": train_metrics["overall_accuracy"],
            "train_online_mean_class_accuracy": train_metrics["mean_class_accuracy"],
            "train_online_f1_score": train_metrics["f1_score"],
            "train_eval_loss": train_eval_metrics["loss"] if train_eval_metrics else None,
            "train_eval_predict_loss": train_eval_metrics["predict_loss"] if train_eval_metrics else None,
            "train_eval_overall_accuracy": train_eval_metrics["overall_accuracy"] if train_eval_metrics else None,
            "train_eval_mean_class_accuracy": train_eval_metrics["mean_class_accuracy"] if train_eval_metrics else None,
            "train_eval_f1_score": train_eval_metrics["f1_score"] if train_eval_metrics else None,
            "val_loss": val_metrics["loss"],
            "val_predict_loss": val_metrics["predict_loss"],
            "val_overall_accuracy": val_metrics["overall_accuracy"],
            "val_mean_class_accuracy": val_metrics["mean_class_accuracy"],
            "val_f1_score": val_metrics["f1_score"],
            "train_optimizer_steps": train_metrics["optimizer_steps"],
            "train_time_sec": train_time,
            "train_eval_time_sec": train_eval_time,
            "val_time_sec": val_time,
            "epoch_time_sec": time.time() - epoch_start,
        }
        history.append(row)

        if train_eval_metrics:
            print(
                "Train eval loss: {:.6f}, OA: {:.6f}, MCA: {:.6f}, F1: {:.6f}".format(
                    row["train_eval_loss"],
                    row["train_eval_overall_accuracy"],
                    row["train_eval_mean_class_accuracy"],
                    row["train_eval_f1_score"],
                )
            )
        print(
            "Train loss: {:.6f}, OA: {:.6f}, MCA: {:.6f}, F1: {:.6f}".format(
                row["train_loss"],
                row["train_online_overall_accuracy"],
                row["train_online_mean_class_accuracy"],
                row["train_online_f1_score"],
            )
        )
        print(
            "Valid loss: {:.6f}, OA: {:.6f}, MCA: {:.6f}, F1: {:.6f}".format(
                row["val_loss"],
                row["val_overall_accuracy"],
                row["val_mean_class_accuracy"],
                row["val_f1_score"],
            )
        )
        print(f"Train epoch time: {int(train_time // 60)} min {int(train_time % 60)} sec")
        if train_eval_metrics:
            print(f"Train eval time: {int(train_eval_time // 60)} min {int(train_eval_time % 60)} sec")
        print(f"Valid epoch time: {int(val_time // 60)} min {int(val_time % 60)} sec")
        completed_epoch_times = [
            float(item["epoch_time_sec"])
            for item in history
            if item.get("epoch_time_sec") is not None
        ]
        average_epoch_time = sum(completed_epoch_times) / len(completed_epoch_times)
        remaining_epochs = max(0, args.epochs - (epoch + 1))
        print(
            "Estimated remaining training time: {} ({} epochs left)".format(
                format_duration(average_epoch_time * remaining_epochs),
                remaining_epochs,
            )
        )

        save_epoch_metrics_csv(run_dir / "epoch_metrics.csv", history)
        save_json(run_dir / "epoch_metrics.json", history)

        current_val_score = row[args.selection_metric]
        if current_val_score >= best_val_score:
            best_val_score = current_val_score
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "encoder_state_dict": encoder.state_dict(),
                    "classifier_state_dict": classifier.state_dict(),
                    "optimizer_encoder_state_dict": optimizer_encoder.state_dict(),
                    "optimizer_classifier_state_dict": optimizer_classifier.state_dict(),
                    "val_metrics": val_metrics,
                    "args": vars(args),
                    "dataset_signature": dataset_signature,
                },
                best_checkpoint_path,
            )
            save_json(run_dir / "best_val_metrics.json", {"best_epoch": best_epoch, **val_metrics})
            print(f"Best model saved at {best_checkpoint_path}")

        torch.save(
            {
                "epoch": epoch,
                "encoder_state_dict": encoder.state_dict(),
                "classifier_state_dict": classifier.state_dict(),
                "optimizer_encoder_state_dict": optimizer_encoder.state_dict(),
                "optimizer_classifier_state_dict": optimizer_classifier.state_dict(),
                "best_val_score": best_val_score,
                "best_epoch": best_epoch,
                "history": history,
                "args": vars(args),
                "dataset_signature": dataset_signature,
            },
            latest_checkpoint_path,
        )

    print(f"Best validation epoch: {best_epoch}")
    total_training_time_sec = sum(
        float(row.get("epoch_time_sec") or 0.0) for row in history
    )
    total_min, total_sec = int(total_training_time_sec // 60), int(total_training_time_sec % 60)
    print(f"Total training time: {total_min} min {total_sec} sec")

    final_model = torch.load(best_checkpoint_path, map_location=device)
    encoder.load_state_dict(final_model["encoder_state_dict"])
    classifier.load_state_dict(final_model["classifier_state_dict"])

    if args.skip_train_eval_metrics:
        best_model_train_metrics = {"skipped": True, "reason": "train_eval_metrics_disabled"}
    else:
        best_model_train_metrics = evaluate(
            encoder,
            classifier,
            train_loader,
            device,
            args.label_class_num,
            max_batches=args.max_eval_batches,
        )
    test_metrics = evaluate(
        encoder,
        classifier,
        test_loader,
        device,
        args.label_class_num,
        max_batches=args.max_eval_batches,
    )
    summary = {
        "best_epoch": best_epoch,
        "selection_metric": args.selection_metric,
        "best_val_score": best_val_score,
        "best_model_train_metrics": best_model_train_metrics,
        "test_metrics": test_metrics,
        "total_training_time_sec": total_training_time_sec,
        "dataset_signature": dataset_signature,
        "run_dir": str(run_dir),
    }
    save_json(run_dir / "best_model_train_eval_metrics.json", best_model_train_metrics)
    save_json(run_dir / "test_metrics.json", test_metrics)
    save_json(run_dir / "summary.json", summary)
    np.save(run_dir / "test_confusion_matrix.npy", np.array(test_metrics["confusion_matrix"]))
    np.save(
        run_dir / "best_val_confusion_matrix.npy",
        np.array(final_model["val_metrics"]["confusion_matrix"]),
    )

    print(
        "Test OA: {:.6f}, MCA: {:.6f}, F1: {:.6f}".format(
            test_metrics["overall_accuracy"],
            test_metrics["mean_class_accuracy"],
            test_metrics["f1_score"],
        )
    )
    print(f"Experiment metrics saved to {run_dir}")

    train_dataset.close()
    val_dataset.close()
    test_dataset.close()


