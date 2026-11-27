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
from types import SimpleNamespace


def configure_conda_dll_search_path():
    if os.name != "nt":
        return

    prefix = Path(sys.prefix)
    dll_dirs = [
        prefix / "Library" / "bin",
        prefix / "Library" / "mingw-w64" / "bin",
        prefix / "Library" / "usr" / "bin",
        prefix / "DLLs",
        prefix,
        prefix / "Scripts",
    ]
    existing_dirs = [str(path) for path in dll_dirs if path.is_dir()]
    if existing_dirs:
        os.environ["PATH"] = os.pathsep.join(existing_dirs) + os.pathsep + os.environ.get("PATH", "")


configure_conda_dll_search_path()

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import confusion_matrix, f1_score
from torch.utils.data import DataLoader


BRepNet_ROOT = Path(__file__).resolve().parent
if str(BRepNet_ROOT) not in sys.path:
    sys.path.insert(0, str(BRepNet_ROOT))

from dataloaders.brepnet_dataset_mine import BRepNetDataset, brepnet_collate_fn
from models import NativeBRepNet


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


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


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


def move_batch_to_device(batch, device):
    moved = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            moved[key] = value.to(device)
        elif isinstance(value, list):
            moved[key] = [item.to(device) if torch.is_tensor(item) else item for item in value]
        else:
            moved[key] = value
    return moved


def print_loop_progress(prefix, done_batches, total_batches, start_time):
    elapsed = time.time() - start_time
    rate = done_batches / elapsed if elapsed > 0 else 0.0
    remaining_batches = max(total_batches - done_batches, 0) if total_batches else 0
    eta = remaining_batches / rate if rate > 0 else 0.0
    total_text = str(total_batches) if total_batches else "?"
    print(
        f"{prefix}: batch {done_batches}/{total_text}, "
        f"rate={rate:.2f} batch/s, elapsed={format_duration(elapsed)}, eta={format_duration(eta)}",
        flush=True,
    )


def train_one_epoch(model, optimizer, loader, device, class_num, max_batches=0, progress_interval_sec=60.0):
    model.train()
    all_labels = []
    all_preds = []
    total_loss = 0.0
    total_faces = 0
    optimizer_steps = 0
    total_batches = min(len(loader), max_batches) if max_batches else len(loader)
    loop_start = time.time()
    last_progress_time = loop_start

    for batch_index, batch in enumerate(loader):
        if max_batches and batch_index >= max_batches:
            break

        batch = move_batch_to_device(batch, device)
        optimizer.zero_grad()

        logits = model(batch)
        loss = F.cross_entropy(logits, batch["labels"])
        loss.backward()
        optimizer.step()
        optimizer_steps += 1

        face_count = int(batch["labels"].numel())
        total_loss += float(loss.item()) * face_count
        total_faces += face_count

        preds = logits.argmax(dim=1).detach().cpu().numpy()
        labels = batch["labels"].detach().cpu().numpy()
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.tolist())
        done_batches = batch_index + 1
        now = time.time()
        if (
            done_batches == total_batches
            or now - last_progress_time >= progress_interval_sec
            or done_batches % 100 == 0
        ):
            print_loop_progress("Train epoch progress", done_batches, total_batches, loop_start)
            last_progress_time = now

    avg_loss = total_loss / total_faces if total_faces > 0 else 0.0
    metrics = collect_metrics(all_labels, all_preds, avg_loss, class_num)
    metrics["predict_loss"] = avg_loss
    metrics["consistency_loss"] = 0.0
    metrics["optimizer_steps"] = optimizer_steps
    return metrics


@torch.no_grad()
def evaluate(model, loader, device, class_num, max_batches=0, progress_interval_sec=60.0, progress_prefix="Eval progress"):
    model.eval()
    all_labels = []
    all_preds = []
    total_loss = 0.0
    total_faces = 0
    total_batches = min(len(loader), max_batches) if max_batches else len(loader)
    loop_start = time.time()
    last_progress_time = loop_start

    for batch_index, batch in enumerate(loader):
        if max_batches and batch_index >= max_batches:
            break

        batch = move_batch_to_device(batch, device)
        logits = model(batch)
        loss = F.cross_entropy(logits, batch["labels"])

        face_count = int(batch["labels"].numel())
        total_loss += float(loss.item()) * face_count
        total_faces += face_count

        preds = logits.argmax(dim=1).detach().cpu().numpy()
        labels = batch["labels"].detach().cpu().numpy()
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.tolist())
        done_batches = batch_index + 1
        now = time.time()
        if (
            done_batches == total_batches
            or now - last_progress_time >= progress_interval_sec
            or done_batches % 100 == 0
        ):
            print_loop_progress(progress_prefix, done_batches, total_batches, loop_start)
            last_progress_time = now

    avg_loss = total_loss / total_faces if total_faces > 0 else 0.0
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


def load_history(path):
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def validate_resume_protocol(checkpoint, args):
    saved_args = checkpoint.get("args", {})
    for name in (
        "lr",
        "weight_decay",
        "batch_size",
        "num_layers",
        "num_mlp_layers",
        "num_filters",
        "dropout",
        "label_class_num",
        "feature_list",
        "kernel",
    ):
        if saved_args.get(name) != getattr(args, name):
            raise RuntimeError(
                f"Cannot resume with a different {name}: checkpoint={saved_args.get(name)}, current={getattr(args, name)}. "
                "Start a fresh aligned comparison run."
            )


def resolve_run_mode(run_dir, args):
    latest_checkpoint_path = run_dir / "latest_checkpoint.pth"

    if args.resume and args.overwrite_output:
        raise ValueError("--resume and --overwrite_output cannot be used together.")

    if args.resume:
        if not latest_checkpoint_path.exists():
            raise FileNotFoundError(f"Resume requested, but checkpoint not found: {latest_checkpoint_path}")
    elif run_dir.exists() and args.overwrite_output:
        shutil.rmtree(run_dir)
    elif run_dir.exists() and latest_checkpoint_path.exists():
        args.resume = True
        print(f"Existing interrupted run detected; automatically resuming from {latest_checkpoint_path}.")
    elif run_dir.exists():
        raise FileExistsError(
            f"Run directory exists but has no latest checkpoint: {run_dir}. "
            "Use --overwrite_output to start a fresh run, or choose another experiment name."
        )

    run_dir.mkdir(parents=True, exist_ok=True)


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


def build_loader(dataset_dir, dataset_file, kernel_path, feature_list_path, split, batch_size, shuffle, num_workers):
    opts = SimpleNamespace(
        dataset_file=str(dataset_file),
        dataset_dir=str(dataset_dir),
        kernel=str(kernel_path),
        input_features=str(feature_list_path),
    )
    dataset = BRepNetDataset(opts, split)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=brepnet_collate_fn,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
    )
    return dataset, loader


def infer_feature_dims(dataset_file):
    dataset_data = load_json(dataset_file)
    stats = dataset_data["feature_standardization"]
    return (
        len(stats["face_features"]),
        len(stats["edge_features"]),
        len(stats["coedge_features"]),
    )


def validate_dataset_splits(dataset_dir, dataset_file):
    dataset_dir = Path(dataset_dir)
    dataset_data = load_json(dataset_file)
    split_keys = {
        "train": list(dataset_data["training_set"]),
        "val": list(dataset_data["validation_set"]),
        "test": list(dataset_data["test_set"]),
    }
    for split, stems in split_keys.items():
        if not stems:
            raise RuntimeError(f"BRepNet {split} split is empty.")
        missing = [stem for stem in stems if not (dataset_dir / split / f"{stem}.npz").exists()]
        if missing:
            raise RuntimeError(f"BRepNet {split} split is missing {len(missing)} NPZ files.")
    split_sets = {split: set(stems) for split, stems in split_keys.items()}
    overlaps = {
        "train_val": sorted(split_sets["train"] & split_sets["val"]),
        "train_test": sorted(split_sets["train"] & split_sets["test"]),
        "val_test": sorted(split_sets["val"] & split_sets["test"]),
    }
    if any(overlaps.values()):
        raise RuntimeError(f"BRepNet data leakage detected between splits: {overlaps}")
    return {split: len(stems) for split, stems in split_keys.items()}


def compute_dataset_signature(dataset_dir, dataset_file, feature_list_path, kernel_path):
    dataset_dir = Path(dataset_dir)
    dataset_file = Path(dataset_file)
    dataset_data = load_json(dataset_file)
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


def ensure_cache_matches_dataset(dataset_dir, dataset_signature):
    cache_dir = Path(dataset_dir) / "cache"
    marker = cache_dir / "dataset_signature.txt"
    saved_signature = marker.read_text(encoding="utf-8").strip() if marker.exists() else None
    if cache_dir.exists() and saved_signature != dataset_signature:
        shutil.rmtree(cache_dir)
        print(f"Removed stale BRepNet tensor cache: {cache_dir}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    marker.write_text(dataset_signature, encoding="utf-8")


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


def read_saved_dataset_signature(run_dir):
    dataset_paths_path = Path(run_dir) / "dataset_paths.json"
    if not dataset_paths_path.exists():
        return None
    try:
        with dataset_paths_path.open("r", encoding="utf-8") as handle:
            return json.load(handle).get("dataset_signature")
    except (OSError, ValueError, TypeError):
        return None


def resolve_five_seed_run_state(run_dir, expected_dataset_signature):
    run_dir = Path(run_dir)
    if run_dir.exists():
        saved_signature = read_saved_dataset_signature(run_dir)
        if saved_signature != expected_dataset_signature:
            return "fresh"
    if (run_dir / "summary.json").exists():
        return "complete"
    if (run_dir / "latest_checkpoint.pth").exists():
        return "resume"
    return "fresh"


def build_five_seed_single_run_command(args, seed):
    script_path = Path(__file__).resolve()
    command = [
        sys.executable,
        str(script_path),
        "--seed", str(seed),
        "--epochs", str(args.epochs),
        "--lr", str(args.lr),
        "--weight_decay", str(args.weight_decay),
        "--num_layers", str(args.num_layers),
        "--num_mlp_layers", str(args.num_mlp_layers),
        "--num_filters", str(args.num_filters),
        "--dropout", str(args.dropout),
        "--batch_size", str(args.batch_size),
        "--num_workers", str(args.num_workers),
        "--max_train_batches", str(args.max_train_batches),
        "--max_eval_batches", str(args.max_eval_batches),
        "--progress_interval_sec", str(args.progress_interval_sec),
        "--dataset", args.dataset,
        "--experiment_name", args.experiment_name,
        "--label_class_num", str(args.label_class_num),
        "--selection_metric", args.selection_metric,
        "--dataset_dir", args.dataset_dir,
        "--dataset_file", args.dataset_file,
        "--feature_list", args.feature_list,
        "--kernel", args.kernel,
        "--output_root", args.output_root,
    ]
    if args.skip_train_eval_metrics:
        command.append("--skip_train_eval_metrics")
    else:
        command.append("--run_train_eval_metrics")
    if args.require_cuda:
        command.append("--require_cuda")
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
                "test_predict_loss": test_metrics.get("predict_loss"),
                "test_overall_accuracy": test_metrics.get("overall_accuracy"),
                "test_mean_class_accuracy": test_metrics.get("mean_class_accuracy"),
                "test_f1_score": test_metrics.get("f1_score"),
            }
        )

    metric_names = [
        "test_loss",
        "test_predict_loss",
        "test_overall_accuracy",
        "test_mean_class_accuracy",
        "test_f1_score",
        "best_val_score",
    ]
    aggregate = {}
    for metric_name in metric_names:
        values = [row.get(metric_name) for row in rows]
        values = [float(value) for value in values if value is not None]
        if not values:
            continue
        values_array = np.asarray(values, dtype=np.float64)
        std_value = float(values_array.std(ddof=1)) if values_array.size > 1 else 0.0
        aggregate[metric_name] = {
            "mean": float(values_array.mean()),
            "std": std_value,
            "mean_pm_std": "{:.6f} +/- {:.6f}".format(float(values_array.mean()), std_value),
            "values": values_array.tolist(),
        }

    fieldnames = [
        "seed",
        "run_dir",
        "best_epoch",
        "best_val_score",
        "test_loss",
        "test_predict_loss",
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
        "dataset_dir": args.dataset_dir,
        "dataset_file": args.dataset_file,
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
    dataset_dir = Path(args.dataset_dir)
    dataset_file = Path(args.dataset_file)
    if not dataset_file.exists():
        raise FileNotFoundError(f"Dataset file not found. Run preprocess first: {dataset_file}")
    validate_dataset_splits(dataset_dir, dataset_file)
    expected_dataset_signature = compute_dataset_signature(dataset_dir, dataset_file, args.feature_list, args.kernel)

    print("Running BRepNet five-seed comparison.", flush=True)
    print(f"Seeds: {seeds}", flush=True)
    print(f"Dataset file: {dataset_file}", flush=True)
    for index, seed in enumerate(seeds, start=1):
        run_dir = Path(args.output_root) / args.dataset / f"{args.experiment_name}_seed{seed}"
        state = resolve_five_seed_run_state(run_dir, expected_dataset_signature)
        if args.overwrite_output:
            state = "fresh"
        if state == "complete":
            print(f"\n===== BRepNet seed {seed} ({index}/5): complete, skipping training =====", flush=True)
            continue

        command = build_five_seed_single_run_command(args, seed)
        if state == "resume":
            command.append("--resume")
        elif args.overwrite_output or (state == "fresh" and run_dir.exists()):
            command.append("--overwrite_output")
        else:
            command.append("--keep_existing_output")

        print(f"\n===== BRepNet seed {seed} ({index}/5): state={state} =====", flush=True)
        result = subprocess.run(command, cwd=str(Path(__file__).resolve().parent))
        if result.returncode != 0:
            raise RuntimeError(f"BRepNet seed {seed} failed with exit code {result.returncode}")
    return write_five_seed_summary(args, seeds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=5e-4)  #1e-3  5e-4
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--num_layers", type=int, default=5)
    parser.add_argument("--num_mlp_layers", type=int, default=2)
    parser.add_argument("--num_filters", type=int, default=84)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument(
        "--require_cuda",
        action="store_true",
        help="Fail immediately if the selected PyTorch environment cannot use CUDA.",
    )
    parser.add_argument("--max_train_batches", type=int, default=0)
    parser.add_argument("--max_eval_batches", type=int, default=0)
    parser.add_argument(
        "--progress_interval_sec",
        type=float,
        default=60.0,
        help="Print train/eval batch progress at least this often.",
    )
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
    parser.add_argument("--dataset", default="brepnet_step_native")
    parser.add_argument("--experiment_name", default="brepnet_step_native_10k")
    parser.add_argument("--label_class_num", type=int, default=13)
    parser.add_argument(
        "--selection_metric",
        default="val_overall_accuracy",
        choices=["val_overall_accuracy", "val_mean_class_accuracy", "val_f1_score"],
    )
    parser.add_argument(
        "--overwrite_output",
        action="store_true",
        help="Delete an existing run directory and start training from scratch.",
    )
    parser.add_argument(
        "--keep_existing_output",
        action="store_false",
        dest="overwrite_output",
        help="Keep an existing run directory instead of deleting it before training.",
    )
    parser.set_defaults(overwrite_output=False)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--dataset_dir",
        default=str(Path(__file__).resolve().parents[2] / 'data' / 'brepnet_step_native' / 'datasets'),
    )
    parser.add_argument(
        "--dataset_file",
        default=str(Path(__file__).resolve().parents[2] / 'data' / 'brepnet_step_native' / 'datasets' / 'step_dataset.json'),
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
        "--output_root",
        default=str(Path(__file__).resolve().parents[2] / 'data' / 'training_results'),
    )
    parser.add_argument(
        "--run_five_seeds",
        action="store_true",
        help="Run five complete BRepNet trainings with different seeds and report test mean +/- std.",
    )
    parser.add_argument(
        "--five_seed_values",
        default="",
        help="Optional comma-separated five seeds. Default: seed, seed+1, ..., seed+4.",
    )
    args = parser.parse_args()

    if args.run_five_seeds:
        run_five_seed_experiments(args)
        sys.exit(0)

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print_device_info(device)
    if args.require_cuda and device.type != "cuda":
        raise RuntimeError(
            "CUDA was required but this interpreter is using a CPU-only PyTorch build. "
            f"Python: {sys.executable}; PyTorch: {torch.__version__}; torch.version.cuda={torch.version.cuda}. "
            "Select a Python environment with a CUDA-enabled PyTorch build."
        )

    dataset_dir = Path(args.dataset_dir)
    dataset_file = Path(args.dataset_file)
    if not dataset_file.exists():
        raise FileNotFoundError(f"Dataset file not found. Run preprocess first: {dataset_file}")
    split_counts = validate_dataset_splits(dataset_dir, dataset_file)
    dataset_signature = compute_dataset_signature(dataset_dir, dataset_file, args.feature_list, args.kernel)
    ensure_cache_matches_dataset(dataset_dir, dataset_signature)

    run_dir = Path(args.output_root) / args.dataset / f"{args.experiment_name}_seed{args.seed}"
    resolve_run_mode(run_dir, args)

    face_dim, edge_dim, coedge_dim = infer_feature_dims(dataset_file)
    if not args.resume:
        save_json(run_dir / "config.json", {**vars(args), "face_feature_dim": face_dim, "edge_feature_dim": edge_dim, "coedge_feature_dim": coedge_dim})
        save_json(
            run_dir / "dataset_paths.json",
            {
                "dataset_dir": str(dataset_dir),
                "dataset_file": str(dataset_file),
                "feature_list": str(args.feature_list),
                "kernel": str(args.kernel),
                "uses_symmetry_prior": False,
                "model": "BRepNet",
                "paper": "BRepNet: A topological message passing system for solid models",
                "source": "STEP preprocessing to native BRepNet NPZ",
                "split_counts": split_counts,
                "dataset_signature": dataset_signature,
            },
        )

    train_dataset, train_loader = build_loader(
        dataset_dir,
        dataset_file,
        args.kernel,
        args.feature_list,
        "training_set",
        args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_dataset, val_loader = build_loader(
        dataset_dir,
        dataset_file,
        args.kernel,
        args.feature_list,
        "validation_set",
        args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    test_dataset, test_loader = build_loader(
        dataset_dir,
        dataset_file,
        args.kernel,
        args.feature_list,
        "test_set",
        args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    model = NativeBRepNet(
        face_feature_dim=face_dim,
        edge_feature_dim=edge_dim,
        coedge_feature_dim=coedge_dim,
        num_classes=args.label_class_num,
        num_layers=args.num_layers,
        num_mlp_layers=args.num_mlp_layers,
        num_filters=args.num_filters,
        dropout=args.dropout,
    ).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    latest_checkpoint_path = run_dir / "latest_checkpoint.pth"
    history = load_history(run_dir / "epoch_metrics.json") if args.resume else []
    best_val_score = -1.0
    best_epoch = 0
    best_checkpoint_path = run_dir / "best_model.pth"
    start_epoch = 0

    if args.resume:
        checkpoint = torch.load(latest_checkpoint_path, map_location=device)
        validate_resume_protocol(checkpoint, args)
        if checkpoint.get("dataset_signature") != dataset_signature:
            raise RuntimeError(
                "Cannot resume because the BRepNet dataset has changed. "
                "Use --overwrite_output to start a fresh run on the new dataset."
            )
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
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
            model,
            optimizer,
            train_loader,
            device,
            args.label_class_num,
            max_batches=args.max_train_batches,
            progress_interval_sec=args.progress_interval_sec,
        )
        train_time = time.time() - train_start

        if args.skip_train_eval_metrics:
            train_eval_metrics = None
            train_eval_time = 0.0
        else:
            train_eval_start = time.time()
            train_eval_metrics = evaluate(
                model,
                train_loader,
                device,
                args.label_class_num,
                max_batches=args.max_eval_batches,
                progress_interval_sec=args.progress_interval_sec,
                progress_prefix="Train eval progress",
            )
            train_eval_time = time.time() - train_eval_start

        val_start = time.time()
        val_metrics = evaluate(
            model,
            val_loader,
            device,
            args.label_class_num,
            max_batches=args.max_eval_batches,
            progress_interval_sec=args.progress_interval_sec,
            progress_prefix="Valid progress",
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
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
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
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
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
    model.load_state_dict(final_model["model_state_dict"])

    if args.skip_train_eval_metrics:
        best_model_train_metrics = {"skipped": True, "reason": "train_eval_metrics_disabled"}
    else:
        best_model_train_metrics = evaluate(
            model,
            train_loader,
            device,
            args.label_class_num,
            max_batches=args.max_eval_batches,
            progress_interval_sec=args.progress_interval_sec,
            progress_prefix="Best model train eval progress",
        )
    test_metrics = evaluate(
        model,
        test_loader,
        device,
        args.label_class_num,
        max_batches=args.max_eval_batches,
        progress_interval_sec=args.progress_interval_sec,
        progress_prefix="Test progress",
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
    np.save(run_dir / "best_val_confusion_matrix.npy", np.array(final_model["val_metrics"]["confusion_matrix"]))

    print(
        "Test OA: {:.6f}, MCA: {:.6f}, F1: {:.6f}".format(
            test_metrics["overall_accuracy"],
            test_metrics["mean_class_accuracy"],
            test_metrics["f1_score"],
        )
    )
    print(f"Experiment metrics saved to {run_dir}")


if __name__ == "__main__":
    main()


