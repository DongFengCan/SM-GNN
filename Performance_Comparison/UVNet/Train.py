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
import warnings
from pathlib import Path

os.environ.setdefault("DGLBACKEND", "pytorch")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")
os.environ["PYTHONWARNINGS"] = "ignore::FutureWarning"
warnings.simplefilter("ignore", FutureWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import dgl
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from dgl.data.utils import load_graphs
from sklearn.metrics import confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset

from models import UVNetSegmenterNative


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


def bounding_box_uvgrid(inp):
    points = inp[..., :3].reshape((-1, 3))
    mask = inp[..., 6].reshape(-1)
    points_inside_faces = mask == 1
    points = points[points_inside_faces, :]
    if points.numel() == 0:
        points = inp[..., :3].reshape((-1, 3))
    mins = points.min(dim=0).values
    maxs = points.max(dim=0).values
    return mins, maxs


def center_and_scale_graph(graph):
    node_uv = graph.ndata["x"].float()
    edge_uv = graph.edata["x"].float()

    bbox_min, bbox_max = bounding_box_uvgrid(node_uv)
    diag = bbox_max - bbox_min
    scale = 2.0 / torch.clamp(diag.max(), min=1e-8)
    center = 0.5 * (bbox_min + bbox_max)

    node_uv[..., :3] = (node_uv[..., :3] - center) * scale
    edge_uv[..., :3] = (edge_uv[..., :3] - center) * scale

    graph.ndata["x"] = node_uv
    graph.edata["x"] = edge_uv
    graph.ndata["y"] = graph.ndata["y"].long()
    return graph


class UVNetGraphDataset(Dataset):
    def __init__(self, graphs_root, split, center_and_scale=True):
        self.graph_dir = Path(graphs_root) / split
        if not self.graph_dir.exists():
            raise FileNotFoundError(f"Graph split directory not found: {self.graph_dir}")
        self.files = sorted(self.graph_dir.glob("*.bin"))
        self.center_and_scale = center_and_scale
        if not self.files:
            raise FileNotFoundError(f"No UV-Net graph .bin files found in {self.graph_dir}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        file_path = self.files[index]
        graph = load_graphs(str(file_path))[0][0]
        if self.center_and_scale:
            graph = center_and_scale_graph(graph)
        else:
            graph.ndata["x"] = graph.ndata["x"].float()
            graph.edata["x"] = graph.edata["x"].float()
            graph.ndata["y"] = graph.ndata["y"].long()
        return {"graph": graph, "filename": file_path.stem}


def collate_graphs(batch):
    return {
        "graph": dgl.batch([sample["graph"] for sample in batch]),
        "filename": [sample["filename"] for sample in batch],
    }


def prepare_graph(graph, device):
    graph = graph.to(device)
    face_uv = graph.ndata["x"]
    edge_uv = graph.edata["x"]
    if face_uv.dim() == 4 and face_uv.shape[-1] == 7:
        graph.ndata["x"] = face_uv.permute(0, 3, 1, 2).contiguous()
    if edge_uv.dim() == 3 and edge_uv.shape[-1] == 6:
        graph.edata["x"] = edge_uv.permute(0, 2, 1).contiguous()
    graph.ndata["y"] = graph.ndata["y"].long()
    return graph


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


def train_one_epoch(model, optimizer, loader, device, class_num, max_batches=0, grad_accum_steps=1):
    model.train()
    all_labels = []
    all_preds = []
    total_loss = 0.0
    total_faces = 0
    optimizer_steps = 0
    pending_backward_steps = 0

    grad_accum_steps = max(1, int(grad_accum_steps))
    optimizer.zero_grad(set_to_none=True)
    for batch_index, batch in enumerate(loader):
        if max_batches and batch_index >= max_batches:
            break

        graph = prepare_graph(batch["graph"], device)
        labels = graph.ndata["y"]

        logits = model(graph)
        raw_loss = F.cross_entropy(logits, labels)
        loss = raw_loss / grad_accum_steps
        loss.backward()
        pending_backward_steps += 1

        if pending_backward_steps >= grad_accum_steps:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            optimizer_steps += 1
            pending_backward_steps = 0

        face_count = int(labels.numel())
        total_loss += float(raw_loss.item()) * face_count
        total_faces += face_count

        preds = logits.argmax(dim=1).detach().cpu().numpy()
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.detach().cpu().numpy().tolist())

        del graph, labels, logits, loss, raw_loss

    if pending_backward_steps > 0:
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        optimizer_steps += 1

    avg_loss = total_loss / total_faces if total_faces > 0 else 0.0
    metrics = collect_metrics(all_labels, all_preds, avg_loss, class_num)
    metrics["predict_loss"] = avg_loss
    metrics["consistency_loss"] = 0.0
    metrics["optimizer_steps"] = optimizer_steps
    return metrics


@torch.no_grad()
def evaluate(model, loader, device, class_num, max_batches=0):
    model.eval()
    all_labels = []
    all_preds = []
    total_loss = 0.0
    total_faces = 0

    for batch_index, batch in enumerate(loader):
        if max_batches and batch_index >= max_batches:
            break

        graph = prepare_graph(batch["graph"], device)
        labels = graph.ndata["y"]
        logits = model(graph)
        loss = F.cross_entropy(logits, labels)

        face_count = int(labels.numel())
        total_loss += float(loss.item()) * face_count
        total_faces += face_count

        preds = logits.argmax(dim=1).detach().cpu().numpy()
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.detach().cpu().numpy().tolist())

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


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_history(path):
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def validate_resume_protocol(checkpoint, args):
    saved_args = checkpoint.get("args", {})
    saved_batch_size = int(saved_args.get("batch_size", getattr(args, "batch_size")))
    saved_grad_accum_steps = int(saved_args.get("grad_accum_steps", 1))
    current_effective_batch = int(args.batch_size) * max(1, int(args.grad_accum_steps))
    saved_effective_batch = saved_batch_size * max(1, saved_grad_accum_steps)
    if saved_effective_batch != current_effective_batch:
        raise RuntimeError(
            "Cannot resume with a different effective batch size: "
            f"checkpoint={saved_effective_batch} "
            f"(batch_size={saved_batch_size}, grad_accum_steps={saved_grad_accum_steps}), "
            f"current={current_effective_batch} "
            f"(batch_size={args.batch_size}, grad_accum_steps={args.grad_accum_steps}). "
            "Start a fresh aligned comparison run."
        )
    for name in (
        "lr",
        "weight_decay",
        "crv_in_channels",
        "crv_emb_dim",
        "srf_emb_dim",
        "graph_emb_dim",
        "dropout",
        "label_class_num",
        "no_center_and_scale",
    ):
        if saved_args.get(name) != getattr(args, name):
            raise RuntimeError(
                f"Cannot resume with a different {name}: checkpoint={saved_args.get(name)}, current={getattr(args, name)}. "
                "Start a fresh aligned comparison run."
            )


def compute_dataset_signature(graphs_root):
    graphs_root = Path(graphs_root)
    records = []
    for split in ("train", "val", "test"):
        for path in sorted((graphs_root / split).glob("*.bin")):
            stat = path.stat()
            records.append((split, path.name, stat.st_size, stat.st_mtime_ns))
    if not records:
        raise RuntimeError(f"No UV-Net graph files were found under {graphs_root}")
    payload = json.dumps(records, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def read_saved_dataset_signature(run_dir):
    dataset_paths_path = Path(run_dir) / "dataset_paths.json"
    if not dataset_paths_path.exists():
        return None
    try:
        with dataset_paths_path.open("r", encoding="utf-8") as f:
            return json.load(f).get("dataset_signature")
    except (OSError, ValueError, TypeError):
        return None


def unique_suffixed_run_dir(run_dir, marker):
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    suffixed_run_dir = run_dir.with_name(f"{run_dir.name}_{marker}_{timestamp}")
    suffix = 1
    while suffixed_run_dir.exists():
        suffixed_run_dir = run_dir.with_name(f"{run_dir.name}_{marker}_{timestamp}_{suffix}")
        suffix += 1
    return suffixed_run_dir


def archive_stale_run(run_dir):
    archived_run_dir = unique_suffixed_run_dir(run_dir, "stale_dataset")
    run_dir.rename(archived_run_dir)
    print(f"Dataset changed; archived the previous run at {archived_run_dir}.")
    return archived_run_dir


def prepare_fresh_run_directory(run_dir, reason):
    fallback_run_dir = unique_suffixed_run_dir(run_dir, "fresh_dataset")
    fallback_run_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"{reason} Keeping the existing directory untouched and starting a fresh run at {fallback_run_dir}."
    )
    return fallback_run_dir


def validate_graph_splits(graphs_root):
    graphs_root = Path(graphs_root)
    split_files = {
        split: {path.stem for path in (graphs_root / split).glob("*.bin")}
        for split in ("train", "val", "test")
    }
    for split, names in split_files.items():
        if not names:
            raise RuntimeError(f"UV-Net {split} split is empty: {graphs_root / split}")
    overlaps = {
        "train_val": sorted(split_files["train"] & split_files["val"]),
        "train_test": sorted(split_files["train"] & split_files["test"]),
        "val_test": sorted(split_files["val"] & split_files["test"]),
    }
    if any(overlaps.values()):
        raise RuntimeError(f"UV-Net data leakage detected between splits: {overlaps}")

    manifest_path = graphs_root.parent / "uvnet_dataset_manifest.json"
    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        expected = manifest.get("split_counts", {})
        actual = {split: len(names) for split, names in split_files.items()}
        if expected and actual != expected:
            raise RuntimeError(
                f"UV-Net graph counts do not match preprocessing manifest: expected={expected}, actual={actual}"
            )
        expected_stems = manifest.get("split_stems", {})
        for split, stems in expected_stems.items():
            if set(stems) != split_files[split]:
                raise RuntimeError(
                    f"UV-Net {split} graph filenames do not match the preprocessing manifest."
                )
    return {split: len(names) for split, names in split_files.items()}


def resolve_run_mode(run_dir, args, dataset_signature):
    run_dir = Path(run_dir)
    latest_checkpoint_path = run_dir / "latest_checkpoint.pth"
    if args.resume and args.overwrite_output:
        raise ValueError("--resume and --overwrite_output cannot be used together.")

    if run_dir.exists() and args.overwrite_output:
        try:
            shutil.rmtree(run_dir)
        except OSError as error:
            run_dir = prepare_fresh_run_directory(
                run_dir,
                f"Could not remove {run_dir} ({error}).",
            )
        args.resume = False
    elif run_dir.exists():
        saved_signature = read_saved_dataset_signature(run_dir)
        dataset_changed = saved_signature != dataset_signature
        if dataset_changed:
            try:
                archive_stale_run(run_dir)
                run_dir.mkdir(parents=True, exist_ok=True)
            except OSError as error:
                run_dir = prepare_fresh_run_directory(
                    run_dir,
                    f"Dataset changed, but could not archive {run_dir} ({error}).",
                )
            args.resume = False
        elif args.resume:
            if not latest_checkpoint_path.exists():
                raise FileNotFoundError(f"Resume requested, but checkpoint not found: {latest_checkpoint_path}")
        elif latest_checkpoint_path.exists():
            args.resume = True
            print(f"Existing interrupted run detected; automatically resuming from {latest_checkpoint_path}.")
        else:
            raise FileExistsError(
                f"Run directory exists but has no latest checkpoint: {run_dir}. "
                "Use --overwrite_output to start a fresh run, or choose another experiment name."
            )

    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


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
        "-u",
        str(script_path),
        "--seed", str(seed),
        "--epochs", str(args.epochs),
        "--lr", str(args.lr),
        "--weight_decay", str(args.weight_decay),
        "--crv_in_channels", str(args.crv_in_channels),
        "--crv_emb_dim", str(args.crv_emb_dim),
        "--srf_emb_dim", str(args.srf_emb_dim),
        "--graph_emb_dim", str(args.graph_emb_dim),
        "--dropout", str(args.dropout),
        "--batch_size", str(args.batch_size),
        "--grad_accum_steps", str(args.grad_accum_steps),
        "--num_workers", str(args.num_workers),
        "--max_train_batches", str(args.max_train_batches),
        "--max_eval_batches", str(args.max_eval_batches),
        "--dataset", args.dataset,
        "--experiment_name", args.experiment_name,
        "--label_class_num", str(args.label_class_num),
        "--selection_metric", args.selection_metric,
        "--graphs_root", args.graphs_root,
        "--output_root", args.output_root,
    ]
    if args.skip_train_eval_metrics:
        command.append("--skip_train_eval_metrics")
    else:
        command.append("--run_train_eval_metrics")
    if args.no_center_and_scale:
        command.append("--no_center_and_scale")
    return command


def should_echo_child_log_line(line):
    prefixes = (
        "Training device:",
        "PyTorch version:",
        "CUDA available:",
        "PyTorch CUDA version:",
        "GPU name:",
        "GPU total memory:",
        "cuDNN enabled:",
        "Mini-batch size:",
        "Resumed from epoch",
        "------- Epoch",
        "Train loss:",
        "Valid loss:",
        "Train epoch time:",
        "Train eval time:",
        "Valid epoch time:",
        "Estimated remaining training time:",
        "Best model saved",
        "Best validation epoch:",
        "Total training time:",
        "Test OA:",
        "Experiment metrics saved to",
    )
    return line.startswith(prefixes)


def run_child_with_compact_console_log(command, cwd, log_path):
    with log_path.open("a", encoding="utf-8") as log_handle:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        for line in process.stdout:
            log_handle.write(line)
            log_handle.flush()
            clean_line = line.rstrip()
            if should_echo_child_log_line(clean_line):
                print(clean_line, flush=True)
        return process.wait()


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
        "graphs_root": args.graphs_root,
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
        "UV-Net five-seed test metrics: "
        f"OA={summary_payload['report_metrics']['OA']}, "
        f"MCA={summary_payload['report_metrics']['MCA']}, "
        f"F1={summary_payload['report_metrics']['F1']}",
        flush=True,
    )
    return summary_payload


def run_five_seed_experiments(args):
    seeds = parse_five_seed_values(args.five_seed_values, args.seed)
    split_counts = validate_graph_splits(args.graphs_root)
    expected_dataset_signature = compute_dataset_signature(args.graphs_root)

    print("Running UV-Net five-seed comparison.", flush=True)
    print(f"Seeds: {seeds}", flush=True)
    print(f"Graphs root: {args.graphs_root}", flush=True)
    print(f"Split counts: {split_counts}", flush=True)

    for index, seed in enumerate(seeds, start=1):
        run_dir = Path(args.output_root) / args.dataset / f"{args.experiment_name}_seed{seed}"
        state = resolve_five_seed_run_state(run_dir, expected_dataset_signature)
        if args.overwrite_output:
            state = "fresh"
        if state == "complete":
            print(f"\n===== UV-Net seed {seed} ({index}/5): complete, skipping training =====", flush=True)
            continue

        command = build_five_seed_single_run_command(args, seed)
        if state == "resume":
            command.append("--resume")
        elif args.overwrite_output or (state == "fresh" and run_dir.exists()):
            command.append("--overwrite_output")
        else:
            command.append("--keep_existing_output")

        print(f"\n===== UV-Net seed {seed} ({index}/5): state={state} =====", flush=True)
        if args.stream_child_output:
            result = subprocess.run(command, cwd=str(Path(__file__).resolve().parent))
            if result.returncode != 0:
                raise RuntimeError(f"UV-Net seed {seed} failed with exit code {result.returncode}")
        else:
            log_dir = Path(args.output_root) / args.dataset / "five_seed_logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            log_path = log_dir / f"{args.experiment_name}_seed{seed}.log"
            print(f"Child training log: {log_path}", flush=True)
            with log_path.open("a", encoding="utf-8") as log_handle:
                log_handle.write("\n\n===== UV-Net seed %s (%s/5): state=%s =====\n" % (seed, index, state))
                log_handle.flush()
            returncode = run_child_with_compact_console_log(
                command,
                cwd=str(Path(__file__).resolve().parent),
                log_path=log_path,
            )
            if returncode != 0:
                raise RuntimeError(f"UV-Net seed {seed} failed with exit code {returncode}")

    return write_five_seed_summary(args, seeds)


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


def build_loader(graphs_root, split, batch_size, shuffle, num_workers, center_and_scale):
    dataset = UVNetGraphDataset(graphs_root, split, center_and_scale=center_and_scale)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_graphs,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
    )
    return dataset, loader


def main():
    parser = argparse.ArgumentParser("Train UV-Net on STEP-preprocessed native DGL graphs")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=5e-4)   #5e-4  1e-3
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--crv_in_channels", type=int, default=6)
    parser.add_argument("--crv_emb_dim", type=int, default=64)
    parser.add_argument("--srf_emb_dim", type=int, default=64)
    parser.add_argument("--graph_emb_dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument(
        "--grad_accum_steps",
        type=int,
        default=4,
        help="Accumulate this many mini-batches before optimizer.step(); default 16*4 keeps effective batch size 64.",
    )
    parser.add_argument("--num_workers", type=int, default=0)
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
    parser.add_argument("--no_center_and_scale", action="store_true")
    parser.add_argument("--dataset", default="uvnet_step_native")
    parser.add_argument("--experiment_name", default="uvnet_step_native_10k")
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
        "--graphs_root",
        default=str(Path(__file__).resolve().parents[2] / 'data' / 'uvnet_step_native' / 'graphs'),
    )
    parser.add_argument(
        "--output_root",
        default=str(Path(__file__).resolve().parents[2] / 'data' / 'training_results'),
    )
    parser.add_argument(
        "--run_five_seeds",
        action="store_true",
        help="Run five complete UV-Net trainings with different seeds and report test mean +/- std.",
    )
    parser.add_argument(
        "--five_seed_values",
        default="",
        help="Optional comma-separated five seeds. Default: seed, seed+1, ..., seed+4.",
    )
    parser.add_argument(
        "--stream_child_output",
        action="store_true",
        help="Stream five-seed child-process logs to the console. By default logs are written to files for PyCharm stability.",
    )
    args = parser.parse_args()

    if args.run_five_seeds:
        run_five_seed_experiments(args)
        sys.exit(0)

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print_device_info(device)
    print(
        f"Mini-batch size: {args.batch_size}; grad accumulation steps: {args.grad_accum_steps}; "
        f"effective batch size: {args.batch_size * max(1, args.grad_accum_steps)}"
    )

    run_dir = Path(args.output_root) / args.dataset / f"{args.experiment_name}_seed{args.seed}"
    split_counts = validate_graph_splits(args.graphs_root)
    dataset_signature = compute_dataset_signature(args.graphs_root)
    run_dir = resolve_run_mode(run_dir, args, dataset_signature)

    if not args.resume:
        save_json(run_dir / "config.json", vars(args))
        save_json(
            run_dir / "dataset_paths.json",
            {
                "graphs_root": str(args.graphs_root),
                "train_graph_dir": str(Path(args.graphs_root) / "train"),
                "val_graph_dir": str(Path(args.graphs_root) / "val"),
                "test_graph_dir": str(Path(args.graphs_root) / "test"),
                "uses_symmetry_prior": False,
                "model": "UV-Net",
                "paper": "UV-Net: Learning from Boundary Representations",
                "source": "STEP preprocessing to native DGL face-adjacency graphs",
                "split_counts": split_counts,
                "dataset_signature": dataset_signature,
            },
        )

    center_and_scale = not args.no_center_and_scale
    train_dataset, train_loader = build_loader(
        args.graphs_root,
        "train",
        args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        center_and_scale=center_and_scale,
    )
    val_dataset, val_loader = build_loader(
        args.graphs_root,
        "val",
        args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        center_and_scale=center_and_scale,
    )
    test_dataset, test_loader = build_loader(
        args.graphs_root,
        "test",
        args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        center_and_scale=center_and_scale,
    )

    model = UVNetSegmenterNative(
        num_classes=args.label_class_num,
        crv_in_channels=args.crv_in_channels,
        crv_emb_dim=args.crv_emb_dim,
        srf_emb_dim=args.srf_emb_dim,
        graph_emb_dim=args.graph_emb_dim,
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
        if not latest_checkpoint_path.exists():
            raise FileNotFoundError(f"Resume requested, but checkpoint not found: {latest_checkpoint_path}")
        checkpoint = torch.load(latest_checkpoint_path, map_location=device)
        validate_resume_protocol(checkpoint, args)
        if checkpoint.get("dataset_signature") != dataset_signature:
            raise RuntimeError(
                "Cannot resume because the UV-Net dataset has changed. "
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
            grad_accum_steps=args.grad_accum_steps,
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
            )
            train_eval_time = time.time() - train_eval_start

        val_start = time.time()
        val_metrics = evaluate(
            model,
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
        )
    test_metrics = evaluate(
        model,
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


