"""One-click runner for Hierarchical CADNet comparison experiments."""

import argparse
import csv
import json
import os
import numpy as np
import subprocess
import sys
import time
from pathlib import Path

from comparison_training.common import (
    batch_file_has_model_names,
    build_comparison_run_name,
    configure_windows_dll_paths,
    save_json,
    validate_normal_batch_completeness,
    validate_sub_batch_completeness,
)


# Direct-run configuration. Edit these values only if the experiment plan changes.
DATA_ROOT = Path(__file__).resolve().parents[2] / "data" / "hierarchical_cadnet_step_native"
OUTPUT_ROOT = Path(__file__).resolve().parents[2] / "data" / "training_results" / "hierarchical_cadnet"
CHECKPOINT_ROOT = Path(r"outputs/hiercadnet_checkpoints")
EPOCHS = 100
SEED = 1234
ALL_VARIANTS = ("edge", "adj", "sub")
DEFAULT_VARIANTS = ALL_VARIANTS
FIRST_EPOCH_STOP_VAL_OA = 1.0
HIGH_VAL_STOP_THRESHOLD = 1.0
HIGH_VAL_STOP_WITHIN_EPOCHS = 10
LEARNING_RATE = 5e-4
MODELS_PER_UPDATE = 64
MAX_EPOCHS_PER_PROCESS = 3


def run_command(command, env):
    print("\nRunning: %s\n" % " ".join(command), flush=True)
    result = subprocess.run(command, env=env)
    if result.returncode != 0:
        raise RuntimeError("Command failed with exit code %d: %s" % (result.returncode, command))


def parse_five_seed_values(seed_text, base_seed):
    if seed_text:
        seeds = [int(item.strip()) for item in seed_text.split(",") if item.strip()]
    else:
        seeds = [int(base_seed) + offset for offset in range(5)]
    if len(seeds) != 5:
        raise ValueError("--five_seed_values must contain exactly 5 seeds, got %d: %s" % (len(seeds), seeds))
    if len(set(seeds)) != 5:
        raise ValueError("--five_seed_values must contain 5 different seeds, got %s" % seeds)
    return seeds


def read_json(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def build_train_command(args, variant, seed):
    command = [
        sys.executable,
        "-m",
        "comparison_training.train_experiment",
        "--variant",
        variant,
        "--data_root",
        args.data_root,
        "--output_root",
        args.output_root,
        "--checkpoint_root",
        args.checkpoint_root,
        "--epochs",
        str(args.epochs),
        "--seed",
        str(seed),
        "--max_train_batches",
        str(args.max_train_batches),
        "--max_eval_batches",
        str(args.max_eval_batches),
        "--first_epoch_stop_val_oa",
        str(args.first_epoch_stop_val_oa),
        "--high_val_stop_threshold",
        str(args.high_val_stop_threshold),
        "--high_val_stop_within_epochs",
        str(args.high_val_stop_within_epochs),
        "--learning_rate",
        str(args.learning_rate),
        "--models_per_update",
        str(args.models_per_update),
        "--max_epochs_per_process",
        str(args.max_epochs_per_process),
    ]
    if args.skip_train_eval_metrics:
        command.append("--skip_train_eval_metrics")
    else:
        command.append("--run_train_eval_metrics")
    return command


def run_variant_seed(args, env, variant, seed, variant_index=None, variant_total=None, seed_index=None, seed_total=None):
    run_dir = Path(args.output_root) / build_comparison_run_name(
        variant,
        seed,
        args.models_per_update,
        args.learning_rate,
    )
    completed_path = run_dir / "completed.json"
    launches = 0
    max_launches = args.epochs + 2
    force_fresh_pending = bool(args.fresh)
    while force_fresh_pending or not completed_path.exists():
        command = build_train_command(args, variant, seed)
        if force_fresh_pending:
            command.append("--fresh")
        print(
            "\n===== Hierarchical-CADNet %s seed %d"
            " | variant %s/%s | seed loop %s/%s | launch %d ====="
            % (
                variant,
                seed,
                variant_index if variant_index is not None else "?",
                variant_total if variant_total is not None else "?",
                seed_index if seed_index is not None else "?",
                seed_total if seed_total is not None else "?",
                launches + 1,
            ),
            flush=True,
        )
        run_command(command, env)
        force_fresh_pending = False
        launches += 1
        if launches > max_launches:
            raise RuntimeError(
                "Exceeded %d launches for %s seed %d without completed.json: %s"
                % (max_launches, variant, seed, completed_path)
            )
    if not completed_path.exists():
        raise RuntimeError("Missing completed.json after %s seed %d training: %s" % (variant, seed, completed_path))
    return run_dir


def summarize_variant(args, variant, seeds):
    summary_dir = Path(args.output_root) / (
        "hierarchical_cadnet_%s_bs%d_lr%.0e_five_seed_summary"
        % (variant, args.models_per_update, args.learning_rate)
    )
    summary_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for seed in seeds:
        run_dir = Path(args.output_root) / build_comparison_run_name(
            variant,
            seed,
            args.models_per_update,
            args.learning_rate,
        )
        summary_path = run_dir / "summary.json"
        if not summary_path.exists():
            raise FileNotFoundError("Missing seed summary after training: %s" % summary_path)
        summary = read_json(summary_path)
        test_metrics = summary["test_metrics"]
        rows.append(
            {
                "variant": variant,
                "seed": seed,
                "run_dir": str(run_dir),
                "best_epoch": summary.get("best_epoch"),
                "best_val_score": summary.get("best_val_score"),
                "stop_reason": summary.get("stop_reason"),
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
        "variant",
        "seed",
        "run_dir",
        "best_epoch",
        "best_val_score",
        "stop_reason",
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

    payload = {
        "variant": variant,
        "model": "Hierarchical-CADNet",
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
    save_json(json_path, payload)
    print(
        "Hierarchical-CADNet %s five-seed test metrics: OA=%s, MCA=%s, F1=%s"
        % (
            variant,
            payload["report_metrics"]["OA"],
            payload["report_metrics"]["MCA"],
            payload["report_metrics"]["F1"],
        ),
        flush=True,
    )
    return payload


def write_all_variant_summary(args, variant_summaries):
    summary_dir = Path(args.output_root) / "hierarchical_cadnet_all_variants_five_seed_summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for summary in variant_summaries:
        rows.append(
            {
                "variant": summary["variant"],
                "test_loss": summary["report_metrics"]["loss"],
                "test_overall_accuracy": summary["report_metrics"]["OA"],
                "test_mean_class_accuracy": summary["report_metrics"]["MCA"],
                "test_f1_score": summary["report_metrics"]["F1"],
            }
        )

    csv_path = summary_dir / "all_variants_five_seed_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "variant",
                "test_loss",
                "test_overall_accuracy",
                "test_mean_class_accuracy",
                "test_f1_score",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    payload = {
        "model": "Hierarchical-CADNet",
        "data_root": args.data_root,
        "output_root": args.output_root,
        "variants": [summary["variant"] for summary in variant_summaries],
        "variant_summaries": variant_summaries,
        "report_rows": rows,
    }
    json_path = summary_dir / "all_variants_five_seed_summary.json"
    save_json(json_path, payload)
    return payload


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default=str(DATA_ROOT))
    parser.add_argument("--output_root", default=str(OUTPUT_ROOT))
    parser.add_argument(
        "--checkpoint_root",
        default=str(CHECKPOINT_ROOT),
        help="Short TensorFlow checkpoint root used to avoid Windows path-length failures.",
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--five_seed_values",
        default="",
        help="Optional comma-separated five seeds. Default: seed, seed+1, ..., seed+4.",
    )
    parser.add_argument("--variants", nargs="+", choices=ALL_VARIANTS, default=list(DEFAULT_VARIANTS))
    parser.add_argument("--max_train_batches", type=int, default=0)
    parser.add_argument("--max_eval_batches", type=int, default=0)
    parser.add_argument(
        "--skip_train_eval_metrics",
        action="store_true",
        default=True,
        help="Skip the extra eval-mode pass on the training split.",
    )
    parser.add_argument(
        "--run_train_eval_metrics",
        action="store_false",
        dest="skip_train_eval_metrics",
        help="Run the extra eval-mode pass on the training split.",
    )
    parser.add_argument("--first_epoch_stop_val_oa", type=float, default=FIRST_EPOCH_STOP_VAL_OA)
    parser.add_argument("--high_val_stop_threshold", type=float, default=HIGH_VAL_STOP_THRESHOLD)
    parser.add_argument("--high_val_stop_within_epochs", type=int, default=HIGH_VAL_STOP_WITHIN_EPOCHS)
    parser.add_argument("--learning_rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--models_per_update", type=int, default=MODELS_PER_UPDATE)
    parser.add_argument("--max_epochs_per_process", type=int, default=MAX_EPOCHS_PER_PROCESS)
    parser.add_argument("--fresh", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    seeds = parse_five_seed_values(args.five_seed_values, args.seed)
    configure_windows_dll_paths()
    env = os.environ.copy()
    env.pop("TF_GPU_ALLOCATOR", None)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    status_path = output_root / "all_experiments_status.json"
    status = {
        "variants": args.variants,
        "seeds": seeds,
        "current": None,
        "completed": [],
        "failed": None,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    save_json(status_path, status)

    normal_batches = Path(args.data_root) / "batches"
    required = [normal_batches / ("%s_batches.h5" % split) for split in ("train", "val", "test")]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Normal batches are not ready. Finish preprocess_sheet_metal_10k.py first. Missing: %s" % missing
        )
    split_counts = validate_normal_batch_completeness(args.data_root)
    print("Normal batch completeness verified: %s" % split_counts, flush=True)

    variant_summaries = []
    try:
        variant_total = len(args.variants)
        seed_total = len(seeds)
        for variant_index, variant in enumerate(args.variants, start=1):
            status["current"] = variant
            save_json(status_path, status)
            print(
                "\n========== Hierarchical-CADNet variant %s/%s: %s =========="
                % (variant_index, variant_total, variant),
                flush=True,
            )
            if variant == "sub":
                sub_required = [
                    Path(args.data_root) / "sub_batches" / ("%s_sub_batches.h5" % split)
                    for split in ("train", "val", "test")
                ]
                command = [
                    sys.executable,
                    "-m",
                    "comparison_training.prepare_sub_batches",
                    "--data_root",
                    args.data_root,
                ]
                if args.fresh or any(not batch_file_has_model_names(path) for path in sub_required):
                    command.append("--overwrite")
                run_command(command, env)
                sub_counts = validate_sub_batch_completeness(args.data_root)
                print("Sub batch completeness verified: %s" % sub_counts, flush=True)

            for seed_index, seed in enumerate(seeds, start=1):
                status["current"] = {
                    "variant": variant,
                    "variant_index": variant_index,
                    "variant_total": variant_total,
                    "seed": seed,
                    "seed_index": seed_index,
                    "seed_total": seed_total,
                }
                save_json(status_path, status)
                print(
                    "\n----- Five-seed loop %d/%d for %s: seed %d -----"
                    % (seed_index, seed_total, variant, seed),
                    flush=True,
                )
                run_dir = run_variant_seed(
                    args,
                    env,
                    variant,
                    seed,
                    variant_index=variant_index,
                    variant_total=variant_total,
                    seed_index=seed_index,
                    seed_total=seed_total,
                )
                status["completed"].append(
                    {
                        "variant": variant,
                        "variant_index": variant_index,
                        "variant_total": variant_total,
                        "seed": seed,
                        "seed_index": seed_index,
                        "seed_total": seed_total,
                        "run_dir": str(run_dir),
                    }
                )
                save_json(status_path, status)

            variant_summary = summarize_variant(args, variant, seeds)
            variant_summaries.append(variant_summary)
            status.setdefault("variant_summaries", {})[variant] = variant_summary["report_metrics"]
            save_json(status_path, status)
    except Exception as exc:
        status["failed"] = {"current": status["current"], "error": repr(exc)}
        save_json(status_path, status)
        raise

    all_summary = write_all_variant_summary(args, variant_summaries)
    status["current"] = None
    status["all_variants_summary"] = str(
        Path(args.output_root)
        / "hierarchical_cadnet_all_variants_five_seed_summary"
        / "all_variants_five_seed_summary.json"
    )
    status["report_rows"] = all_summary["report_rows"]
    status["completed_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save_json(status_path, status)
    print("All requested Hierarchical CADNet experiments completed.")


if __name__ == "__main__":
    main()


