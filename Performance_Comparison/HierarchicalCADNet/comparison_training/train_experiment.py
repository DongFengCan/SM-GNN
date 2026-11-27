"""Train one Hierarchical CADNet face-classification comparison experiment."""

import argparse
import gc
import h5py
import os
import shutil
import time
from pathlib import Path

if os.environ.get("TF_GPU_ALLOCATOR") == "cuda_malloc_async":
    os.environ.pop("TF_GPU_ALLOCATOR", None)

from comparison_training.common import (
    configure_windows_dll_paths,
    validate_normal_batch_completeness,
    validate_sub_batch_completeness,
)

configure_windows_dll_paths()

import numpy as np
import tensorflow as tf

from comparison_training.common import (
    build_comparison_run_name,
    collect_metrics,
    compute_dataset_signature,
    load_history,
    save_epoch_metrics_csv,
    save_json,
    seed_everything,
)


VARIANTS = ("edge", "adj", "sub")
DEFAULT_CHECKPOINT_ROOT = Path(r"outputs/hiercadnet_checkpoints")
LATEST_CHECKPOINT_DIR = "l"
BEST_CHECKPOINT_DIR = "b"
LEGACY_LATEST_CHECKPOINT_DIR = "latest_checkpoint"
LEGACY_BEST_CHECKPOINT_DIR = "best_checkpoint"


def configure_tensorflow_gpu():
    devices = tf.config.list_physical_devices("GPU")
    for device in devices:
        try:
            tf.config.experimental.set_memory_growth(device, True)
        except RuntimeError:
            pass
    return devices


def create_checkpoint_manager(checkpoint, checkpoint_dir, max_to_keep=1):
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    return tf.train.CheckpointManager(checkpoint, str(checkpoint_dir), max_to_keep=max_to_keep)


def legacy_checkpoint_manager(checkpoint, checkpoint_dir, max_to_keep=1):
    checkpoint_dir = Path(checkpoint_dir)
    if not checkpoint_dir.exists() or not (checkpoint_dir / "checkpoint").exists():
        return None
    return tf.train.CheckpointManager(checkpoint, str(checkpoint_dir), max_to_keep=max_to_keep)


def latest_checkpoint_from(*managers):
    for manager in managers:
        if manager is not None and manager.latest_checkpoint:
            return manager.latest_checkpoint
    return None


def build_checkpoint_run_name(args):
    return "%s_s%d_bs%d_lr%.0e" % (
        args.variant,
        args.seed,
        args.models_per_update,
        args.learning_rate,
    )


def count_h5_batches(file_path):
    with h5py.File(file_path, "r") as handle:
        return len(handle.keys())


def make_input_signature(variant):
    matrix = tf.TensorSpec(shape=[None, None], dtype=tf.float32)
    if variant == "edge":
        return [
            tf.TensorSpec(shape=[None, 5], dtype=tf.float32),
            matrix,
            matrix,
            matrix,
            tf.TensorSpec(shape=[None, 4], dtype=tf.float32),
            matrix,
            matrix,
        ]
    return [
        tf.TensorSpec(shape=[None, 5], dtype=tf.float32),
        matrix,
        tf.TensorSpec(shape=[None, 4], dtype=tf.float32),
        matrix,
        matrix,
    ]


def make_compiled_steps(model, loss_fn, num_classes, variant):
    input_signature = [
        make_input_signature(variant),
        tf.TensorSpec(shape=[None], dtype=tf.int64),
    ]

    @tf.function(input_signature=input_signature, reduce_retracing=True)
    def train_step(inputs, labels):
        one_hot = tf.one_hot(labels, depth=num_classes)
        with tf.GradientTape() as tape:
            probabilities = model(inputs, training=True)
            loss = loss_fn(one_hot, probabilities)
        gradients = tape.gradient(loss, model.trainable_variables)
        return probabilities, loss, gradients

    @tf.function(input_signature=input_signature, reduce_retracing=True)
    def eval_step(inputs, labels):
        one_hot = tf.one_hot(labels, depth=num_classes)
        probabilities = model(inputs, training=False)
        loss = loss_fn(one_hot, probabilities)
        return probabilities, loss

    return train_step, eval_step


def resolve_variant(variant):
    if variant == "edge":
        from src.helper import dataloader_edge
        from src.network_edge import HierarchicalGCNN

        return HierarchicalGCNN, dataloader_edge
    if variant in ("adj", "sub"):
        from src.helper import dataloader_adj
        from src.network_adj import HierarchicalGCNN

        return HierarchicalGCNN, dataloader_adj
    raise ValueError("Unsupported variant: %s" % variant)


def resolve_dataset_paths(data_root, variant):
    data_root = Path(data_root)
    if variant == "sub":
        root = data_root / "sub_batches"
        suffix = "_sub_batches.h5"
    else:
        root = data_root / "batches"
        suffix = "_batches.h5"
    paths = {split: root / ("%s%s" % (split, suffix)) for split in ("train", "val", "test")}
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing input files: %s" % missing)
    return paths


def should_apply_gradient_update(accumulated_model_count, target_models, is_last_batch):
    return accumulated_model_count >= target_models or is_last_batch


def read_saved_dataset_signature(run_dir):
    dataset_paths_path = Path(run_dir) / "dataset_paths.json"
    if not dataset_paths_path.exists():
        return None
    try:
        import json

        with dataset_paths_path.open("r", encoding="utf-8") as handle:
            return json.load(handle).get("dataset_signature")
    except (OSError, ValueError, TypeError):
        return None


def archive_stale_run(run_dir):
    archived_run_dir = unique_suffixed_run_dir(run_dir, "stale_dataset")
    run_dir.rename(archived_run_dir)
    print("Dataset changed; archived the previous run at %s." % archived_run_dir, flush=True)
    return archived_run_dir


def unique_suffixed_run_dir(run_dir, marker):
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    suffixed_run_dir = run_dir.with_name("%s_%s_%s" % (run_dir.name, marker, timestamp))
    suffix = 1
    while suffixed_run_dir.exists():
        suffixed_run_dir = run_dir.with_name(
            "%s_%s_%s_%d" % (run_dir.name, marker, timestamp, suffix)
        )
        suffix += 1
    return suffixed_run_dir


def prepare_run_directory(run_dir, args, dataset_signature):
    run_dir = Path(run_dir)
    if args.fresh and run_dir.exists():
        try:
            shutil.rmtree(str(run_dir))
        except OSError as error:
            fallback_run_dir = unique_suffixed_run_dir(run_dir, "fresh_dataset")
            fallback_run_dir.mkdir(parents=True, exist_ok=True)
            print(
                "Could not remove %s (%s). Starting a fresh run at %s."
                % (run_dir, error, fallback_run_dir),
                flush=True,
            )
            return fallback_run_dir, True
    elif run_dir.exists():
        saved_signature = read_saved_dataset_signature(run_dir)
        if saved_signature != dataset_signature:
            try:
                archive_stale_run(run_dir)
                run_dir.mkdir(parents=True, exist_ok=True)
                return run_dir, True
            except OSError as error:
                fallback_run_dir = unique_suffixed_run_dir(run_dir, "fresh_dataset")
                fallback_run_dir.mkdir(parents=True, exist_ok=True)
                print(
                    "Dataset changed, but could not archive %s (%s). "
                    "Keeping it untouched and starting a fresh run at %s."
                    % (run_dir, error, fallback_run_dir),
                    flush=True,
                )
                return fallback_run_dir, True
    starting_fresh = args.fresh or not run_dir.exists()
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir, starting_fresh


def apply_accumulated_gradients(optimizer, variables, accumulated_gradients, accumulated_faces):
    averaged_gradients = [
        tf.clip_by_norm(gradient / float(accumulated_faces), 1.0) + 5e-4 * variable
        if gradient is not None
        else None
        for gradient, variable in zip(accumulated_gradients, variables)
    ]
    optimizer.apply_gradients(
        (gradient, variable)
        for gradient, variable in zip(averaged_gradients, variables)
        if gradient is not None
    )


def run_pass(
    model,
    dataloader,
    file_path,
    loss_fn,
    num_classes,
    training,
    optimizer=None,
    max_batches=0,
    models_per_update=64,
    pass_name="Pass",
    total_batches=None,
    progress_interval_batches=128,
    progress_interval_seconds=60,
    show_progress=False,
    train_step=None,
    eval_step=None,
):
    total_loss = 0.0
    total_faces = 0
    labels_total = []
    predictions_total = []
    accumulated_gradients = None
    accumulated_faces = 0
    accumulated_model_names = set()
    optimizer_steps = 0
    pass_start = time.time()
    last_progress_time = pass_start
    shown_total_batches = total_batches
    if max_batches and shown_total_batches:
        shown_total_batches = min(int(max_batches), int(shown_total_batches))
    elif max_batches:
        shown_total_batches = int(max_batches)

    batches = dataloader(str(file_path), include_model_names=training, shuffle=training)
    try:
        for batch_index, batch in enumerate(batches):
            if max_batches and batch_index >= max_batches:
                del batch
                break
            model_names = None
            gradients = None
            weighted_gradients = None
            tape = None
            if training:
                inputs, labels, model_names = batch
            else:
                inputs, labels = batch
            labels = np.asarray(labels, dtype=np.int64)

            if training:
                if train_step is not None:
                    probabilities, loss, gradients = train_step(inputs, labels)
                else:
                    one_hot = tf.one_hot(labels, depth=num_classes)
                    with tf.GradientTape() as tape:
                        probabilities = model(inputs, training=True)
                        loss = loss_fn(one_hot, probabilities)
                    gradients = tape.gradient(loss, model.trainable_variables)
                face_count = int(labels.size)
                weighted_gradients = [
                    gradient * float(face_count) if gradient is not None else None
                    for gradient in gradients
                ]
                if accumulated_gradients is None:
                    accumulated_gradients = weighted_gradients
                else:
                    accumulated_gradients = [
                        current + update
                        if current is not None and update is not None
                        else current
                        if current is not None
                        else update
                        for current, update in zip(accumulated_gradients, weighted_gradients)
                    ]
                accumulated_faces += face_count
                accumulated_model_names.update(model_names)
                if should_apply_gradient_update(len(accumulated_model_names), models_per_update, False):
                    apply_accumulated_gradients(
                        optimizer,
                        model.trainable_variables,
                        accumulated_gradients,
                        accumulated_faces,
                    )
                    optimizer_steps += 1
                    accumulated_gradients = None
                    accumulated_faces = 0
                    accumulated_model_names = set()
            else:
                if eval_step is not None:
                    probabilities, loss = eval_step(inputs, labels)
                else:
                    one_hot = tf.one_hot(labels, depth=num_classes)
                    probabilities = model(inputs, training=False)
                    loss = loss_fn(one_hot, probabilities)

            predictions = np.argmax(probabilities.numpy(), axis=1)
            count = int(labels.size)
            total_loss += float(loss.numpy()) * count
            total_faces += count
            labels_total.extend(labels.tolist())
            predictions_total.extend(predictions.tolist())

            del batch, inputs, labels, probabilities, loss, predictions
            if "one_hot" in locals():
                del one_hot
            if model_names is not None:
                del model_names
            if gradients is not None:
                del gradients
            if weighted_gradients is not None and weighted_gradients is not accumulated_gradients:
                del weighted_gradients
            if tape is not None:
                del tape
            if (batch_index + 1) % 64 == 0:
                gc.collect()
            batch_number = batch_index + 1
            now = time.time()
            should_print_progress = show_progress and (
                batch_number == 1
                or batch_number % max(1, int(progress_interval_batches)) == 0
                or now - last_progress_time >= float(progress_interval_seconds)
                or (shown_total_batches is not None and batch_number >= shown_total_batches)
            )
            if should_print_progress:
                elapsed = now - pass_start
                if shown_total_batches:
                    progress = min(100.0, 100.0 * float(batch_number) / float(shown_total_batches))
                    remaining_batches = max(0, int(shown_total_batches) - batch_number)
                    seconds_per_batch = elapsed / float(batch_number)
                    eta = format_duration(seconds_per_batch * remaining_batches)
                    print(
                        "%s progress: %d/%d batches (%.1f%%), elapsed %s, ETA %s"
                        % (
                            pass_name,
                            batch_number,
                            int(shown_total_batches),
                            progress,
                            format_duration(elapsed),
                            eta,
                        ),
                        flush=True,
                    )
                else:
                    print(
                        "%s progress: %d batches, elapsed %s"
                        % (pass_name, batch_number, format_duration(elapsed)),
                        flush=True,
                    )
                last_progress_time = now
    finally:
        close = getattr(batches, "close", None)
        if close is not None:
            close()
        del batches

    if training and accumulated_gradients is not None:
        apply_accumulated_gradients(
            optimizer,
            model.trainable_variables,
            accumulated_gradients,
            accumulated_faces,
        )
        optimizer_steps += 1
        accumulated_gradients = None
        accumulated_faces = 0
        accumulated_model_names = set()

    average_loss = total_loss / total_faces if total_faces else 0.0
    metrics = collect_metrics(labels_total, predictions_total, average_loss, num_classes)
    metrics["optimizer_steps"] = optimizer_steps
    del labels_total, predictions_total
    gc.collect()
    return metrics


def build_row(epoch, online, train_eval, validation, times):
    train_metrics = train_eval if train_eval is not None else online
    return {
        "epoch": epoch,
        "train_loss": train_metrics["loss"],
        "train_predict_loss": train_metrics["loss"],
        "train_consistency_loss": 0.0,
        "train_overall_accuracy": train_metrics["overall_accuracy"],
        "train_mean_class_accuracy": train_metrics["mean_class_accuracy"],
        "train_f1_score": train_metrics["f1_score"],
        "train_online_loss": online["loss"],
        "train_online_overall_accuracy": online["overall_accuracy"],
        "train_online_mean_class_accuracy": online["mean_class_accuracy"],
        "train_online_f1_score": online["f1_score"],
        "train_eval_loss": train_eval["loss"] if train_eval is not None else None,
        "train_eval_predict_loss": train_eval["loss"] if train_eval is not None else None,
        "train_eval_overall_accuracy": train_eval["overall_accuracy"] if train_eval is not None else None,
        "train_eval_mean_class_accuracy": train_eval["mean_class_accuracy"] if train_eval is not None else None,
        "train_eval_f1_score": train_eval["f1_score"] if train_eval is not None else None,
        "val_loss": validation["loss"],
        "val_predict_loss": validation["loss"],
        "val_consistency_loss": 0.0,
        "val_overall_accuracy": validation["overall_accuracy"],
        "val_mean_class_accuracy": validation["mean_class_accuracy"],
        "val_f1_score": validation["f1_score"],
        "train_optimizer_steps": online["optimizer_steps"],
        "train_time_sec": times["train"],
        "train_eval_time_sec": times["train_eval"],
        "val_time_sec": times["val"],
        "epoch_time_sec": times["epoch"],
    }


def should_stop_after_first_epoch(epoch, val_oa, threshold):
    return threshold < 1.0 and epoch == 0 and val_oa > threshold


def should_stop_from_history(history, threshold):
    return bool(history) and should_stop_after_first_epoch(
        epoch=int(history[0]["epoch"]),
        val_oa=float(history[0]["val_overall_accuracy"]),
        threshold=threshold,
    )


def should_stop_for_high_val_accuracy(epoch, val_oa, threshold, within_epochs):
    if within_epochs <= 0 or threshold >= 1.0:
        return False
    return epoch < within_epochs and val_oa >= threshold


def high_val_accuracy_stop_from_history(history, threshold, within_epochs):
    return any(
        should_stop_for_high_val_accuracy(
            epoch=int(row["epoch"]),
            val_oa=float(row["val_overall_accuracy"]),
            threshold=threshold,
            within_epochs=within_epochs,
        )
        for row in history
    )


def format_duration(seconds):
    seconds = max(0, int(round(float(seconds))))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return "%d h %d min %d sec" % (hours, minutes, seconds)
    return "%d min %d sec" % (minutes, seconds)


def format_epoch_summary(row):
    lines = []
    if row.get("train_eval_loss") is not None:
        lines.append(
            "Train eval loss: {:.6f}, OA: {:.6f}, MCA: {:.6f}, F1: {:.6f}".format(
                row["train_eval_loss"],
                row["train_eval_overall_accuracy"],
                row["train_eval_mean_class_accuracy"],
                row["train_eval_f1_score"],
            )
        )
    lines.extend(
        [
            "Train loss: {:.6f}, OA: {:.6f}, MCA: {:.6f}, F1: {:.6f}".format(
                row["train_online_loss"],
                row["train_online_overall_accuracy"],
                row["train_online_mean_class_accuracy"],
                row["train_online_f1_score"],
            ),
            "Valid loss: {:.6f}, OA: {:.6f}, MCA: {:.6f}, F1: {:.6f}".format(
                row["val_loss"],
                row["val_overall_accuracy"],
                row["val_mean_class_accuracy"],
                row["val_f1_score"],
            ),
            "Train epoch time: %d min %d sec"
            % (int(row["train_time_sec"] // 60), int(row["train_time_sec"] % 60)),
        ]
    )
    if row.get("train_eval_loss") is not None:
        lines.append(
            "Train eval time: %d min %d sec"
            % (int(row["train_eval_time_sec"] // 60), int(row["train_eval_time_sec"] % 60))
        )
    lines.append(
        "Valid epoch time: %d min %d sec"
        % (int(row["val_time_sec"] // 60), int(row["val_time_sec"] % 60))
    )
    return lines


def train(args):
    seed_everything(args.seed, tf)
    gpu_devices = configure_tensorflow_gpu()
    split_counts = validate_normal_batch_completeness(args.data_root)
    print("Normal batch completeness verified: %s" % split_counts, flush=True)
    if args.variant == "sub":
        sub_counts = validate_sub_batch_completeness(args.data_root)
        print("Sub batch completeness verified: %s" % sub_counts, flush=True)
    paths = resolve_dataset_paths(args.data_root, args.variant)
    batch_counts = {split: count_h5_batches(path) for split, path in paths.items()}
    print("Batch counts: %s" % batch_counts, flush=True)
    dataset_signature = compute_dataset_signature(paths)
    model_class, dataloader = resolve_variant(args.variant)
    run_dir = Path(args.output_root) / build_comparison_run_name(
        args.variant,
        args.seed,
        args.models_per_update,
        args.learning_rate,
    )

    run_dir, starting_fresh = prepare_run_directory(run_dir, args, dataset_signature)
    dataset_paths_path = run_dir / "dataset_paths.json"
    if dataset_paths_path.exists() and not args.fresh:
        import json

        with dataset_paths_path.open("r", encoding="utf-8") as handle:
            saved_dataset = json.load(handle)
        if saved_dataset.get("dataset_signature") != dataset_signature:
            raise RuntimeError(
                "Cannot resume because the Hierarchical-CADNet dataset has changed. "
                "Use --fresh to start a new run on the new dataset."
            )
    config_path = run_dir / "config.json"
    if config_path.exists() and not args.fresh:
        import json

        with config_path.open("r", encoding="utf-8") as handle:
            saved_config = json.load(handle)
        for name in (
            "variant",
            "num_classes",
            "num_layers",
            "units",
            "dropout_rate",
            "learning_rate",
            "models_per_update",
            "selection_metric",
            "first_epoch_stop_val_oa",
        ):
            if saved_config.get(name) != getattr(args, name):
                raise RuntimeError(
                    "Cannot resume with a different %s: saved=%s, current=%s. Use --fresh."
                    % (name, saved_config.get(name), getattr(args, name))
                )
    if (run_dir / "completed.json").exists() and not args.fresh:
        print("Experiment already completed: %s" % run_dir)
        return 0

    if starting_fresh:
        save_json(config_path, vars(args))
        save_json(
            dataset_paths_path,
            dict(
                {key: str(value) for key, value in paths.items()},
                dataset_signature=dataset_signature,
            ),
        )

    model = model_class(
        units=args.units,
        rate=args.dropout_rate,
        num_classes=args.num_classes,
        num_layers=args.num_layers,
    )
    optimizer = tf.keras.optimizers.Adam(learning_rate=args.learning_rate)
    loss_fn = tf.keras.losses.CategoricalCrossentropy()
    train_step, eval_step = make_compiled_steps(model, loss_fn, args.num_classes, args.variant)
    checkpoint = tf.train.Checkpoint(model=model, optimizer=optimizer)
    checkpoint_run_dir = Path(args.checkpoint_root) / build_checkpoint_run_name(args)
    latest_manager = create_checkpoint_manager(checkpoint, checkpoint_run_dir / LATEST_CHECKPOINT_DIR, max_to_keep=1)
    best_manager = create_checkpoint_manager(checkpoint, checkpoint_run_dir / BEST_CHECKPOINT_DIR, max_to_keep=1)
    run_latest_manager = legacy_checkpoint_manager(
        checkpoint, run_dir / LATEST_CHECKPOINT_DIR, max_to_keep=1
    )
    run_best_manager = legacy_checkpoint_manager(
        checkpoint, run_dir / BEST_CHECKPOINT_DIR, max_to_keep=1
    )
    legacy_latest_manager = legacy_checkpoint_manager(
        checkpoint, run_dir / LEGACY_LATEST_CHECKPOINT_DIR, max_to_keep=1
    )
    legacy_best_manager = legacy_checkpoint_manager(
        checkpoint, run_dir / LEGACY_BEST_CHECKPOINT_DIR, max_to_keep=1
    )

    history = load_history(run_dir / "epoch_metrics.json")
    state_path = run_dir / "training_state.json"
    latest_checkpoint_path = latest_checkpoint_from(latest_manager, run_latest_manager, legacy_latest_manager)
    state = {
        "next_epoch": 0,
        "best_epoch": -1,
        "best_val_score": -1.0,
        "dataset_signature": dataset_signature,
    }
    if state_path.exists():
        import json

        with state_path.open("r", encoding="utf-8") as handle:
            state = json.load(handle)
        if state.get("dataset_signature") != dataset_signature:
            raise RuntimeError(
                "Cannot resume because the Hierarchical-CADNet dataset has changed. "
                "Use --fresh to start a new run on the new dataset."
            )
        if latest_checkpoint_path:
            checkpoint.restore(latest_checkpoint_path)
            print("Resuming %s from epoch %d." % (args.variant, state["next_epoch"]))
        elif int(state.get("next_epoch", 0)) >= args.epochs:
            print(
                "Training state already reached epoch %d without a latest checkpoint; "
                "will restore the best checkpoint for final evaluation."
                % int(state.get("next_epoch", 0)),
                flush=True,
            )
        elif history and not starting_fresh:
            history = []
            state = {
                "next_epoch": 0,
                "best_epoch": -1,
                "best_val_score": -1.0,
                "dataset_signature": dataset_signature,
            }
            print(
                "Existing epoch metrics were found without a usable latest checkpoint; "
                "discarding the incomplete history and restarting this seed.",
                flush=True,
            )
    elif history and not starting_fresh:
        history = []
        print(
            "Existing epoch metrics were found without a usable latest checkpoint; "
            "discarding the incomplete history and restarting this seed.",
            flush=True,
        )

    print("TensorFlow version: %s" % tf.__version__)
    print("GPU devices: %s" % gpu_devices)
    print("Run directory: %s" % run_dir)

    experiment_start = time.time()
    stop_reason = (
        "first_epoch_val_oa_above_threshold"
        if should_stop_from_history(history, args.first_epoch_stop_val_oa)
        else None
    )
    if not stop_reason and high_val_accuracy_stop_from_history(
        history,
        args.high_val_stop_threshold,
        args.high_val_stop_within_epochs,
    ):
        stop_reason = "high_val_accuracy_within_first_epochs"
    if stop_reason:
        print(
            "Early-stop condition already exists in history; skipping remaining epochs.",
            flush=True,
        )
    chunk_stop_epoch = args.epochs
    if args.max_epochs_per_process > 0:
        chunk_stop_epoch = min(args.epochs, int(state["next_epoch"]) + args.max_epochs_per_process)
    for epoch in range(int(state["next_epoch"]), chunk_stop_epoch) if not stop_reason else ():
        epoch_start = time.time()
        print("------- Epoch %d -------" % epoch, flush=True)

        started = time.time()
        online = run_pass(
            model,
            dataloader,
            paths["train"],
            loss_fn,
            args.num_classes,
            True,
            optimizer,
            args.max_train_batches,
            args.models_per_update,
            pass_name="Train",
            total_batches=batch_counts["train"],
            show_progress=args.show_batch_progress,
            train_step=train_step,
            eval_step=eval_step,
        )
        train_time = time.time() - started

        if args.skip_train_eval_metrics:
            train_eval = None
            train_eval_time = 0.0
        else:
            started = time.time()
            train_eval = run_pass(
                model,
                dataloader,
                paths["train"],
                loss_fn,
                args.num_classes,
                False,
                max_batches=args.max_eval_batches,
                pass_name="Train eval",
                total_batches=batch_counts["train"],
                show_progress=args.show_batch_progress,
                train_step=train_step,
                eval_step=eval_step,
            )
            train_eval_time = time.time() - started

        started = time.time()
        validation = run_pass(
            model,
            dataloader,
            paths["val"],
            loss_fn,
            args.num_classes,
            False,
            max_batches=args.max_eval_batches,
            pass_name="Valid",
            total_batches=batch_counts["val"],
            show_progress=args.show_batch_progress,
            train_step=train_step,
            eval_step=eval_step,
        )
        val_time = time.time() - started

        row = build_row(
            epoch,
            online,
            train_eval,
            validation,
            {
                "train": train_time,
                "train_eval": train_eval_time,
                "val": val_time,
                "epoch": time.time() - epoch_start,
            },
        )
        history.append(row)
        save_epoch_metrics_csv(run_dir / "epoch_metrics.csv", history)
        save_json(run_dir / "epoch_metrics.json", history)

        current_score = validation[args.selection_metric[4:]]
        best_checkpoint_path = None
        if current_score >= float(state["best_val_score"]):
            state["best_val_score"] = current_score
            state["best_epoch"] = epoch
            best_checkpoint_path = best_manager.save(checkpoint_number=epoch + 1)
            save_json(run_dir / "best_val_metrics.json", dict(validation, epoch=epoch))
            np.save(
                str(run_dir / "best_val_confusion_matrix.npy"),
                np.asarray(validation["confusion_matrix"]),
            )

        state["next_epoch"] = epoch + 1
        save_json(state_path, state)
        if epoch + 1 < args.epochs:
            latest_manager.save(checkpoint_number=epoch + 1)
        for line in format_epoch_summary(row):
            print(line, flush=True)
        completed_epoch_times = [
            float(item["epoch_time_sec"])
            for item in history
            if item.get("epoch_time_sec") is not None
        ]
        average_epoch_time = sum(completed_epoch_times) / len(completed_epoch_times)
        remaining_epochs = max(0, args.epochs - (epoch + 1))
        print(
            "Estimated remaining training time: %s (%d epochs left)"
            % (format_duration(average_epoch_time * remaining_epochs), remaining_epochs),
            flush=True,
        )
        if best_checkpoint_path:
            print("Best model saved at %s" % best_checkpoint_path, flush=True)
        if should_stop_after_first_epoch(epoch, current_score, args.first_epoch_stop_val_oa):
            stop_reason = "first_epoch_val_oa_above_threshold"
            print(
                "Stopping %s after epoch 1: Val OA %.6f > %.6f."
                % (args.variant, current_score, args.first_epoch_stop_val_oa),
                flush=True,
            )
            break
        if should_stop_for_high_val_accuracy(
            epoch=epoch,
            val_oa=float(validation["overall_accuracy"]),
            threshold=args.high_val_stop_threshold,
            within_epochs=args.high_val_stop_within_epochs,
        ):
            stop_reason = "high_val_accuracy_within_first_epochs"
            print(
                "Stopping %s at epoch %d: Val OA %.6f >= %.6f within the first %d epochs."
                % (
                    args.variant,
                    epoch,
                    validation["overall_accuracy"],
                    args.high_val_stop_threshold,
                    args.high_val_stop_within_epochs,
                ),
                flush=True,
            )
            break
        gc.collect()

    if not stop_reason and int(state["next_epoch"]) < args.epochs:
        print(
            "Process epoch chunk finished at epoch %d; restart will resume from the latest checkpoint."
            % (int(state["next_epoch"]) - 1),
            flush=True,
        )
        return 0

    best_checkpoint_path = latest_checkpoint_from(best_manager, run_best_manager, legacy_best_manager)
    if not best_checkpoint_path:
        raise RuntimeError("No best checkpoint was saved.")
    print("Best validation epoch: %d" % state["best_epoch"], flush=True)
    total_training_time = sum(float(row.get("epoch_time_sec") or 0.0) for row in history)
    print(
        "Total training time: %d min %d sec"
        % (int(total_training_time // 60), int(total_training_time % 60)),
        flush=True,
    )
    checkpoint.restore(best_checkpoint_path).expect_partial()
    if args.skip_train_eval_metrics:
        best_train = {"skipped": True, "reason": "train_eval_metrics_disabled"}
    else:
        best_train = run_pass(
            model,
            dataloader,
            paths["train"],
            loss_fn,
            args.num_classes,
            False,
            max_batches=args.max_eval_batches,
            pass_name="Best train eval",
            total_batches=batch_counts["train"],
            show_progress=args.show_batch_progress,
            train_step=train_step,
            eval_step=eval_step,
        )
    test_metrics = run_pass(
        model,
        dataloader,
        paths["test"],
        loss_fn,
        args.num_classes,
        False,
        max_batches=args.max_eval_batches,
        pass_name="Test",
        total_batches=batch_counts["test"],
        show_progress=args.show_batch_progress,
        train_step=train_step,
        eval_step=eval_step,
    )
    save_json(run_dir / "best_model_train_eval_metrics.json", best_train)
    save_json(run_dir / "test_metrics.json", test_metrics)
    np.save(str(run_dir / "test_confusion_matrix.npy"), np.asarray(test_metrics["confusion_matrix"]))
    summary = {
        "variant": args.variant,
        "best_epoch": state["best_epoch"],
        "best_val_score": state["best_val_score"],
        "selection_metric": args.selection_metric,
        "dataset_signature": dataset_signature,
        "best_model_train_eval_metrics": best_train,
        "test_metrics": test_metrics,
        "total_training_time_sec": total_training_time,
        "stop_reason": stop_reason,
        "first_epoch_stop_val_oa": args.first_epoch_stop_val_oa,
        "high_val_stop_threshold": args.high_val_stop_threshold,
        "high_val_stop_within_epochs": args.high_val_stop_within_epochs,
    }
    save_json(run_dir / "summary.json", summary)
    save_json(
        run_dir / "completed.json",
        {
            "completed": True,
            "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "stop_reason": stop_reason,
        },
    )
    print(
        "Test OA: {:.6f}, MCA: {:.6f}, F1: {:.6f}".format(
            test_metrics["overall_accuracy"],
            test_metrics["mean_class_accuracy"],
            test_metrics["f1_score"],
        ),
        flush=True,
    )
    print("Experiment metrics saved to %s" % run_dir, flush=True)
    return 0


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument(
        "--data_root",
        default=str(Path(__file__).resolve().parents[3] / 'data' / 'hierarchical_cadnet_step_native'),
    )
    parser.add_argument(
        "--output_root",
        default=str(Path(__file__).resolve().parents[3] / 'data' / 'training_results' / 'hierarchical_cadnet'),
    )
    parser.add_argument(
        "--checkpoint_root",
        default=str(DEFAULT_CHECKPOINT_ROOT),
        help="Short TensorFlow checkpoint root used to avoid Windows path-length failures.",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--num_classes", type=int, default=13)
    parser.add_argument("--num_layers", type=int, default=6)
    parser.add_argument("--units", type=int, default=512)
    parser.add_argument("--dropout_rate", type=float, default=0.3)
    parser.add_argument("--learning_rate", type=float, default=5e-4)
    parser.add_argument("--models_per_update", type=int, default=64)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--max_train_batches", type=int, default=0)
    parser.add_argument("--max_eval_batches", type=int, default=0)
    parser.add_argument(
        "--skip_train_eval_metrics",
        action="store_true",
        default=True,
        help="Skip the extra eval-mode pass on the training split after each epoch.",
    )
    parser.add_argument(
        "--run_train_eval_metrics",
        action="store_false",
        dest="skip_train_eval_metrics",
        help="Run the extra eval-mode pass on the training split after each epoch.",
    )
    parser.add_argument(
        "--selection_metric",
        choices=("val_overall_accuracy", "val_mean_class_accuracy", "val_f1_score"),
        default="val_overall_accuracy",
    )
    parser.add_argument("--first_epoch_stop_val_oa", type=float, default=1.0)
    parser.add_argument("--high_val_stop_threshold", type=float, default=1.0)
    parser.add_argument("--high_val_stop_within_epochs", type=int, default=10)
    parser.add_argument("--max_epochs_per_process", type=int, default=0)
    parser.add_argument(
        "--show_batch_progress",
        action="store_true",
        help="Print batch-level progress within each pass for debugging slow epochs.",
    )
    parser.add_argument("--fresh", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(train(parse_args()))


