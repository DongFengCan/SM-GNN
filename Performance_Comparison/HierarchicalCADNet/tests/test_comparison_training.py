import csv
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import tensorflow as tf

from comparison_training.common import (
    batch_file_has_model_names,
    build_comparison_run_name,
    collect_metrics,
    load_history,
    save_epoch_metrics_csv,
    save_json,
    validate_normal_batch_completeness,
    validate_sub_batch_completeness,
)
from comparison_training.prepare_sub_batches import partition_face_indices, write_batch
from comparison_training.train_experiment import (
    prepare_run_directory,
    format_epoch_summary,
    high_val_accuracy_stop_from_history,
    run_pass,
    should_apply_gradient_update,
    should_stop_after_first_epoch,
    should_stop_from_history,
    should_stop_for_high_val_accuracy,
)
from src.helper import dataloader_adj, dataloader_edge


class ComparisonTrainingTest(unittest.TestCase):
    def test_save_json_supports_concurrent_writers(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "status.json"

            with ThreadPoolExecutor(max_workers=8) as executor:
                list(executor.map(lambda value: save_json(path, {"value": value}), range(100)))

            with path.open("r", encoding="utf-8") as handle:
                self.assertIn(json.load(handle)["value"], range(100))
            self.assertEqual(list(path.parent.glob("status.json.*.tmp")), [])

    def test_changed_dataset_signature_archives_existing_run(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            run_dir = Path(temp_dir) / "hierarchical_cadnet_edge_bs32_lr5e-04_seed1234"
            run_dir.mkdir()
            (run_dir / "dataset_paths.json").write_text(
                json.dumps({"dataset_signature": "old"}),
                encoding="utf-8",
            )
            (run_dir / "training_state.json").write_text("{}", encoding="utf-8")
            args = type("Args", (), {"fresh": False})()

            resolved_run_dir, starting_fresh = prepare_run_directory(run_dir, args, "new")

            self.assertTrue(starting_fresh)
            self.assertEqual(resolved_run_dir, run_dir)
            self.assertTrue(run_dir.exists())
            self.assertFalse((run_dir / "training_state.json").exists())
            archived = list(Path(temp_dir).glob("hierarchical_cadnet_edge_bs32_lr5e-04_seed1234_stale_dataset_*"))
            self.assertEqual(len(archived), 1)
            self.assertTrue((archived[0] / "training_state.json").exists())

    def test_missing_dataset_signature_archives_legacy_run(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            run_dir = Path(temp_dir) / "hierarchical_cadnet_edge_bs32_lr5e-04_seed1234"
            run_dir.mkdir()
            (run_dir / "dataset_paths.json").write_text(
                json.dumps({"train": "old_train.h5"}),
                encoding="utf-8",
            )
            (run_dir / "training_state.json").write_text("{}", encoding="utf-8")
            args = type("Args", (), {"fresh": False})()

            resolved_run_dir, starting_fresh = prepare_run_directory(run_dir, args, "new")

            self.assertTrue(starting_fresh)
            self.assertEqual(resolved_run_dir, run_dir)
            archived = list(Path(temp_dir).glob("hierarchical_cadnet_edge_bs32_lr5e-04_seed1234_stale_dataset_*"))
            self.assertEqual(len(archived), 1)
            self.assertTrue((archived[0] / "dataset_paths.json").exists())

    def test_same_dataset_signature_keeps_existing_run_for_resume(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            run_dir = Path(temp_dir) / "hierarchical_cadnet_edge_bs32_lr5e-04_seed1234"
            run_dir.mkdir()
            (run_dir / "dataset_paths.json").write_text(
                json.dumps({"dataset_signature": "same"}),
                encoding="utf-8",
            )
            (run_dir / "training_state.json").write_text("{}", encoding="utf-8")
            args = type("Args", (), {"fresh": False})()

            resolved_run_dir, starting_fresh = prepare_run_directory(run_dir, args, "same")

            self.assertFalse(starting_fresh)
            self.assertEqual(resolved_run_dir, run_dir)
            self.assertTrue((run_dir / "training_state.json").exists())
            self.assertEqual(list(Path(temp_dir).glob("*_stale_dataset_*")), [])

    def test_locked_stale_run_uses_new_fresh_run_directory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            run_dir = Path(temp_dir) / "hierarchical_cadnet_edge_bs32_lr5e-04_seed1234"
            run_dir.mkdir()
            (run_dir / "dataset_paths.json").write_text(
                json.dumps({"dataset_signature": "old"}),
                encoding="utf-8",
            )
            (run_dir / "training_state.json").write_text("{}", encoding="utf-8")
            args = type("Args", (), {"fresh": False})()

            with patch(
                "comparison_training.train_experiment.archive_stale_run",
                side_effect=PermissionError("locked"),
            ):
                resolved_run_dir, starting_fresh = prepare_run_directory(run_dir, args, "new")

            self.assertTrue(starting_fresh)
            self.assertNotEqual(resolved_run_dir, run_dir)
            self.assertTrue(resolved_run_dir.name.startswith(run_dir.name + "_fresh_dataset_"))
            self.assertTrue(resolved_run_dir.exists())
            self.assertTrue((run_dir / "training_state.json").exists())

    def test_collect_metrics_returns_oa_mca_macro_f1_and_confusion_matrix(self):
        metrics = collect_metrics(
            labels=[0, 0, 1, 2],
            predictions=[0, 1, 1, 2],
            loss=0.25,
            num_classes=3,
        )

        self.assertAlmostEqual(metrics["overall_accuracy"], 0.75)
        self.assertAlmostEqual(metrics["mean_class_accuracy"], (0.5 + 1.0 + 1.0) / 3.0)
        self.assertEqual(metrics["confusion_matrix"], [[1, 1, 0], [0, 1, 0], [0, 0, 1]])
        self.assertIn("f1_score", metrics)

    def test_epoch_history_round_trip(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            rows = [{"epoch": 0, "train_loss": 1.0, "val_overall_accuracy": 0.5}]
            csv_path = root / "metrics.csv"
            json_path = root / "metrics.json"
            save_epoch_metrics_csv(csv_path, rows)
            json_path.write_text(json.dumps(rows), encoding="utf-8")

            with csv_path.open("r", encoding="utf-8") as handle:
                csv_rows = list(csv.DictReader(handle))

            self.assertEqual(csv_rows[0]["epoch"], "0")
            self.assertEqual(load_history(json_path), rows)

    def test_normal_batch_completeness_rejects_missing_graphs(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "merged_graphs").mkdir()
            (root / "batches").mkdir()
            for split in ("train", "val", "test"):
                with h5py.File(str(root / "merged_graphs" / ("%s_graphs.h5" % split)), "w") as handle:
                    handle.create_group("first")
                    handle.create_group("second")
                with h5py.File(str(root / "batches" / ("%s_batches.h5" % split)), "w") as handle:
                    group = handle.create_group("0")
                    group.create_dataset("names", data=np.array([["first"]], dtype="S"))

            with self.assertRaisesRegex(RuntimeError, "missing 1"):
                validate_normal_batch_completeness(root)

    def test_sub_batch_completeness_rejects_missing_names(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "merged_graphs").mkdir()
            (root / "sub_batches").mkdir()
            for split in ("train", "val", "test"):
                with h5py.File(str(root / "merged_graphs" / ("%s_graphs.h5" % split)), "w") as handle:
                    group = handle.create_group("first")
                    group.create_dataset("labels", data=np.zeros((2,), dtype=np.int16))
                with h5py.File(str(root / "sub_batches" / ("%s_sub_batches.h5" % split)), "w") as handle:
                    group = handle.create_group("0")
                    group.create_dataset("labels", data=np.zeros((2,), dtype=np.int16))

            with self.assertRaisesRegex(RuntimeError, "missing model names"):
                validate_sub_batch_completeness(root)

    def test_high_accuracy_stop_only_applies_after_first_epoch(self):
        self.assertTrue(should_stop_after_first_epoch(epoch=0, val_oa=0.951, threshold=0.95))
        self.assertFalse(should_stop_after_first_epoch(epoch=0, val_oa=0.95, threshold=0.95))
        self.assertFalse(should_stop_after_first_epoch(epoch=1, val_oa=0.999, threshold=0.95))

    def test_high_accuracy_stop_survives_resume_after_first_epoch(self):
        history = [{"epoch": 0, "val_overall_accuracy": 0.951}]
        self.assertTrue(should_stop_from_history(history, threshold=0.95))
        self.assertFalse(should_stop_from_history([], threshold=0.95))

    def test_high_val_accuracy_stop_applies_within_configured_early_epochs(self):
        self.assertTrue(
            should_stop_for_high_val_accuracy(epoch=9, val_oa=1.0, threshold=1.0, within_epochs=10)
        )
        self.assertFalse(
            should_stop_for_high_val_accuracy(epoch=10, val_oa=1.0, threshold=1.0, within_epochs=10)
        )
        self.assertFalse(
            should_stop_for_high_val_accuracy(epoch=2, val_oa=0.999, threshold=1.0, within_epochs=10)
        )

    def test_high_val_accuracy_stop_survives_chunked_resume(self):
        history = [{"epoch": 3, "val_overall_accuracy": 1.0}]
        self.assertTrue(
            high_val_accuracy_stop_from_history(history, threshold=1.0, within_epochs=10)
        )
        self.assertFalse(
            high_val_accuracy_stop_from_history(history, threshold=1.0, within_epochs=3)
        )

    def test_gradient_update_waits_for_target_number_of_models(self):
        self.assertFalse(should_apply_gradient_update(31, target_models=32, is_last_batch=False))
        self.assertTrue(should_apply_gradient_update(32, target_models=32, is_last_batch=False))
        self.assertTrue(should_apply_gradient_update(3, target_models=32, is_last_batch=True))

    def test_batch_file_model_name_check_rejects_legacy_sub_batches(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "legacy.h5"
            with h5py.File(str(path), "w") as handle:
                handle.create_group("0")
            self.assertFalse(batch_file_has_model_names(path))

    def test_comparison_run_name_separates_training_mechanisms(self):
        self.assertEqual(
            build_comparison_run_name("edge", 1234, 32, 5e-4),
            "hierarchical_cadnet_edge_bs32_lr5e-04_seed1234",
        )

    def test_epoch_summary_matches_full_model_output_fields(self):
        row = {
            "train_loss": 0.1,
            "train_overall_accuracy": 0.9,
            "train_mean_class_accuracy": 0.8,
            "train_f1_score": 0.85,
            "train_online_overall_accuracy": 0.7,
            "train_online_mean_class_accuracy": 0.6,
            "train_online_f1_score": 0.65,
            "val_loss": 0.2,
            "val_overall_accuracy": 0.75,
            "val_mean_class_accuracy": 0.7,
            "val_f1_score": 0.72,
            "train_time_sec": 61,
            "train_eval_time_sec": 62,
            "val_time_sec": 63,
        }

        lines = format_epoch_summary(row)

        self.assertEqual(len(lines), 6)
        self.assertIn("Train loss: 0.100000, eval OA: 0.900000", lines[0])
        self.assertIn("Train online OA: 0.700000", lines[1])
        self.assertIn("Valid loss: 0.200000, OA: 0.750000", lines[2])
        self.assertEqual(lines[3], "Train epoch time: 1 min 1 sec")
        self.assertEqual(lines[4], "Train eval time: 1 min 2 sec")
        self.assertEqual(lines[5], "Valid epoch time: 1 min 3 sec")

    def test_sub_partition_contains_every_face_once(self):
        # Faces 0-1 form one concave component; face 2 is in the convex remainder.
        concave_indices = np.array([[0, 1], [1, 0]], dtype=np.int32)
        partitions = partition_face_indices(face_count=3, concave_edge_indices=concave_indices)

        flattened = [face for partition in partitions for face in partition]
        self.assertEqual(sorted(flattened), [0, 1, 2])
        self.assertEqual(len(flattened), len(set(flattened)))

    def test_sub_batch_preserves_source_model_names(self):
        sparse = {
            "indices": np.zeros((0, 2), dtype=np.int32),
            "values": np.zeros((0,), dtype=np.float32),
        }
        partitions = []
        for model_name in ("first", "first", "second"):
            partitions.append(
                {
                    "model_name": model_name,
                    "V_1": np.zeros((1, 5), dtype=np.float32),
                    "V_2": np.zeros((1, 4), dtype=np.float32),
                    "labels": np.zeros((1,), dtype=np.int16),
                    "A_1": dict(sparse, shape=np.asarray([1, 1], dtype=np.int32)),
                    "A_2": dict(sparse, shape=np.asarray([1, 1], dtype=np.int32)),
                    "A_3": dict(sparse, shape=np.asarray([1, 1], dtype=np.int32)),
                }
            )

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "sub.h5"
            with h5py.File(str(path), "w") as handle:
                write_batch(handle, 0, partitions)
            with h5py.File(str(path), "r") as handle:
                names = tuple(value[0].decode() for value in handle["0"]["names"][()])

        self.assertEqual(names, ("first", "first", "second"))

    def test_dataloader_inputs_are_tensors_not_resource_variables(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "batch.h5"
            with h5py.File(str(path), "w") as handle:
                group = handle.create_group("0")
                group.create_dataset("V_1", data=np.zeros((2, 5), dtype=np.float32))
                group.create_dataset("V_2", data=np.zeros((3, 4), dtype=np.float32))
                group.create_dataset("labels", data=np.zeros((2,), dtype=np.int16))
                sparse_shapes = {
                    "E_1": (2, 2), "E_2": (2, 2), "E_3": (2, 2),
                    "A_2": (3, 3), "A_3": (3, 2),
                }
                for prefix, shape in sparse_shapes.items():
                    group.create_dataset(prefix + "_idx", data=np.zeros((0, 2), dtype=np.int32))
                    group.create_dataset(prefix + "_values", data=np.zeros((0,), dtype=np.float32))
                    group.create_dataset(prefix + "_shape", data=np.asarray(shape, dtype=np.int32))

            edge_inputs, _ = next(dataloader_edge(str(path)))
            group_path = Path(temp_dir) / "adj_batch.h5"
            with h5py.File(str(group_path), "w") as handle:
                source = h5py.File(str(path), "r")
                source.copy("0", handle)
                source.close()
                group = handle["0"]
                group.create_dataset("A_1_idx", data=np.zeros((0, 2), dtype=np.int32))
                group.create_dataset("A_1_values", data=np.zeros((0,), dtype=np.float32))
                group.create_dataset("A_1_shape", data=np.asarray((2, 2), dtype=np.int32))
            adj_inputs, _ = next(dataloader_adj(str(group_path)))

        for inputs in (edge_inputs, adj_inputs):
            self.assertTrue(all(tf.is_tensor(value) for value in inputs))
            self.assertFalse(any(isinstance(value, tf.Variable) for value in inputs))

    def test_dataloader_can_return_model_names_for_gradient_accumulation(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "batch.h5"
            with h5py.File(str(path), "w") as handle:
                group = handle.create_group("0")
                group.create_dataset("V_1", data=np.zeros((2, 5), dtype=np.float32))
                group.create_dataset("V_2", data=np.zeros((3, 4), dtype=np.float32))
                group.create_dataset("labels", data=np.zeros((2,), dtype=np.int16))
                group.create_dataset("names", data=np.array([["first"], ["second"]], dtype="S"))
                for prefix, shape in {
                    "A_1": (2, 2), "A_2": (3, 3), "A_3": (3, 2),
                }.items():
                    group.create_dataset(prefix + "_idx", data=np.zeros((0, 2), dtype=np.int32))
                    group.create_dataset(prefix + "_values", data=np.zeros((0,), dtype=np.float32))
                    group.create_dataset(prefix + "_shape", data=np.asarray(shape, dtype=np.int32))

            _, _, names = next(dataloader_adj(str(path), include_model_names=True))

        self.assertEqual(names, ("first", "second"))

    def test_training_pass_accumulates_models_before_optimizer_update(self):
        class TinyModel(tf.keras.Model):
            def __init__(self):
                super().__init__()
                self.classifier = tf.keras.layers.Dense(2, activation="softmax")

            def call(self, inputs, training=False):
                return self.classifier(inputs[0])

        def tiny_loader(_path, include_model_names=False, shuffle=False):
            for offset in (0, 20):
                inputs = [tf.ones((20, 1), dtype=tf.float32)]
                labels = np.asarray([0, 1] * 10, dtype=np.int16)
                names = tuple("part_%d" % index for index in range(offset, offset + 20))
                yield (inputs, labels, names) if include_model_names else (inputs, labels)

        model = TinyModel()
        model([tf.ones((1, 1), dtype=tf.float32)])
        before = [value.numpy().copy() for value in model.trainable_variables]
        metrics = run_pass(
            model,
            tiny_loader,
            "unused",
            tf.keras.losses.CategoricalCrossentropy(),
            num_classes=2,
            training=True,
            optimizer=tf.keras.optimizers.Adam(learning_rate=5e-4),
            models_per_update=32,
        )

        self.assertEqual(metrics["optimizer_steps"], 1)
        self.assertTrue(
            any(not np.array_equal(old, new.numpy()) for old, new in zip(before, model.trainable_variables))
        )


if __name__ == "__main__":
    unittest.main()


