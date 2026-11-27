import csv
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from generate_batches import generate_h5_batch_file
from preprocess_sheet_metal_10k import (
    PIPELINE_SIGNATURE,
    graph_output_is_current,
    load_manifest,
    merge_split_graphs,
    normalize_split,
    prepare_output_for_run,
    reconcile_model_graphs,
    validate_batch_completeness,
    validate_graph_file,
    validate_split_ratios,
    write_graph_provenance,
)


class PreprocessHelpersTest(unittest.TestCase):
    @staticmethod
    def write_valid_graph(path, part_id="part", face_count=2, facet_count=3):
        with h5py.File(str(path), "w") as handle:
            group = handle.create_group(part_id)
            group.create_dataset("V_1", data=np.zeros((face_count, 5)))
            group.create_dataset("V_2", data=np.zeros((facet_count, 4)))
            group.create_dataset("labels", data=np.zeros((face_count,)))
            for prefix, shape in {
                "A_1": (face_count, face_count),
                "E_1": (face_count, face_count),
                "E_2": (face_count, face_count),
                "E_3": (face_count, face_count),
                "A_2": (facet_count, facet_count),
                "A_3": (facet_count, face_count),
            }.items():
                group.create_dataset(prefix + "_idx", data=np.zeros((0, 2), dtype=np.int32))
                group.create_dataset(prefix + "_values", data=np.zeros((0,), dtype=np.float32))
                group.create_dataset(prefix + "_shape", data=np.array(shape, dtype=np.int32))

    def test_normalize_split_maps_validate_to_val(self):
        self.assertEqual(normalize_split("validate"), "val")
        self.assertEqual(normalize_split("train"), "train")
        self.assertEqual(normalize_split("test"), "test")

    def test_load_manifest_limits_each_split(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            manifest = Path(temp_dir) / "manifest.csv"
            with manifest.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=["sample_index", "part_id", "split", "step_path"],
                )
                writer.writeheader()
                for index, split in enumerate(["train", "train", "validate", "test"]):
                    writer.writerow(
                        {
                            "sample_index": index,
                            "part_id": str(index),
                            "split": split,
                            "step_path": str(Path(temp_dir) / ("%s.step" % index)),
                        }
                    )

            rows = load_manifest(manifest, max_per_split=1)

        self.assertEqual([row["split"] for row in rows], ["train", "val", "test"])

    def test_validate_graph_file_requires_expected_datasets(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "graph.h5"
            with h5py.File(str(path), "w") as handle:
                group = handle.create_group("part")
                group.create_dataset("V_1", data=np.zeros((2, 5)))
            valid, _ = validate_graph_file(path, "part")

        self.assertFalse(valid)

    def test_validate_graph_file_rejects_non_integer_or_out_of_range_labels(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "graph.h5"
            self.write_valid_graph(path)
            with h5py.File(str(path), "a") as handle:
                handle["part"]["labels"][...] = np.array([0.0, 13.0])

            valid, reason = validate_graph_file(path, "part")

        self.assertFalse(valid)
        self.assertIn("labels", reason)

    def test_validate_split_ratios_requires_exact_70_15_15_split(self):
        valid_rows = (
            [{"part_id": "t%s" % index, "split": "train"} for index in range(70)]
            + [{"part_id": "v%s" % index, "split": "val"} for index in range(15)]
            + [{"part_id": "e%s" % index, "split": "test"} for index in range(15)]
        )
        validate_split_ratios(valid_rows)
        with self.assertRaisesRegex(RuntimeError, "70.00%/15.00%/15.00%"):
            validate_split_ratios(valid_rows[:-1])

    def test_graph_cache_requires_matching_provenance(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            graph_path = root / "graph.h5"
            step_path = root / "part.step"
            step_path.write_text("step", encoding="ascii")
            self.write_valid_graph(graph_path)

            self.assertFalse(graph_output_is_current(graph_path, step_path, "part"))
            write_graph_provenance(graph_path, "part", step_path)
            self.assertTrue(graph_output_is_current(graph_path, step_path, "part"))

            step_path.write_text("STEp", encoding="ascii")
            self.assertFalse(graph_output_is_current(graph_path, step_path, "part"))

    def test_reconcile_model_graphs_removes_files_not_in_current_split(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            expected = root / "model_graphs" / "train" / "keep.h5"
            stale = root / "model_graphs" / "train" / "stale.h5"
            expected.parent.mkdir(parents=True)
            expected.touch()
            stale.touch()

            removed = reconcile_model_graphs(
                [{"part_id": "keep", "split": "train"}],
                root,
            )

            self.assertEqual(removed, 1)
            self.assertTrue(expected.exists())
            self.assertFalse(stale.exists())

    def test_validate_batch_completeness_rejects_missing_models(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            batch_path = Path(temp_dir) / "batch.h5"
            with h5py.File(str(batch_path), "w") as handle:
                group = handle.create_group("0")
                group.create_dataset("names", data=np.array([[b"one"]]))

            with self.assertRaisesRegex(RuntimeError, "missing 1"):
                validate_batch_completeness(
                    batch_path,
                    [{"part_id": "one"}, {"part_id": "two"}],
                    "train",
                )

    def test_prepare_output_for_full_run_removes_stale_derived_outputs(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            for relative in [
                "merged_graphs/train_graphs.h5",
                "batches/train_batches.h5",
                "sub_batches/train_sub_batches.h5",
                "preprocess_summary.json",
            ]:
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()

            removed = prepare_output_for_run(root, max_per_split=0)

            self.assertEqual(removed, 4)
            self.assertFalse((root / "merged_graphs/train_graphs.h5").exists())
            self.assertFalse((root / "batches/train_batches.h5").exists())

    def test_prepare_output_for_partial_run_refuses_existing_derived_outputs(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            path = root / "batches" / "train_batches.h5"
            path.parent.mkdir(parents=True)
            path.touch()

            with self.assertRaisesRegex(RuntimeError, "separate output_root"):
                prepare_output_for_run(root, max_per_split=1)

    def test_merge_split_graphs_copies_valid_groups(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "source.h5"
            self.write_valid_graph(source)
            output = root / "merged.h5"
            merge_split_graphs([{"part_id": "part", "graph_path": str(source)}], output)
            with h5py.File(str(output), "r") as handle:
                self.assertEqual(list(handle.keys()), ["part"])

    def test_oversized_graph_is_written_to_exactly_one_batch(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "source.h5"
            output = root / "batches.h5"
            self.write_valid_graph(source, face_count=2, facet_count=3)

            generate_h5_batch_file(str(source), str(output), vertices_per_batch=1)

            with h5py.File(str(output), "r") as handle:
                self.assertEqual(list(handle.keys()), ["0"])
                self.assertEqual(handle["0"]["names"].shape[0], 1)

    def test_graph_crossing_batch_limit_is_kept_in_next_batch(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "source.h5"
            output = root / "batches.h5"
            self.write_valid_graph(source, part_id="first", face_count=2, facet_count=3)
            second = root / "second.h5"
            self.write_valid_graph(second, part_id="second", face_count=2, facet_count=3)
            with h5py.File(str(source), "a") as destination, h5py.File(str(second), "r") as other:
                other.copy("second", destination)

            generate_h5_batch_file(str(source), str(output), vertices_per_batch=6)

            names = []
            with h5py.File(str(output), "r") as handle:
                for key in handle.keys():
                    names.extend(value[0].decode() for value in handle[key]["names"][()])
            self.assertEqual(sorted(names), ["first", "second"])


if __name__ == "__main__":
    unittest.main()


