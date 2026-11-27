import unittest
import tempfile
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCC.Core.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec

import create_random_10k_h5_dataset as dataset_builder
from create_random_10k_h5_dataset import DEFAULT_TRAIN_RATIO, DEFAULT_VAL_RATIO, build_split
import Convert_Brep_to_h5 as converter_module
from get_face_edge_info import (
    estimate_sheet_thickness,
    find_base_face_pair,
    get_brep_information,
    get_brep_information_no_pair,
    get_shape_normalization,
    is_thickness_pair_face,
    normalize_point_array,
)
from write_h5_file import edge_feature_treatment


class ConvertCompatibilityTests(unittest.TestCase):
    def test_default_split_ratios_produce_70_15_15(self):
        parts = {str(index): str(index) for index in range(100)}

        split = build_split(parts, 100, DEFAULT_TRAIN_RATIO, DEFAULT_VAL_RATIO, 1234)
        counts = {name: 0 for name in ("train", "validate", "test")}
        for item in split:
            counts[item["split"]] += 1

        self.assertEqual(counts, {"train": 70, "validate": 15, "test": 15})

    def test_normalized_points_are_translation_invariant(self):
        points = np.array([[1.0, 2.0, 3.0], [5.0, 7.0, 11.0]], dtype=np.float64)
        center = np.array([3.0, 4.5, 7.0], dtype=np.float64)
        translated_points = points + np.array([100.0, -50.0, 20.0])
        translated_center = center + np.array([100.0, -50.0, 20.0])

        first = normalize_point_array(points, center, 10.0)
        second = normalize_point_array(translated_points, translated_center, 10.0)

        np.testing.assert_allclose(first, second)

    def test_shape_normalization_uses_center_of_mass_and_surface_scale(self):
        box = BRepPrimAPI_MakeBox(10.0, 20.0, 2.0).Shape()

        normalization = get_shape_normalization(box)

        np.testing.assert_allclose(normalization["center"], [5.0, 10.0, 1.0], atol=1.0e-6)
        self.assertAlmostEqual(
            normalization["scale"],
            np.sqrt(2.0 * (10.0 * 20.0 + 10.0 * 2.0 + 20.0 * 2.0)),
            places=5,
        )

    def test_shape_normalization_scale_is_rotation_invariant(self):
        box = BRepPrimAPI_MakeBox(10.0, 20.0, 2.0).Shape()
        transform = gp_Trsf()
        transform.SetRotation(gp_Ax1(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(1.0, 2.0, 3.0)), 1.1)
        transform.SetTranslationPart(gp_Vec(100.0, -70.0, 25.0))
        transformed = BRepBuilderAPI_Transform(box, transform, True).Shape()

        first = get_shape_normalization(box)
        second = get_shape_normalization(transformed)

        self.assertAlmostEqual(first["scale"], second["scale"], places=6)

    def test_estimated_sheet_thickness_survives_rotation_and_translation(self):
        shape = BRepPrimAPI_MakeBox(50.0, 90.0, 0.8).Shape()
        transform = gp_Trsf()
        transform.SetRotation(gp_Ax1(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(1.0, 2.0, 3.0)), 1.1)
        transform.SetTranslationPart(gp_Vec(100.0, -70.0, 25.0))
        shape = BRepBuilderAPI_Transform(shape, transform, True).Shape()
        face_count = 6
        labels = {index: "12" for index in range(face_count)}
        faces, _, adjacency, _ = get_brep_information_no_pair(shape, labels)

        thickness = estimate_sheet_thickness(faces, adjacency)

        self.assertAlmostEqual(thickness, 0.8, places=5)

    def test_thickness_pair_rejects_different_inner_wire_counts(self):
        first = SimpleNamespace(face_type=1, inner_wires=[1], centroid_normal=(0.0, 0.0, 1.0))
        second = SimpleNamespace(face_type=1, inner_wires=[], centroid_normal=(0.0, 0.0, -1.0))

        self.assertFalse(is_thickness_pair_face(first, second, 0.8))

    def test_thickness_pair_rejects_same_facing_normals(self):
        first = SimpleNamespace(face_type=1, inner_wires=[], centroid_normal=(0.0, 0.0, 1.0))
        second = SimpleNamespace(face_type=1, inner_wires=[], centroid_normal=(0.0, 0.0, 1.0))

        with patch("get_face_edge_info.face_min_distance", return_value=0.8):
            self.assertFalse(is_thickness_pair_face(first, second, 0.8))

    def test_base_face_pair_selects_closest_area_match(self):
        base = SimpleNamespace(index=0, surface_area=100.0)
        poor_match = SimpleNamespace(index=1, surface_area=75.0)
        close_match = SimpleNamespace(index=2, surface_area=99.0)
        faces = {"base": base, "poor": poor_match, "close": close_match}

        with patch("get_face_edge_info.is_thickness_pair_face", return_value=True):
            selected = find_base_face_pair(faces, base, 0.8)

        self.assertIs(selected, close_match)

    def test_symmetry_virtual_edges_are_bidirectional(self):
        shape = BRepPrimAPI_MakeBox(50.0, 90.0, 0.8).Shape()
        labels = {index: "12" for index in range(6)}

        _, _, adjacency, edge_index, pairs = get_brep_information(shape, labels)

        self.assertEqual(len(pairs), 1)
        first, second = pairs[0]
        virtual_edges = [tuple(edge) for edge in edge_index if edge[2] == -1]
        self.assertIn((first, second, -1), virtual_edges)
        self.assertIn((second, first, -1), virtual_edges)
        self.assertEqual(adjacency[first][second], -1)
        self.assertEqual(adjacency[second][first], -1)

    def test_failed_conversion_removes_partial_h5_group(self):
        reader = converter_module.Read_Step_Model()
        reader.read_step_with_labels = lambda _: None
        reader.get_AAG_information = lambda: None
        reader.check_face_in_map = lambda: False
        reader.model_shape = object()
        reader.face_class = {}

        def fail_after_creating_group(h5_path, graph_name, *_):
            with h5py.File(h5_path, "a") as hf:
                hf.create_group(str(graph_name))
            raise RuntimeError("simulated write failure")

        with tempfile.TemporaryDirectory() as temp_dir:
            h5_path = Path(temp_dir) / "failed.h5"
            with patch.object(
                converter_module,
                "get_brep_information_no_pair",
                return_value=({}, {}, np.zeros((0, 0)), []),
            ), patch.object(converter_module, "write_h5_file", side_effect=fail_after_creating_group):
                with self.assertRaises(RuntimeError):
                    reader.create_graphs_no_pair(str(h5_path), "broken.step", "part")

            with h5py.File(h5_path, "r") as hf:
                self.assertNotIn("part", hf)

    def test_missing_step_file_clears_reader_state_and_raises(self):
        reader = converter_module.Read_Step_Model()
        reader.model_shape = object()
        reader.faces = [object()]
        reader.face_class = {0: "12"}

        with tempfile.TemporaryDirectory() as temp_dir:
            missing_path = Path(temp_dir) / "missing.step"
            with self.assertRaises(FileNotFoundError):
                reader.read_step_with_labels(str(missing_path))

        self.assertIsNone(reader.model_shape)
        self.assertEqual(reader.faces, [])
        self.assertEqual(reader.face_class, {})

    def test_bulk_conversion_reports_failed_models_as_an_error(self):
        def fail_conversion(*_):
            raise RuntimeError("simulated conversion failure")

        fake_reader = SimpleNamespace(create_graphs=fail_conversion)
        split_items = [
            {
                "sample_index": 0,
                "part_id": "broken",
                "split": "train",
                "step_path": "broken.step",
            }
        ]

        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "with_symmetry_prior"
            output_dir.mkdir()
            with patch.object(dataset_builder, "Read_Step_Model", return_value=fake_reader):
                with self.assertRaises(RuntimeError):
                    dataset_builder.convert_split(split_items, output_dir, include_symmetry=True)

            with open(output_dir / "conversion_failures.json", encoding="utf-8") as f:
                failures = dataset_builder.json.load(f)
            self.assertEqual(failures[0]["part_id"], "broken")
            self.assertIn("simulated conversion failure", failures[0]["error"])

    def test_edge_features_use_explicit_edge_index_for_multi_edges(self):
        edges_vector = [
            [1, 10.0, 11.0, 1, [0, 1], [-1, 2], [1, -1]],
            [2, 20.0, 22.0, 2, [0, 1], [3, -1], [-1, 1]],
        ]
        edges_u_list = np.stack(
            [
                np.full((12, 2), 101.0, dtype=np.float32),
                np.full((12, 2), 202.0, dtype=np.float32),
            ]
        )
        edge_index = [
            [0, 1, 0],
            [1, 0, 0],
            [0, 1, 1],
            [1, 0, 1],
        ]

        vectors, samples = edge_feature_treatment(edges_vector, edges_u_list, edge_index)

        np.testing.assert_allclose(vectors[:, 2], [11.0, 11.0, 22.0, 22.0])
        np.testing.assert_allclose(samples[:, 0, 0], [101.0, 101.0, 202.0, 202.0])


if __name__ == "__main__":
    unittest.main()


