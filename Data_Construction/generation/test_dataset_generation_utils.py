import math
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import dataset_generation_utils as generation_utils
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCC.Core.TopoDS import TopoDS_Compound
from OCC.Core.gp import gp_Pnt
from OCC.Extend.TopologyUtils import TopologyExplorer

from dataset_generation_utils import (
    label_histogram,
    sample_around,
    sample_base_parameters,
    sample_uniform_quaternion,
    transform_shape_and_labels,
    validate_feature_integration,
    validate_feature_tool_clearance,
    validate_feature_thickness,
    validate_label_map,
    validate_shape,
    validate_step_export,
)
from Create_dataset_mine import shape_with_fid_to_step
from Create_features_mine import feature_grouper


class DatasetGenerationUtilsTests(unittest.TestCase):
    def test_sample_around_respects_ratio(self):
        rng = random.Random(1234)
        values = [sample_around(100.0, 0.15, rng) for _ in range(1000)]

        self.assertGreaterEqual(min(values), 85.0)
        self.assertLessEqual(max(values), 115.0)
        self.assertGreater(max(values) - min(values), 25.0)

    def test_base_parameters_respect_sheet_and_bend_constraints(self):
        rng = random.Random(1234)

        for _ in range(100):
            params = sample_base_parameters(rng)
            self.assertEqual(params["flange_length"], 50.0)
            self.assertEqual(params["flange_width"], 90.0)
            self.assertGreaterEqual(params["flange_thickness"], 0.76)
            self.assertLessEqual(params["flange_thickness"], 0.84)
            for key, expected in generation_utils.BASE_PARAMETER_VALUES.items():
                if key != "flange_thickness":
                    self.assertEqual(params[key], expected)
            for key in (
                "bend_radius",
                "bend1_radius",
                "bend2_radius",
                "bend3_radius",
                "bend4_radius",
                "bend5_radius",
            ):
                self.assertGreater(params[key], params["flange_thickness"] * 1.5)

    def test_safe_shrink_factor_only_reduces_by_five_to_twenty_five_percent(self):
        rng = random.Random(1234)

        values = [generation_utils.sample_safe_shrink_factor(rng) for _ in range(1000)]

        self.assertGreaterEqual(min(values), 0.75)
        self.assertLessEqual(max(values), 0.95)
        self.assertGreater(max(values) - min(values), 0.18)

    def test_feature_group_uses_fixed_geometry_with_safe_shrink_only_for_three_types(self):
        random.seed(1234)
        params = sample_base_parameters(random.Random(1234))
        features = feature_grouper(**params).group_features()
        rib1 = features[7]
        common_groove1 = features[13]
        vent1 = features[15]
        array1 = features[17]

        self.assertEqual(rib1.rib_length, 7.0)
        self.assertEqual(rib1.rib_width, 3.0)

        self.assertEqual(common_groove1.groove_spacing, 27.0)
        self.assertAlmostEqual(common_groove1.groove_angle, math.radians(45.0))
        groove_scale = common_groove1.groove_length / 9.0
        self.assertGreaterEqual(groove_scale, 0.75)
        self.assertLessEqual(groove_scale, 0.95)
        self.assertAlmostEqual(common_groove1.groove_width / 6.0, groove_scale)

        self.assertEqual(vent1.vent_x_position, 25.0)
        self.assertEqual(vent1.vent_y_position, 45.0)
        vent_scale = vent1.first_radius / 2.0
        self.assertGreaterEqual(vent_scale, 0.75)
        self.assertLessEqual(vent_scale, 0.95)
        self.assertAlmostEqual(vent1.vent_spacing / 1.1, vent_scale)
        self.assertEqual(
            tuple(round(width / original, 12) for width, original in zip(vent1.hole_width, (1.0, 1.5, 2.0))),
            (round(vent_scale, 12),) * 3,
        )

        self.assertEqual(array1.array_x_position, 38.0)
        self.assertEqual(array1.array_y_position, 30.0)
        self.assertEqual(array1.array_num, (1, 10))
        array_scale = array1.array_length / 7.6
        self.assertGreaterEqual(array_scale, 0.75)
        self.assertLessEqual(array_scale, 0.95)
        self.assertAlmostEqual(array1.array_width / 1.5, array_scale)
        self.assertAlmostEqual(array1.array_spacing / 1.2, array_scale)

    def test_uniform_quaternion_is_normalized(self):
        rng = random.Random(1234)

        quaternion, record = sample_uniform_quaternion(rng)

        self.assertAlmostEqual(quaternion.Norm(), 1.0, places=7)
        self.assertAlmostEqual(sum(value * value for value in record), 1.0, places=7)

    def test_validate_shape_accepts_single_valid_solid(self):
        shape = BRepPrimAPI_MakeBox(10.0, 20.0, 1.0).Shape()

        result = validate_shape(shape)

        self.assertTrue(result["valid"], result["reasons"])
        self.assertEqual(result["solid_count"], 1)
        self.assertEqual(result["face_count"], 6)
        self.assertGreater(result["volume"], 0.0)

    def test_validate_shape_rejects_multiple_disconnected_solids(self):
        builder = BRep_Builder()
        compound = TopoDS_Compound()
        builder.MakeCompound(compound)
        builder.Add(compound, BRepPrimAPI_MakeBox(1.0, 1.0, 1.0).Shape())
        builder.Add(compound, BRepPrimAPI_MakeBox(2.0, 2.0, 2.0).Shape())

        result = validate_shape(compound)

        self.assertFalse(result["valid"])
        self.assertIn("solid_count_not_one", result["reasons"])

    def test_validate_shape_reports_overlapping_solids_as_self_intersection(self):
        builder = BRep_Builder()
        compound = TopoDS_Compound()
        builder.MakeCompound(compound)
        builder.Add(compound, BRepPrimAPI_MakeBox(10.0, 10.0, 10.0).Shape())
        builder.Add(
            compound,
            BRepPrimAPI_MakeBox(gp_Pnt(5.0, 5.0, 5.0), 10.0, 10.0, 10.0).Shape(),
        )

        result = validate_shape(compound)

        self.assertFalse(result["valid"])
        self.assertIn("self_intersection_error", result["reasons"])

    def test_validate_feature_thickness_rejects_mismatch(self):
        base_sheet = SimpleNamespace(flange_thickness=0.8)
        feature_groups = [
            [SimpleNamespace(flange_thickness=0.8)],
            [SimpleNamespace(flange_thickness=0.9)],
        ]

        result = validate_feature_thickness(base_sheet, feature_groups)

        self.assertFalse(result["valid"])
        self.assertEqual(result["mismatch_count"], 1)
        self.assertIn("feature_thickness_mismatch", result["reasons"])

    def test_validate_feature_integration_accepts_effective_cut(self):
        before = BRepPrimAPI_MakeBox(10.0, 10.0, 10.0).Shape()
        tool = BRepPrimAPI_MakeBox(gp_Pnt(5.0, 5.0, 5.0), 10.0, 10.0, 10.0).Shape()
        after = BRepAlgoAPI_Cut(before, tool).Shape()

        result = validate_feature_integration(before, after, "cut")

        self.assertTrue(result["valid"], result["reasons"])
        self.assertLess(result["volume_delta"], 0.0)

    def test_validate_feature_integration_rejects_noop_cut(self):
        before = BRepPrimAPI_MakeBox(10.0, 10.0, 10.0).Shape()
        tool = BRepPrimAPI_MakeBox(gp_Pnt(20.0, 20.0, 20.0), 1.0, 1.0, 1.0).Shape()
        after = BRepAlgoAPI_Cut(before, tool).Shape()

        result = validate_feature_integration(before, after, "cut")

        self.assertFalse(result["valid"])
        self.assertIn("boolean_operation_did_not_change_volume", result["reasons"])

    def test_validate_feature_integration_rejects_disconnected_fuse(self):
        before = BRepPrimAPI_MakeBox(10.0, 10.0, 10.0).Shape()
        tool = BRepPrimAPI_MakeBox(gp_Pnt(20.0, 20.0, 20.0), 1.0, 1.0, 1.0).Shape()
        after = BRepAlgoAPI_Fuse(before, tool).Shape()

        result = validate_feature_integration(before, after, "fuse")

        self.assertFalse(result["valid"])
        self.assertIn("solid_count_not_one", result["reasons"])

    def test_validate_feature_tool_clearance_rejects_overlap_between_different_features(self):
        first_tool = BRepPrimAPI_MakeBox(10.0, 10.0, 1.0).Shape()
        overlapping_tool = BRepPrimAPI_MakeBox(gp_Pnt(5.0, 5.0, 0.0), 10.0, 10.0, 1.0).Shape()

        result = validate_feature_tool_clearance([(4, first_tool)], overlapping_tool, 7)

        self.assertFalse(result["valid"])
        self.assertEqual(result["overlapping_feature_indices"], [4])

    def test_validate_feature_tool_clearance_allows_touching_or_same_feature_tools(self):
        first_tool = BRepPrimAPI_MakeBox(10.0, 10.0, 1.0).Shape()
        touching_tool = BRepPrimAPI_MakeBox(gp_Pnt(10.0, 0.0, 0.0), 10.0, 10.0, 1.0).Shape()
        same_feature_overlap = BRepPrimAPI_MakeBox(gp_Pnt(5.0, 5.0, 0.0), 10.0, 10.0, 1.0).Shape()

        touching = validate_feature_tool_clearance([(4, first_tool)], touching_tool, 7)
        same_feature = validate_feature_tool_clearance([(4, first_tool)], same_feature_overlap, 4)

        self.assertTrue(touching["valid"], touching["reasons"])
        self.assertTrue(same_feature["valid"], same_feature["reasons"])

    def test_random_transform_preserves_complete_face_labels(self):
        rng = random.Random(1234)
        shape = BRepPrimAPI_MakeBox(10.0, 20.0, 1.0).Shape()
        faces = list(TopologyExplorer(shape).faces())
        labels = {face: index % 13 for index, face in enumerate(faces)}

        transformed, transformed_labels, transform_record = transform_shape_and_labels(shape, labels, rng)

        transformed_faces = list(TopologyExplorer(transformed).faces())
        self.assertEqual(len(transformed_faces), len(faces))
        self.assertEqual(label_histogram(transformed_labels), label_histogram(labels))
        self.assertTrue(validate_label_map(transformed, transformed_labels)["valid"])
        self.assertEqual(len(transform_record["quaternion_xyzw"]), 4)
        self.assertEqual(len(transform_record["translation_xyz"]), 3)
        self.assertTrue(
            any(abs(value) > 1.0e-8 for value in transform_record["translation_xyz"])
            or not math.isclose(transform_record["quaternion_xyzw"][3], 1.0)
        )

    def test_exported_step_preserves_face_labels(self):
        shape = BRepPrimAPI_MakeBox(10.0, 20.0, 1.0).Shape()
        faces = list(TopologyExplorer(shape).faces())
        labels = {face: index % 13 for index, face in enumerate(faces)}
        with tempfile.TemporaryDirectory() as temp_dir:
            step_path = Path(temp_dir) / "labelled.step"

            shape_with_fid_to_step(str(step_path), shape, labels)
            result = validate_step_export(step_path, len(faces), label_histogram(labels))

        self.assertTrue(result["valid"], result["reasons"])


if __name__ == "__main__":
    unittest.main()


