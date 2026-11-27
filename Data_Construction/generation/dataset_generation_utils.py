import math
import random
from collections import Counter

from OCC.Core.BOPAlgo import BOPAlgo_CheckerSI
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Common
from OCC.Core.BRepBndLib import brepbndlib
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.Bnd import Bnd_Box
from OCC.Core.GProp import GProp_GProps
from OCC.Core.IFSelect import IFSelect_RetDone
from OCC.Core.STEPControl import STEPControl_Reader
from OCC.Core.StepRepr import StepRepr_RepresentationItem
from OCC.Core.TopTools import TopTools_ListOfShape
from OCC.Core.gp import gp_Quaternion, gp_Trsf, gp_Vec
from OCC.Extend.TopologyUtils import TopologyExplorer


BASE_PARAMETER_VALUES = {
    "flange_length": 50.0,
    "flange_width": 90.0,
    "flange_thickness": 0.8,
    "bend_radius": 3.0,
    "bend_height": 44.0,
    "bend1_radius": 4.0,
    "bend1_height": 5.0,
    "bend2_radius": 3.0,
    "bend2_length": 28.0,
    "bend3_radius": 2.0,
    "bend3_height": 30.0,
    "bend3_width": 60.0,
    "bend4_radius": 3.0,
    "bend4_height": 25.0,
    "bend4_width": 33.0,
    "bend5_radius": 2.5,
    "bend5_length": 17.0,
    "bend5_width": 50.0,
}


def sample_around(center, ratio, rng=None, minimum=1.0e-6):
    rng = rng or random
    center = float(center)
    half_span = abs(center) * float(ratio)
    return rng.uniform(max(minimum, center - half_span), center + half_span)


def sample_design_range(low, high, rng=None, ratio=0.15, minimum=1.0e-6):
    center = (float(low) + float(high)) * 0.5
    return sample_around(center, ratio, rng=rng, minimum=minimum)


def sample_safe_shrink_factor(rng=None):
    rng = rng or random
    return rng.uniform(0.75, 0.95)


def sample_base_parameters(rng=None, difficulty="standard"):
    rng = rng or random
    parameters = dict(BASE_PARAMETER_VALUES)
    difficulty = str(difficulty or "standard").lower()
    if difficulty == "hard":
        parameters.update(
            {
                "flange_length": rng.uniform(48.0, 68.0),
                "flange_width": rng.uniform(84.0, 112.0),
                "flange_thickness": rng.uniform(0.68, 1.15),
                "bend_height": rng.uniform(34.0, 58.0),
                "bend1_height": rng.uniform(4.0, 8.0),
                "bend2_length": rng.uniform(22.0, 38.0),
                "bend3_height": rng.uniform(22.0, 40.0),
                "bend3_width": rng.uniform(48.0, 78.0),
                "bend4_height": rng.uniform(19.0, 34.0),
                "bend4_width": rng.uniform(27.0, 43.0),
                "bend5_length": rng.uniform(12.0, 24.0),
                "bend5_width": rng.uniform(40.0, 64.0),
            }
        )
        for name, center in (
            ("bend_radius", 3.0),
            ("bend1_radius", 4.0),
            ("bend2_radius", 3.0),
            ("bend3_radius", 2.0),
            ("bend4_radius", 3.0),
            ("bend5_radius", 2.5),
        ):
            parameters[name] = rng.uniform(center * 0.65, center * 1.55)
    else:
        parameters["flange_thickness"] = rng.uniform(0.76, 0.84)
    minimum_bend_radius = parameters["flange_thickness"] * 1.5
    for name in (
        "bend_radius",
        "bend1_radius",
        "bend2_radius",
        "bend3_radius",
        "bend4_radius",
        "bend5_radius",
    ):
        parameters[name] = max(parameters[name], minimum_bend_radius + 1.0e-3)
    return parameters


def parameter_regime(parameters):
    """Coarse bins used to audit train/validate/test parameter distribution."""
    length = float(parameters.get("flange_length", 0.0))
    width = float(parameters.get("flange_width", 0.0))
    thickness = float(parameters.get("flange_thickness", 0.0))
    area = length * width
    slenderness = length / max(width, 1.0e-6)

    def bucket(value, low, high):
        if value < low:
            return "low"
        if value > high:
            return "high"
        return "mid"

    return {
        "area": bucket(area, 4300.0, 6500.0),
        "thickness": bucket(thickness, 0.78, 0.98),
        "slenderness": bucket(slenderness, 0.55, 0.72),
    }


def sample_uniform_quaternion(rng=None):
    rng = rng or random
    u1 = rng.random()
    u2 = rng.random()
    u3 = rng.random()
    sqrt_one_minus_u1 = math.sqrt(1.0 - u1)
    sqrt_u1 = math.sqrt(u1)
    x = sqrt_one_minus_u1 * math.sin(2.0 * math.pi * u2)
    y = sqrt_one_minus_u1 * math.cos(2.0 * math.pi * u2)
    z = sqrt_u1 * math.sin(2.0 * math.pi * u3)
    w = sqrt_u1 * math.cos(2.0 * math.pi * u3)
    quaternion = gp_Quaternion(x, y, z, w)
    quaternion.Normalize()
    return quaternion, [float(x), float(y), float(z), float(w)]


def bounding_box_dimensions(shape):
    box = Bnd_Box()
    brepbndlib.Add(shape, box)
    x_min, y_min, z_min, x_max, y_max, z_max = box.Get()
    return (
        max(0.0, x_max - x_min),
        max(0.0, y_max - y_min),
        max(0.0, z_max - z_min),
    )


def build_random_transform(shape, rng=None, translation_diagonal_ratio=2.0):
    rng = rng or random
    quaternion, quaternion_record = sample_uniform_quaternion(rng)
    dimensions = bounding_box_dimensions(shape)
    diagonal = math.sqrt(sum(value * value for value in dimensions))
    translation_limit = max(diagonal * float(translation_diagonal_ratio), 1.0)
    translation = [
        rng.uniform(-translation_limit, translation_limit)
        for _ in range(3)
    ]

    transform = gp_Trsf()
    transform.SetRotation(quaternion)
    transform.SetTranslationPart(gp_Vec(*translation))
    return transform, {
        "quaternion_xyzw": quaternion_record,
        "translation_xyz": [float(value) for value in translation],
        "source_bbox_dimensions": [float(value) for value in dimensions],
    }


def transform_shape_and_labels(shape, label_map, rng=None, translation_diagonal_ratio=2.0):
    transform, record = build_random_transform(
        shape,
        rng=rng,
        translation_diagonal_ratio=translation_diagonal_ratio,
    )
    builder = BRepBuilderAPI_Transform(shape, transform, True)
    transformed_shape = builder.Shape()
    mapped_faces = []
    for face, label in label_map.items():
        transformed_face = builder.ModifiedShape(face)
        if transformed_face.IsNull():
            raise RuntimeError("Rigid transform did not preserve a labelled face.")
        mapped_faces.append((transformed_face, int(label)))

    transformed_labels = {}
    for output_face in TopologyExplorer(transformed_shape).faces():
        matches = [label for mapped_face, label in mapped_faces if output_face.IsSame(mapped_face)]
        if len(matches) != 1:
            raise RuntimeError(
                "Rigid transform produced %d label matches for one output face." % len(matches)
            )
        transformed_labels[output_face] = matches[0]
    return transformed_shape, transformed_labels, record


def _shape_volume(shape):
    properties = GProp_GProps()
    brepgprop.VolumeProperties(shape, properties)
    return float(properties.Mass())


def validate_feature_tool_clearance(existing_tools, tool_shape, feature_index, volume_tolerance=1.0e-7):
    overlapping_feature_indices = []
    overlap_volumes = []
    for existing_feature_index, existing_tool in existing_tools:
        if int(existing_feature_index) == int(feature_index):
            continue
        builder = BRepAlgoAPI_Common(existing_tool, tool_shape)
        builder.Build()
        if not builder.IsDone():
            return {
                "valid": False,
                "reasons": ["feature_tool_intersection_check_failed"],
                "feature_index": int(feature_index),
                "overlapping_feature_indices": [int(existing_feature_index)],
                "overlap_volumes": [],
            }
        overlap_volume = _shape_volume(builder.Shape())
        if overlap_volume > float(volume_tolerance):
            overlapping_feature_indices.append(int(existing_feature_index))
            overlap_volumes.append(overlap_volume)

    reasons = ["feature_tools_overlap"] if overlapping_feature_indices else []
    return {
        "valid": not reasons,
        "reasons": reasons,
        "feature_index": int(feature_index),
        "overlapping_feature_indices": overlapping_feature_indices,
        "overlap_volumes": overlap_volumes,
    }


def _has_self_intersection_errors(shape):
    arguments = TopTools_ListOfShape()
    arguments.Append(shape)
    checker = BOPAlgo_CheckerSI()
    checker.SetArguments(arguments)
    checker.SetLevelOfCheck(5)
    checker.Perform()
    if checker.HasErrors():
        return True
    return checker.DS().Interferences().Size() > 0


def validate_feature_thickness(base_sheet, feature_groups, tolerance=1.0e-9):
    base_thickness = float(base_sheet.flange_thickness)
    mismatches = []
    for group_index, group in enumerate(feature_groups):
        for variant_index, feature in enumerate(group):
            feature_thickness = float(feature.flange_thickness)
            if abs(feature_thickness - base_thickness) > tolerance:
                mismatches.append(
                    {
                        "group_index": group_index,
                        "variant_index": variant_index,
                        "feature_type": type(feature).__name__,
                        "feature_thickness": feature_thickness,
                    }
                )
    reasons = ["feature_thickness_mismatch"] if mismatches else []
    return {
        "valid": not reasons,
        "reasons": reasons,
        "base_thickness": base_thickness,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
    }


def validate_feature_integration(before_shape, after_shape, operation, volume_tolerance=1.0e-7):
    operation = str(operation).lower()
    if operation not in {"cut", "fuse"}:
        raise ValueError("Unsupported boolean operation: %s" % operation)

    reasons = []
    if after_shape is None or after_shape.IsNull():
        return {
            "valid": False,
            "reasons": ["null_boolean_result"],
            "operation": operation,
            "solid_count": 0,
            "volume_before": _shape_volume(before_shape),
            "volume_after": 0.0,
            "volume_delta": -_shape_volume(before_shape),
        }

    solids = list(TopologyExplorer(after_shape).solids())
    volume_before = _shape_volume(before_shape)
    volume_after = _shape_volume(after_shape)
    volume_delta = volume_after - volume_before
    if len(solids) != 1:
        reasons.append("solid_count_not_one")
    if not BRepCheck_Analyzer(after_shape).IsValid():
        reasons.append("brep_check_invalid")
    if abs(volume_delta) <= float(volume_tolerance):
        reasons.append("boolean_operation_did_not_change_volume")
    elif operation == "cut" and volume_delta >= 0.0:
        reasons.append("cut_did_not_reduce_volume")
    elif operation == "fuse" and volume_delta <= 0.0:
        reasons.append("fuse_did_not_increase_volume")

    return {
        "valid": not reasons,
        "reasons": reasons,
        "operation": operation,
        "solid_count": len(solids),
        "volume_before": volume_before,
        "volume_after": volume_after,
        "volume_delta": volume_delta,
    }


def validate_shape(shape, check_self_intersections=True):
    reasons = []
    if shape is None or shape.IsNull():
        return {
            "valid": False,
            "reasons": ["null_shape"],
            "solid_count": 0,
            "face_count": 0,
            "volume": 0.0,
        }

    solids = list(TopologyExplorer(shape).solids())
    faces = list(TopologyExplorer(shape).faces())
    volume = _shape_volume(shape)
    if len(solids) != 1:
        reasons.append("solid_count_not_one")
    if not faces:
        reasons.append("no_faces")
    if volume <= 1.0e-8:
        reasons.append("non_positive_volume")
    if not BRepCheck_Analyzer(shape).IsValid():
        reasons.append("brep_check_invalid")
    if check_self_intersections and _has_self_intersection_errors(shape):
        reasons.append("self_intersection_error")

    return {
        "valid": not reasons,
        "reasons": reasons,
        "solid_count": len(solids),
        "face_count": len(faces),
        "volume": volume,
    }


def _find_same_face(face, candidates):
    for candidate in candidates:
        if face.IsSame(candidate):
            return candidate
    return None


def validate_label_map(shape, label_map, class_count=13):
    faces = list(TopologyExplorer(shape).faces())
    labelled_faces = list(label_map.keys())
    reasons = []
    if len(label_map) != len(faces):
        reasons.append("label_count_mismatch")

    missing_count = sum(_find_same_face(face, labelled_faces) is None for face in faces)
    if missing_count:
        reasons.append("unlabelled_faces")

    invalid_labels = [
        value
        for value in label_map.values()
        if not isinstance(value, int) or value < 0 or value >= class_count
    ]
    if invalid_labels:
        reasons.append("invalid_label_values")

    return {
        "valid": not reasons,
        "reasons": reasons,
        "face_count": len(faces),
        "label_count": len(label_map),
        "missing_count": missing_count,
    }


def label_histogram(label_map):
    return {
        str(label): int(count)
        for label, count in sorted(Counter(int(value) for value in label_map.values()).items())
    }


def read_step_label_summary(step_path):
    reader = STEPControl_Reader()
    status = reader.ReadFile(str(step_path))
    if status != IFSelect_RetDone:
        raise RuntimeError("Failed to read STEP file: %s" % step_path)

    reader.TransferRoots()
    shape = reader.OneShape()
    transfer_reader = reader.WS().TransferReader()
    faces = list(TopologyExplorer(shape, ignore_orientation=True).faces())
    labels = []
    for face in faces:
        item = transfer_reader.EntityFromShapeResult(face, 1)
        if item is None:
            labels.append("")
            continue
        representation_item = StepRepr_RepresentationItem.DownCast(item)
        labels.append(representation_item.Name().ToCString() if representation_item is not None else "")

    return {
        "shape": shape,
        "face_count": len(faces),
        "labels": labels,
        "label_histogram": {
            str(label): int(count)
            for label, count in sorted(Counter(labels).items(), key=lambda item: str(item[0]))
        },
    }


def validate_step_export(step_path, expected_face_count, expected_label_histogram):
    summary = read_step_label_summary(step_path)
    reasons = []
    if summary["face_count"] != int(expected_face_count):
        reasons.append("step_face_count_mismatch")
    if "" in summary["labels"]:
        reasons.append("step_unlabelled_faces")
    if summary["label_histogram"] != {
        str(label): int(count)
        for label, count in expected_label_histogram.items()
    }:
        reasons.append("step_label_histogram_mismatch")
    shape_validation = validate_shape(summary["shape"])
    if not shape_validation["valid"]:
        reasons.extend("step_" + reason for reason in shape_validation["reasons"])
    return {
        "valid": not reasons,
        "reasons": reasons,
        "face_count": summary["face_count"],
        "label_histogram": summary["label_histogram"],
        "shape_validation": shape_validation,
    }


