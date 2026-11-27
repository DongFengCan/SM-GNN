import random
import os
import sys
import json
import csv
import shutil
import hashlib
import math
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from collections import Counter
from pathlib import Path
from itertools import combinations
from Create_features_mine import (BaseSheet, FlangHole, Swelling, BendGroove, Rib, Rip, CommonHole, CommonGroove, Vent,
                            Array, ProfiledGroove, ProfiledArray, Bend, Roll, EarPlate, feature_grouper)
from dataset_generation_utils import (
    label_histogram,
    sample_base_parameters,
    parameter_regime,
    transform_shape_and_labels,
    validate_feature_integration,
    validate_feature_thickness,
    validate_feature_tool_clearance,
    validate_label_map,
    validate_shape,
    validate_step_export,
    read_step_label_summary,
)

from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse, BRepAlgoAPI_Common
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface, BRepAdaptor_Curve
from OCC.Core.Bnd import Bnd_Box
from OCC.Core.BRepBndLib import brepbndlib
from OCC.Core.BRepExtrema import BRepExtrema_DistShapeShape
from OCC.Extend.TopologyUtils import TopologyExplorer
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.GProp import GProp_GProps
from OCC.Core.STEPControl import STEPControl_Writer, STEPControl_StepModelType
from OCC.Core.IFSelect import IFSelect_RetDone
from OCC.Core.TCollection import TCollection_HAsciiString
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.STEPConstruct import stepconstruct


def ask_face_centroid(face):
    """Get the centroid of a B-Rep face."""
    mass_props = GProp_GProps()
    brepgprop.SurfaceProperties(face, mass_props)
    g_point = mass_props.CentreOfMass().Coord() # 
    coordinate = tuple(['{:.13f}'.format(i) for i in g_point])

    return coordinate


def ask_face_centroid_point(face):
    mass_props = GProp_GProps()
    brepgprop.SurfaceProperties(face, mass_props)
    return mass_props.CentreOfMass()


def ask_face_area(face):
    mass_props = GProp_GProps()
    brepgprop.SurfaceProperties(face, mass_props)
    return mass_props.Mass()


def point_distance(point_a, point_b):
    dx = point_a.X() - point_b.X()
    dy = point_a.Y() - point_b.Y()
    dz = point_a.Z() - point_b.Z()
    return (dx * dx + dy * dy + dz * dz) ** 0.5


def point_to_shape_distance(point, shape):
    vertex = BRepBuilderAPI_MakeVertex(point).Vertex()
    distance_calculator = BRepExtrema_DistShapeShape(vertex, shape)
    distance_calculator.Perform()
    if not distance_calculator.IsDone():
        return float("inf")
    return distance_calculator.Value()


def centroid_list(faces):
    face_centroid = []
    for face in faces:
        point = ask_face_centroid(face)
        face_centroid.append(point)

    return face_centroid

def shape_with_fid_to_step(filename, shape, label_map):
    # step

    # filename: step.
    # shape: .
    # label_map: B-rep.
    # return: None

    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_StepModelType(0))

    finder_p = writer.WS().TransferWriter().FinderProcess()

    face_set = list(TopologyExplorer(shape).faces())

    loc = TopLoc_Location()
    for face in face_set:
        #item = stepconstruct_FindEntity(finder_p, face, loc)
        item = stepconstruct.FindEntity(finder_p, face, loc)
        if item is None:
            print(face)
            continue
        item.SetName(TCollection_HAsciiString(str(label_map[face])))

    status = writer.Write(filename)
    if status != IFSelect_RetDone:
        raise RuntimeError(f"Failed to write STEP file: {filename}")

class Part_Label_creator(object):
    def __init__(self, difficulty="standard"):
        self.difficulty = str(difficulty or "standard").lower()
        self.active_label_sources = []
        self.label_centroid_tol = 1.0e-3
        self.label_surface_tol = 1.0e-3
        self.label_max_area_ratio = 2.0

    def create_features(self,flange_length, flange_width, flange_thickness, bend_radius, bend_height, bend1_radius,
                 bend1_height, bend2_radius, bend2_length, bend3_radius, bend3_height, bend3_width, bend4_radius,
                 bend4_height, bend4_width, bend5_radius, bend5_length, bend5_width):

        self.flange_length = float(flange_length)  # 
        self.flange_width = float(flange_width)  # 
        self.flange_thickness = float(flange_thickness)  # 
        self.bend_radius = float(bend_radius)  # 
        self.bend_height = float(bend_height)  # 
        self.bend1_radius = float(bend1_radius)  # 
        self.bend1_height = float(bend1_height)  # 
        self.bend2_radius = float(bend2_radius)  # 
        self.bend2_length = float(bend2_length)  # 
        self.bend3_radius = float(bend3_radius)  # 
        self.bend3_height = float(bend3_height)  # 
        self.bend3_width = float(bend3_width)  # 
        self.bend4_radius = float(bend4_radius)  # 
        self.bend4_height = float(bend4_height)  # 
        self.bend4_width = float(bend4_width)  # 
        self.bend5_radius = float(bend5_radius)  # 
        self.bend5_length = float(bend5_length)  # 
        self.bend5_width = float(bend5_width)  # 

        # 
        self.base_sheet, self.flang_hole1, self.flang_hole2, self.swelling1, self.swelling2, self.bend_groove1,\
        self.bend_groove2, self.rib1, self.rib2, self.rip1, self.rip2, self.common_hole1, self.common_hole2,\
        self.common_groove1, self.common_groove2, self.vent1, self.vent2, self.array1, self.array2,\
        self.profiled_groove1, self.profiled_groove2, self.profiled_array1, self.profiled_array2,\
        self.bend1, self.bend2, self.roll1, self.roll2, self.ear_plate1, self.ear_plate2 =\
        feature_grouper(self.flange_length, self.flange_width, self.flange_thickness, self.bend_radius,
                       self.bend_height, self.bend1_radius, self.bend1_height, self.bend2_radius, self.bend2_length,
                       self.bend3_radius, self.bend3_height, self.bend3_width, self.bend4_radius, self.bend4_height,
                       self.bend4_width, self.bend5_radius, self.bend5_length, self.bend5_width).group_features()

        flang_hole = [self.flang_hole1, self.flang_hole2]
        swelling = [self.swelling1, self.swelling2]
        bend_groove = [self.bend_groove1, self.bend_groove2]
        rib = [self.rib1, self.rib2]
        rip = [self.rip1, self.rip2]
        common_hole = [self.common_hole1, self.common_hole2]
        common_groove = [self.common_groove1, self.common_groove2]
        vent = [self.vent1, self.vent2]
        array = [self.array1, self.array2]
        profiled_groove = [self.profiled_groove1, self.profiled_groove2]
        profiled_array = [self.profiled_array1, self.profiled_array2]
        bend = [self.bend1, self.bend2]
        roll = [self.roll1, self.roll2]
        ear_plate = [self.ear_plate1, self.ear_plate2]
        self.feature_list = [flang_hole, swelling, bend_groove, rib,
                             rip, common_hole, common_groove, vent, array, profiled_groove, profiled_array,
                             bend, roll, ear_plate]

    def create_random_features(self):
        # 
        parameters = sample_base_parameters(difficulty=self.difficulty)
        self.sampled_base_parameters = parameters
        self.sampled_parameter_regime = parameter_regime(parameters)
        for name, value in parameters.items():
            setattr(self, name, value)

        # 
        self.base_sheet, self.flang_hole1, self.flang_hole2, self.swelling1, self.swelling2, self.bend_groove1,\
        self.bend_groove2, self.rib1, self.rib2, self.rip1, self.rip2, self.common_hole1, self.common_hole2,\
        self.common_groove1, self.common_groove2, self.vent1, self.vent2, self.array1, self.array2,\
        self.profiled_groove1, self.profiled_groove2, self.profiled_array1, self.profiled_array2,\
        self.bend1, self.bend2, self.roll1, self.roll2, self.ear_plate1, self.ear_plate2 =\
        feature_grouper(self.flange_length, self.flange_width, self.flange_thickness, self.bend_radius,
                       self.bend_height, self.bend1_radius, self.bend1_height, self.bend2_radius, self.bend2_length,
                       self.bend3_radius, self.bend3_height, self.bend3_width, self.bend4_radius, self.bend4_height,
                       self.bend4_width, self.bend5_radius, self.bend5_length, self.bend5_width,
                       difficulty=self.difficulty).group_features()

        flang_hole = [self.flang_hole1, self.flang_hole2]
        swelling = [self.swelling1, self.swelling2]
        bend_groove = [self.bend_groove1, self.bend_groove2]
        rib = [self.rib1, self.rib2]
        rip = [self.rip1, self.rip2]
        common_hole = [self.common_hole1, self.common_hole2]
        common_groove = [self.common_groove1, self.common_groove2]
        vent = [self.vent1, self.vent2]
        array = [self.array1, self.array2]
        profiled_groove = [self.profiled_groove1, self.profiled_groove2]
        profiled_array = [self.profiled_array1, self.profiled_array2]
        bend = [self.bend1, self.bend2]
        roll = [self.roll1, self.roll2]
        ear_plate = [self.ear_plate1, self.ear_plate2]
        self.feature_list = [flang_hole, swelling, bend_groove, rib,
                             rip, common_hole, common_groove, vent, array, profiled_groove, profiled_array,
                             bend, roll, ear_plate]

    def get_one_part_model(self,index_combination=[]):

        self.index_combination = index_combination  # 
        part_model = self.base_sheet.feature_local()

        # 
        for index, feature in enumerate(self.feature_list):
            if 0 <= index <= 3:
                if index in self.index_combination:
                    random_x = random.randrange(2)  # 
                    common_feature = feature[random_x]
                    part_model = BRepAlgoAPI_Cut(part_model, common_feature.cut_flange())
                    part_model = BRepAlgoAPI_Fuse(part_model.Shape(), common_feature.feature_local())
                    part_model = part_model.Shape()
                else:
                    pass

            elif 4 <= index <= 10:
                if index in self.index_combination:
                    random_y = random.randrange(2)
                    cut_feature = feature[random_y]
                    part_model = BRepAlgoAPI_Cut(part_model, cut_feature.feature_local())
                    part_model = part_model.Shape()
                else:
                    pass

            elif 11 <= index <= 13:
                if index in self.index_combination:
                    random_z = random.randrange(2)
                    fuse_feature = feature[random_z]
                    part_model = BRepAlgoAPI_Fuse(part_model, fuse_feature.feature_local())
                    part_model = part_model.Shape()
                else:
                    pass

        return part_model

    def get_one_part_model_mine(self, index_combination=[]):

        # 
        self.create_random_features()
        self.feature_integration_records = []
        self.feature_clearance_records = []
        self.selected_feature_tools = []
        self.selected_feature_variant_records = []
        self.feature_thickness_validation = validate_feature_thickness(self.base_sheet, self.feature_list)
        if not self.feature_thickness_validation["valid"]:
            raise RuntimeError(
                "feature_thickness:"
                + ",".join(self.feature_thickness_validation["reasons"])
            )
        # 
        self.prepare_for_labels()
        self._reset_active_label_sources()

        # 
        self.index_combination = index_combination
        # 
        part_model = self.base_sheet.feature_local()
        self._register_base_label_sources()

        # 
        for index, feature in enumerate(self.feature_list):
            if 0 <= index <= 3:
                if index in self.index_combination:
                    random_x = random.randrange(2)  # 
                    common_feature = feature[random_x]
                    self._record_selected_variant(index, random_x, common_feature)
                    self._register_selected_feature_label_sources(index, common_feature)
                    part_model = self._apply_feature_boolean(
                        part_model,
                        common_feature.cut_flange(),
                        "cut",
                        index,
                    )
                    part_model = self._apply_feature_boolean(
                        part_model,
                        common_feature.feature_local(),
                        "fuse",
                        index,
                    )
                else:
                    pass

            elif 4 <= index <= 10:
                if index in self.index_combination:
                    random_y = random.randrange(2)
                    cut_feature = feature[random_y]
                    self._record_selected_variant(index, random_y, cut_feature)
                    self._register_selected_feature_label_sources(index, cut_feature)
                    if index == 7 and hasattr(cut_feature, "feature_tools"):
                        part_model = self._apply_feature_cut_sequence(
                            part_model,
                            cut_feature.feature_local(),
                            cut_feature.feature_tools(),
                            index,
                        )
                    else:
                        part_model = self._apply_feature_boolean(
                            part_model,
                            cut_feature.feature_local(),
                            "cut",
                            index,
                        )
                else:
                    pass

            elif 11 <= index <= 13:
                if index in self.index_combination:
                    random_z = random.randrange(2)
                    fuse_feature = feature[random_z]
                    self._record_selected_variant(index, random_z, fuse_feature)
                    self._register_selected_feature_label_sources(index, fuse_feature)
                    part_model = self._apply_feature_boolean(
                        part_model,
                        fuse_feature.feature_local(),
                        "fuse",
                        index,
                    )
                else:
                    pass

        return part_model


    def _apply_feature_cut_sequence(self, part_model, combined_tool_shape, tool_shapes, feature_index):
        if int(feature_index) in (4, 6, 7):
            bend_clearance = validate_feature_tool_clearance(
                [(9, self.base_sheet.bend_part())],
                combined_tool_shape,
                feature_index,
            )
            if not bend_clearance["valid"]:
                self.feature_clearance_records.append(bend_clearance)
                raise RuntimeError(
                    f"feature_{feature_index}_base_bend_clearance:"
                    + ",".join(bend_clearance["reasons"])
                )
        clearance = validate_feature_tool_clearance(
            self.selected_feature_tools,
            combined_tool_shape,
            feature_index,
        )
        self.feature_clearance_records.append(clearance)
        if not clearance["valid"]:
            overlap_indices = ",".join(map(str, clearance["overlapping_feature_indices"]))
            raise RuntimeError(
                f"feature_{feature_index}_clearance:"
                + ",".join(clearance["reasons"])
                + f":overlaps={overlap_indices}"
            )
        self.selected_feature_tools.append((int(feature_index), combined_tool_shape))

        original_model = part_model
        result = part_model
        for tool_index, tool_shape in enumerate(tool_shapes):
            builder = BRepAlgoAPI_Cut(result, tool_shape)
            builder.Build()
            if not builder.IsDone():
                raise RuntimeError(f"feature_{feature_index}_cut_{tool_index}:boolean_builder_failed")
            result = builder.Shape()

        validation = validate_feature_integration(original_model, result, "cut")
        validation["feature_index"] = int(feature_index)
        validation["tool_count"] = int(len(tool_shapes))
        self.feature_integration_records.append(validation)
        if not validation["valid"]:
            raise RuntimeError(
                f"feature_{feature_index}_cut_sequence:"
                + ",".join(validation["reasons"])
            )
        return result


    def _apply_feature_boolean(self, part_model, tool_shape, operation, feature_index):
        if int(feature_index) in (4, 6, 7):
            bend_clearance = validate_feature_tool_clearance(
                [(9, self.base_sheet.bend_part())],
                tool_shape,
                feature_index,
            )
            if not bend_clearance["valid"]:
                self.feature_clearance_records.append(bend_clearance)
                raise RuntimeError(
                    f"feature_{feature_index}_base_bend_clearance:"
                    + ",".join(bend_clearance["reasons"])
                )
        clearance = validate_feature_tool_clearance(
            self.selected_feature_tools,
            tool_shape,
            feature_index,
        )
        self.feature_clearance_records.append(clearance)
        if not clearance["valid"]:
            overlap_indices = ",".join(map(str, clearance["overlapping_feature_indices"]))
            raise RuntimeError(
                f"feature_{feature_index}_clearance:"
                + ",".join(clearance["reasons"])
                + f":overlaps={overlap_indices}"
            )
        self.selected_feature_tools.append((int(feature_index), tool_shape))

        if operation == "cut":
            builder = BRepAlgoAPI_Cut(part_model, tool_shape)
        elif operation == "fuse":
            builder = BRepAlgoAPI_Fuse(part_model, tool_shape)
        else:
            raise ValueError(f"Unsupported feature boolean operation: {operation}")

        builder.Build()
        if not builder.IsDone():
            raise RuntimeError(f"feature_{feature_index}_{operation}:boolean_builder_failed")

        result = builder.Shape()
        validation = validate_feature_integration(part_model, result, operation)
        validation["feature_index"] = int(feature_index)
        self.feature_integration_records.append(validation)
        if not validation["valid"]:
            raise RuntimeError(
                f"feature_{feature_index}_{operation}:"
                + ",".join(validation["reasons"])
            )
        return result


    def _reset_active_label_sources(self):
        self.active_label_sources = []

    def _register_label_shape(self, shape, label, priority=10):
        for face in TopologyExplorer(shape).faces():
            self.active_label_sources.append(
                {
                    "label": int(label),
                    "face": face,
                    "centroid": ask_face_centroid_point(face),
                    "area": ask_face_area(face),
                    "priority": int(priority),
                }
            )

    def _register_z_wall_label_shape(self, shape, label, priority=10):
        faces = list(TopologyExplorer(shape).faces())
        if not faces:
            return
        z_values = [ask_face_centroid_point(face).Z() for face in faces]
        z_min = min(z_values)
        z_max = max(z_values)
        z_span = z_max - z_min
        if z_span <= 1.0e-8:
            selected_faces = faces
        else:
            tol = max(1.0e-6, z_span * 0.05)
            selected_faces = [
                face for face, z_value in zip(faces, z_values)
                if z_min + tol < z_value < z_max - tol
            ]
            if not selected_faces:
                selected_faces = faces
        for face in selected_faces:
            source_area = ask_face_area(face)
            if int(label) == 4:
                surface_tol = max(self.label_surface_tol, min(3.0, (source_area ** 0.5) * 0.95))
            else:
                surface_tol = max(self.label_surface_tol, min(0.2, (source_area ** 0.5) * 0.08))
            self.active_label_sources.append(
                {
                    "label": int(label),
                    "face": face,
                    "centroid": ask_face_centroid_point(face),
                    "area": source_area,
                    "priority": int(priority),
                    "surface_tol": surface_tol,
                }
            )

    def _register_bbox_label_shape(self, shape, label, priority=10, padding=0.0, z_mid_only=False):
        box = Bnd_Box()
        brepbndlib.Add(shape, box)
        xmin, ymin, zmin, xmax, ymax, zmax = box.Get()
        z_span = zmax - zmin
        self.active_label_sources.append(
            {
                "label": int(label),
                "priority": int(priority),
                "bbox": (
                    xmin - padding,
                    ymin - padding,
                    zmin - padding,
                    xmax + padding,
                    ymax + padding,
                    zmax + padding,
                ),
                "z_mid_range": (
                    zmin + max(1.0e-6, z_span * 0.08),
                    zmax - max(1.0e-6, z_span * 0.08),
                ) if z_mid_only and z_span > 1.0e-8 else None,
            }
        )

    def _register_vent_grille_label_source(self, feature, label=7, priority=0):
        z_margin = max(1.0e-6, float(feature.flange_thickness) * 0.08)
        for cx, cy, max_radius in getattr(feature, "vent_specs", []):
            self.active_label_sources.append(
                {
                    "label": int(label),
                    "priority": int(priority),
                    "vent_grille": {
                        "cx": float(cx),
                        "cy": float(cy),
                        "max_radius": float(max_radius),
                        "ring_bands": [
                            (float(inner_radius), float(outer_radius))
                            for inner_radius, outer_radius in getattr(feature, "ring_bands", [])
                        ],
                        "sector_count": int(getattr(feature, "sector_count", 1)),
                        "phase": float(getattr(feature, "vent_phase", 0.0)),
                        "sector_fill": getattr(feature, "vent_sector_fill", None),
                        "sector_gap_angle": float(getattr(feature, "sector_gap_angle", 0.0)),
                        "radial_rib_width": float(getattr(feature, "radial_rib_width", 1.0)),
                        "radial_tol": max(0.35, float(getattr(feature, "vent_spacing", 0.5)) * 0.75),
                        "z_range": (
                            z_margin,
                            float(feature.flange_thickness) - z_margin,
                        ),
                    },
                }
            )

    def _register_profile_hole_label_source(self, feature, label=8, priority=0):
        z_margin = max(1.0e-6, float(feature.flange_thickness) * 0.08)
        for spec in getattr(feature, "hole_specs", []):
            cx, cy, rx, ry = spec[:4]
            tol = max(0.35, float(feature.flange_thickness) * 0.45, max(float(rx), float(ry)) * 0.08)
            self.active_label_sources.append(
                {
                    "label": int(label),
                    "priority": int(priority),
                    "profile_hole": {
                        "cx": float(cx),
                        "cy": float(cy),
                        "rx": float(rx),
                        "ry": float(ry),
                        "tol": float(tol),
                        "z_range": (
                            z_margin,
                            float(feature.flange_thickness) - z_margin,
                        ),
                    },
                }
            )

    def _register_base_label_sources(self):
        self._register_label_shape(self.base_sheet.cut_flange(), 2, priority=5)
        self._register_label_shape(self.base_sheet.bend_part(), 9, priority=5)

    def _record_selected_variant(self, feature_index, variant_index, feature):
        record = {
            "feature_index": int(feature_index),
            "variant_index": int(variant_index),
            "class_name": feature.__class__.__name__,
            "variant_id": str(getattr(feature, "variant_id", feature.__class__.__name__)),
        }
        for name in (
            "profile_kind",
            "profile_count",
            "array_num",
            "bend5_angle",
            "segment_count",
            "hole_count",
            "split_segments",
            "ear_hole_count",
            "per_side_hole_count",
            "slot_count",
            "sector_count",
            "ring_count",
            "ring_bands",
            "max_outer_radius",
            "vent_sector_fill",
            "first_radius",
            "vent_spacing",
            "center_radius",
            "outer_radius",
            "slot_width",
            "ring_rib_width",
            "radial_rib_width",
            "sector_gap_angle",
            "cut_depth",
            "cluster_count",
            "rib_count",
            "rip_profile_kind",
            "rip_point_count",
            "edge_side",
            "plate_modes",
        ):
            if hasattr(feature, name):
                value = getattr(feature, name)
                if isinstance(value, tuple):
                    value = list(value)
                elif not isinstance(value, (str, int, float, bool, list, dict)):
                    try:
                        value = float(value)
                    except (TypeError, ValueError):
                        value = str(value)
                record[name] = value
        self.selected_feature_variant_records.append(record)

    def _register_selected_feature_label_sources(self, feature_index, feature):
        if feature_index == 0:
            self._register_label_shape(feature.cut_flange(), 0, priority=5)
            self._register_label_shape(feature.feature_local(), 0, priority=10)
        elif feature_index == 1:
            self._register_label_shape(feature.cut_flange(), 1, priority=5)
            self._register_label_shape(feature.feature_local(), 1, priority=10)
        elif feature_index == 2:
            self._register_label_shape(feature.cut_flange(), 2, priority=5)
            self._register_label_shape(feature.bend_part(), 9, priority=0)
        elif feature_index == 3:
            self._register_label_shape(feature.cut_flange(), 3, priority=5)
            self._register_label_shape(feature.feature_local(), 3, priority=0)
        elif feature_index == 4:
            rip_tool = feature.feature_local()
            self._register_z_wall_label_shape(rip_tool, 4, priority=0)
            self._register_bbox_label_shape(
                rip_tool,
                4,
                priority=0,
                padding=max(1.5, self.flange_thickness * 1.5),
                z_mid_only=True,
            )
        elif feature_index == 5:
            self._register_label_shape(feature.feature_local(), 5, priority=10)
        elif feature_index == 6:
            self._register_z_wall_label_shape(feature.feature_local(), 6, priority=10)
        elif feature_index == 7:
            vent_tool = feature.feature_local()
            self._register_z_wall_label_shape(vent_tool, 7, priority=10)
            self._register_bbox_label_shape(
                vent_tool,
                7,
                priority=10,
                padding=max(0.25, self.flange_thickness * 0.5),
                z_mid_only=True,
            )
            self._register_vent_grille_label_source(feature, 7, priority=0)
        elif feature_index == 8:
            profile_tool = feature.feature_local()
            self._register_z_wall_label_shape(profile_tool, 8, priority=10)
            self._register_bbox_label_shape(
                profile_tool,
                8,
                priority=10,
                padding=max(0.25, self.flange_thickness * 0.5),
                z_mid_only=True,
            )
            self._register_profile_hole_label_source(feature, 8, priority=0)
        elif feature_index == 9:
            self._register_label_shape(feature.feature_local(), 6, priority=10)
            self._register_label_shape(feature.bend_part(), 9, priority=0)
        elif feature_index == 10:
            self._register_label_shape(feature.feature_local(), 8, priority=10)
            self._register_label_shape(feature.bend_part(), 9, priority=0)
        elif feature_index == 11:
            self._register_label_shape(feature.bend_part(), 9, priority=0)
        elif feature_index == 12:
            self._register_label_shape(feature.feature_local(), 10, priority=10)
            self._register_label_shape(feature.groove_part(), 6, priority=0)
        elif feature_index == 13:
            self._register_label_shape(feature.feature_local(), 11, priority=10)
            self._register_label_shape(feature.hole_part(), 5, priority=0)

    def _match_face_label(self, face):
        point = ask_face_centroid_point(face)
        face_area = ask_face_area(face)
        centroid_matches = []
        for source in self.active_label_sources:
            if "face" not in source:
                continue
            distance = point_distance(point, source["centroid"])
            if distance <= self.label_centroid_tol and self._is_area_compatible(face_area, source):
                centroid_matches.append((distance, source["priority"], source["label"]))
        if centroid_matches:
            centroid_matches.sort(key=lambda item: (item[0], item[1]))
            return centroid_matches[0][2]

        surface_matches = []
        for source in self.active_label_sources:
            if "face" not in source:
                continue
            distance = point_to_shape_distance(point, source["face"])
            surface_tol = source.get("surface_tol", self.label_surface_tol)
            if distance <= surface_tol and self._is_area_compatible(face_area, source):
                surface_matches.append((distance, source["priority"], source["label"]))
        if surface_matches:
            surface_matches.sort(key=lambda item: (item[0], item[1]))
            return surface_matches[0][2]

        vent_grille_matches = []
        for source in self.active_label_sources:
            vent_grille = source.get("vent_grille")
            if vent_grille is None:
                continue
            if self._is_point_on_vent_grille_wall(point, vent_grille):
                vent_grille_matches.append((source["priority"], source["label"]))
        if vent_grille_matches:
            vent_grille_matches.sort(key=lambda item: item[0])
            return vent_grille_matches[0][1]

        profile_hole_matches = []
        for source in self.active_label_sources:
            profile_hole = source.get("profile_hole")
            if profile_hole is None:
                continue
            if self._is_point_on_profile_hole_wall(point, profile_hole):
                profile_hole_matches.append((source["priority"], source["label"]))
        if profile_hole_matches:
            profile_hole_matches.sort(key=lambda item: item[0])
            return profile_hole_matches[0][1]

        bbox_matches = []
        for source in self.active_label_sources:
            bbox = source.get("bbox")
            if bbox is None:
                continue
            xmin, ymin, zmin, xmax, ymax, zmax = bbox
            z_mid_range = source.get("z_mid_range")
            if z_mid_range is not None and not (z_mid_range[0] <= point.Z() <= z_mid_range[1]):
                continue
            if xmin <= point.X() <= xmax and ymin <= point.Y() <= ymax and zmin <= point.Z() <= zmax:
                bbox_matches.append((source["priority"], source["label"]))
        if bbox_matches:
            bbox_matches.sort(key=lambda item: item[0])
            return bbox_matches[0][1]

        return 12

    def _is_point_on_vent_grille_wall(self, point, vent_grille):
        z_min, z_max = vent_grille["z_range"]
        if not (z_min <= point.Z() <= z_max):
            return False

        dx = point.X() - vent_grille["cx"]
        dy = point.Y() - vent_grille["cy"]
        radius = (dx * dx + dy * dy) ** 0.5
        if radius <= 1.0e-8 or radius > vent_grille["max_radius"] + vent_grille["radial_tol"]:
            return False

        in_ring_band = False
        radial_tol = vent_grille["radial_tol"]
        for inner_radius, outer_radius in vent_grille["ring_bands"]:
            if inner_radius - radial_tol <= radius <= outer_radius + radial_tol:
                in_ring_band = True
                break
        if not in_ring_band:
            return False

        sector_count = max(1, int(vent_grille["sector_count"]))
        step = 2.0 * math.pi / sector_count
        angle = math.atan2(dy, dx)
        relative = (angle - float(vent_grille["phase"]) - step * 0.5 + step * 0.5) % step - step * 0.5
        angle_tol = max(0.03, radial_tol / max(radius, 1.0) * 0.5)
        sector_fill = vent_grille.get("sector_fill")
        if sector_fill is None:
            angular_trim = float(vent_grille.get("sector_gap_angle", 0.0))
            if angular_trim <= 0.0:
                angular_trim = float(vent_grille.get("radial_rib_width", 1.0)) / max(radius, 1.0)
            angular_trim = min(angular_trim, step * 0.72)
            sector_width = step - angular_trim
        else:
            sector_width = step * float(sector_fill)
        return abs(relative) <= sector_width * 0.5 + angle_tol

    def _is_point_on_profile_hole_wall(self, point, profile_hole):
        z_min, z_max = profile_hole["z_range"]
        if not (z_min <= point.Z() <= z_max):
            return False
        tol = float(profile_hole["tol"])
        return (
            abs(point.X() - profile_hole["cx"]) <= profile_hole["rx"] + tol
            and abs(point.Y() - profile_hole["cy"]) <= profile_hole["ry"] + tol
        )

    def _is_area_compatible(self, face_area, source):
        source_area = source.get("area", 0.0)
        if face_area <= 0.0 or source_area <= 0.0:
            return True
        max_area_ratio = 3.0 if int(source.get("label", -1)) == 4 else self.label_max_area_ratio
        return face_area <= source_area * max_area_ratio


    def prepare_for_labels(self):
        # 
        faces0 = TopologyExplorer(self.base_sheet.flange_part()).faces()
        faces0_1 = TopologyExplorer(self.base_sheet.bend_part()).faces()
        faces0_2 = TopologyExplorer(self.base_sheet.cut_flange()).faces() # 
        faces1 = TopologyExplorer(self.flang_hole1.feature_local()).faces()
        faces2 = TopologyExplorer(self.flang_hole2.feature_local()).faces()  # 0
        faces3 = TopologyExplorer(self.swelling1.feature_local()).faces()
        faces4 = TopologyExplorer(self.swelling2.feature_local()).faces()  # 1
        faces5 = TopologyExplorer(self.bend_groove1.cut_flange()).faces()
        faces5_1 = TopologyExplorer(self.bend_groove1.bend_part()).faces()
        faces6 = TopologyExplorer(self.bend_groove2.cut_flange()).faces()
        faces6_1 = TopologyExplorer(self.bend_groove2.bend_part()).faces()  # 2
        faces7 = TopologyExplorer(self.rib1.feature_local()).faces()
        faces7_1 = TopologyExplorer(self.rib1.bend_part()).faces()
        faces8 = TopologyExplorer(self.rib2.feature_local()).faces()
        faces8_1 = TopologyExplorer(self.rib2.bend_part()).faces()  # 3
        faces9 = TopologyExplorer(self.rip1.feature_local()).faces()
        faces10 = TopologyExplorer(self.rip2.feature_local()).faces()  # 4
        faces11 = TopologyExplorer(self.common_hole1.feature_local()).faces()
        faces12 = TopologyExplorer(self.common_hole2.feature_local()).faces()  # 5
        faces13 = TopologyExplorer(self.common_groove1.feature_local()).faces()
        faces14 = TopologyExplorer(self.common_groove2.feature_local()).faces()  # 6
        faces15 = TopologyExplorer(self.vent1.feature_local()).faces()
        faces16 = TopologyExplorer(self.vent2.feature_local()).faces()  # 7
        faces17 = TopologyExplorer(self.array1.feature_local()).faces()
        faces18 = TopologyExplorer(self.array2.feature_local()).faces()  # 8
        faces19 = TopologyExplorer(self.profiled_groove1.feature_local()).faces()
        faces19_1 = TopologyExplorer(self.profiled_groove1.bend_part()).faces()
        faces20 = TopologyExplorer(self.profiled_groove2.feature_local()).faces()
        faces20_1 = TopologyExplorer(self.profiled_groove2.bend_part()).faces()  # 9
        faces21 = TopologyExplorer(self.profiled_array1.feature_local()).faces()
        faces21_1 = TopologyExplorer(self.profiled_array1.bend_part()).faces()
        faces22 = TopologyExplorer(self.profiled_array2.feature_local()).faces()
        faces22_1 = TopologyExplorer(self.profiled_array2.bend_part()).faces()  # 10
        faces23 = TopologyExplorer(self.bend1.bend_part()).faces()
        faces24 = TopologyExplorer(self.bend2.bend_part()).faces()  # 11
        faces25 = TopologyExplorer(self.roll1.feature_local()).faces()
        faces25_1 = TopologyExplorer(self.roll1.groove_part()).faces()
        faces26 = TopologyExplorer(self.roll2.feature_local()).faces()
        faces26_1 = TopologyExplorer(self.roll2.groove_part()).faces()  # 12
        faces27 = TopologyExplorer(self.ear_plate1.feature_local()).faces()
        faces27_1 = TopologyExplorer(self.ear_plate1.hole_part()).faces()
        faces28 = TopologyExplorer(self.ear_plate2.feature_local()).faces()
        faces28_1 = TopologyExplorer(self.ear_plate2.hole_part()).faces()  # 13

        base_centroid = centroid_list(faces0)
        self.f0 = centroid_list(faces1) + centroid_list(faces2)
        self.f1 = centroid_list(faces3) + centroid_list(faces4)
        self.f2 = centroid_list(faces5) + centroid_list(faces6) + centroid_list(faces0_2)
        self.f3 = centroid_list(faces7) + centroid_list(faces8)
        self.f4 = centroid_list(faces9) + centroid_list(faces10)
        self.f5 = centroid_list(faces11) + centroid_list(faces12) + centroid_list(faces27_1) + centroid_list(faces28_1)
        self.f6 = centroid_list(faces13) + centroid_list(faces14) + centroid_list(faces19) + centroid_list(faces20)\
             + centroid_list(faces25_1) + centroid_list(faces26_1)
        self.f7 = centroid_list(faces15) + centroid_list(faces16)
        self.f8 = centroid_list(faces17) + centroid_list(faces18) + centroid_list(faces21) + centroid_list(faces22)
        f9_1 = centroid_list(faces23) + centroid_list(faces24) + centroid_list(faces5_1) + centroid_list(faces6_1)\
               + centroid_list(faces7_1) + centroid_list(faces8_1) + centroid_list(faces19_1)\
               + centroid_list(faces20_1) + centroid_list(faces21_1) + centroid_list(faces22_1)\
               + centroid_list(faces0_1)
        res1 = list(set(f9_1) & set(base_centroid))
        self.f9 = list(set(f9_1) - set(res1))
        f10_1 = centroid_list(faces25) + centroid_list(faces26)
        res2 = list(set(f10_1) & set(base_centroid))
        self.f10 = list(set(f10_1) - set(res2))
        self.f11 = centroid_list(faces27) + centroid_list(faces28)

    def generate_label(self,new_part):
        faces29 = TopologyExplorer(new_part).faces()
        id_map = {}
        if getattr(self, "active_label_sources", None):
            for face in faces29:
                id_map[face] = self._match_face_label(face)
            return id_map

        for i in faces29:
            point = ask_face_centroid(i)
            if point in self.f0:
                dic = {i: 0}        # 0
                id_map.update(dic)
            elif point in self.f1:
                dic = {i: 1}        # 1
                id_map.update(dic)
            elif point in self.f2:
                dic = {i: 2}        # 2   /
                id_map.update(dic)
            elif point in self.f3:
                dic = {i: 3}        # 3
                id_map.update(dic)
            elif point in self.f4:
                dic = {i: 4}        # 4
                id_map.update(dic)
            elif point in self.f5:
                dic = {i: 5}        # 5  /#13
                id_map.update(dic)
            elif point in self.f6:
                dic = {i: 6}        # 6  / # 9  /#12
                id_map.update(dic)
            elif point in self.f7:
                dic = {i: 7}        # 7
                id_map.update(dic)
            elif point in self.f8:
                dic = {i: 8}        # 8 /#10
                id_map.update(dic)
            elif point in self.f9:
                dic = {i: 9}        # 11 / # 9  /
                id_map.update(dic)
            elif point in self.f10:
                dic = {i: 10}       # 12
                id_map.update(dic)
            elif point in self.f11:
                dic = {i: 11}       # 13
                id_map.update(dic)
            else:
                dic = {i: 12}       # 
                id_map.update(dic)

        return id_map


SPLIT_NAMES = ("train", "validate", "test")
DEFAULT_SPLIT_RATIOS = {"train": 7.0, "validate": 1.5, "test": 1.5}
DEFAULT_COLLECTED_SPLIT_ASSIGNMENT = {
    "test1": "train",
    "test2": "train",
    "test6": "train",
    "test3": "validate",
    "test4": "validate",
    "test5": "test",
}

HARD_COMPLEX_FEATURE_COMBINATIONS = [
    [1, 3, 4, 5, 6, 7, 9, 10, 12, 13],
    [0, 3, 4, 5, 6, 7, 9, 10, 11, 12],
    [1, 4, 6, 7, 8, 9, 13],
    [0, 4, 5, 7, 8, 10, 11, 13],
    [1, 3, 5, 6, 8, 10, 12],
    [0, 1, 4, 6, 8, 9, 11, 13],
    [2, 3, 4, 5, 7, 9, 10, 12],
    [0, 2, 4, 6, 8, 10, 11],
    [1, 3, 4, 6, 7, 8, 12, 13],
    [0, 1, 5, 6, 8, 9, 10, 11],
    [2, 4, 5, 6, 7, 9, 12, 13],
    [0, 3, 4, 6, 8, 10, 12, 13],
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
    [0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13],
    [0, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13],
    [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13],
    [0, 1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
    [0, 2, 3, 5, 6, 7, 8, 9, 10, 11, 13],
    [1, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13],
    [0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 13],
    [0, 1, 3, 4, 6, 7, 8, 9, 10, 11, 12],
    [1, 2, 3, 4, 5, 7, 8, 9, 10, 12, 13],
    [0, 1, 4, 5, 6, 7, 8, 11, 12, 13],
]


def _counter_to_sorted_dict(values):
    return {
        str(key): int(count)
        for key, count in sorted(Counter(values).items(), key=lambda item: str(item[0]))
    }


def _topology_items(explorer, item_name):
    try:
        return list(getattr(explorer, item_name)())
    except Exception:
        return []


def topology_signature(shape, labels_histogram):
    topo = TopologyExplorer(shape, ignore_orientation=True)
    faces = _topology_items(topo, "faces")
    edges = _topology_items(topo, "edges")
    vertices = _topology_items(topo, "vertices")
    wires = _topology_items(topo, "wires")
    shells = _topology_items(topo, "shells")
    solids = _topology_items(topo, "solids")

    surface_types = []
    for face in faces:
        try:
            surface_types.append(int(BRepAdaptor_Surface(face, True).GetType()))
        except Exception:
            surface_types.append("unknown")

    curve_types = []
    for edge in edges:
        try:
            curve_types.append(int(BRepAdaptor_Curve(edge).GetType()))
        except Exception:
            curve_types.append("unknown")

    return {
        "face_count": len(faces),
        "edge_count": len(edges),
        "vertex_count": len(vertices),
        "wire_count": len(wires),
        "shell_count": len(shells),
        "solid_count": len(solids),
        "surface_type_histogram": _counter_to_sorted_dict(surface_types),
        "curve_type_histogram": _counter_to_sorted_dict(curve_types),
        "label_histogram": {
            str(label): int(count)
            for label, count in sorted(labels_histogram.items(), key=lambda item: int(item[0]))
        },
    }


def signature_key(signature):
    payload = json.dumps(signature, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def template_signature_key(feature_indices):
    if feature_indices is None:
        return ""
    return "features:" + ",".join(str(int(index)) for index in sorted(feature_indices))


def parse_split_ratios(split_ratios):
    if isinstance(split_ratios, dict):
        return {name: float(split_ratios[name]) for name in SPLIT_NAMES}
    if isinstance(split_ratios, str):
        parts = [part.strip() for part in split_ratios.replace(":", ",").split(",") if part.strip()]
        if len(parts) != 3:
            raise ValueError("split_ratios must contain three values for train, validate, test.")
        return {name: float(value) for name, value in zip(SPLIT_NAMES, parts)}
    values = list(split_ratios)
    if len(values) != 3:
        raise ValueError("split_ratios must contain three values for train, validate, test.")
    return {name: float(value) for name, value in zip(SPLIT_NAMES, values)}


def compute_split_targets(total_count, split_ratios):
    ratios = parse_split_ratios(split_ratios)
    ratio_sum = sum(ratios.values())
    raw_targets = {
        name: float(total_count) * ratios[name] / ratio_sum
        for name in SPLIT_NAMES
    }
    targets = {name: int(raw_targets[name]) for name in SPLIT_NAMES}
    remaining = int(total_count) - sum(targets.values())
    remainders = sorted(
        SPLIT_NAMES,
        key=lambda name: (raw_targets[name] - targets[name], ratios[name]),
        reverse=True,
    )
    for name in remainders[:remaining]:
        targets[name] += 1
    return targets


def _build_generated_candidate_worker(task):
    temp_step_path = Path(task["temp_step_path"])
    try:
        attempt_number = int(task["attempt_number"])
        attempt_seed = int(task["attempt_seed"])
        index_combination = list(task["feature_indices"])
        random.seed(attempt_seed)

        creator = Part_Label_creator(difficulty=task["difficulty"])
        canonical_shape = creator.get_one_part_model_mine(index_combination)
        canonical_validation = validate_shape(canonical_shape)
        if not canonical_validation["valid"]:
            raise RuntimeError("canonical_geometry:" + ",".join(canonical_validation["reasons"]))

        canonical_labels = creator.generate_label(canonical_shape)
        label_validation = validate_label_map(canonical_shape, canonical_labels)
        if not label_validation["valid"]:
            raise RuntimeError("canonical_labels:" + ",".join(label_validation["reasons"]))

        present_labels = {int(value) for value in canonical_labels.values()}
        missing_primary = Create_dataset_mine._required_primary_labels(index_combination) - present_labels
        if missing_primary:
            raise RuntimeError("selected_features_missing_labels:" + ",".join(map(str, sorted(missing_primary))))

        transformed_shape, transformed_labels, transform_record = transform_shape_and_labels(
            canonical_shape,
            canonical_labels,
            random,
        )
        transformed_validation = validate_shape(transformed_shape)
        if not transformed_validation["valid"]:
            raise RuntimeError("transformed_geometry:" + ",".join(transformed_validation["reasons"]))
        transformed_label_validation = validate_label_map(transformed_shape, transformed_labels)
        if not transformed_label_validation["valid"]:
            raise RuntimeError("transformed_labels:" + ",".join(transformed_label_validation["reasons"]))

        labels_histogram = label_histogram(transformed_labels)
        topo_signature = topology_signature(transformed_shape, labels_histogram)
        temp_step_path.parent.mkdir(parents=True, exist_ok=True)
        shape_with_fid_to_step(str(temp_step_path), transformed_shape, transformed_labels)
        step_validation = validate_step_export(
            temp_step_path,
            transformed_label_validation["face_count"],
            labels_histogram,
        )
        if not step_validation["valid"]:
            temp_step_path.unlink(missing_ok=True)
            raise RuntimeError("step_export:" + ",".join(step_validation["reasons"]))

        record = {
            "part_id": "",
            "source": "generated",
            "attempt_seed": attempt_seed,
            "total_attempt_number": attempt_number,
            "feature_indices": index_combination,
            "feature_variant_records": list(getattr(creator, "selected_feature_variant_records", [])),
            "template_signature_key": template_signature_key(index_combination),
            "feature_thickness_validation": creator.feature_thickness_validation,
            "feature_integration_records": creator.feature_integration_records,
            "feature_clearance_records": creator.feature_clearance_records,
            "base_parameters": {
                name: float(value)
                for name, value in creator.sampled_base_parameters.items()
            },
            "parameter_regime": dict(creator.sampled_parameter_regime),
            "transform": transform_record,
            "face_count": transformed_label_validation["face_count"],
            "label_histogram": labels_histogram,
            "topology_signature": topo_signature,
            "topology_signature_key": signature_key(topo_signature),
            "geometry": transformed_validation,
            "temp_step_path": str(temp_step_path),
            "combination_cycle": int(task["combination_cycle"]),
            "combination_attempt": int(task["combination_attempt"]),
        }
        return {"ok": True, "record": record}
    except Exception as error:
        temp_step_path.unlink(missing_ok=True)
        return {
            "ok": False,
            "attempt_number": int(task["attempt_number"]),
            "feature_indices": list(task["feature_indices"]),
            "error": f"{type(error).__name__}:{error}",
        }


class Create_dataset_mine():
    def __init__(
        self,
        part_number,
        output_root=str(Path(__file__).resolve().parents[2] / 'data' / 'SM_CAD_Model'),
        overwrite_output=True,
        random_seed=1234,
        max_attempts_per_combination=10,
        max_total_attempts=None,
        split_ratios=(7.0, 1.5, 1.5),
        collected_root=str(Path(__file__).resolve().parents[2] / 'data' / 'My_Collected_Model_labeled'),
        collected_split_assignment=None,
        require_train_all_labels=True,
        difficulty="standard",
        num_workers=1,
    ):
        self.number = int(part_number)
        self.output_root = Path(output_root)
        self.overwrite_output = overwrite_output
        self.random_seed = int(random_seed)
        self.max_attempts_per_combination = int(max_attempts_per_combination)
        self.split_ratios = parse_split_ratios(split_ratios)
        self.split_targets = compute_split_targets(self.number, self.split_ratios)
        self.collected_root = Path(collected_root) if collected_root else None
        self.collected_split_assignment = dict(
            collected_split_assignment or DEFAULT_COLLECTED_SPLIT_ASSIGNMENT
        )
        self.require_train_all_labels = bool(require_train_all_labels)
        self.difficulty = str(difficulty or "standard").lower()
        if self.difficulty not in {"standard", "hard"}:
            raise ValueError(f"Unknown dataset difficulty: {difficulty}")
        self.num_workers = max(1, int(num_workers or 1))
        self.max_total_attempts = (
            int(max_total_attempts)
            if max_total_attempts is not None
            else max(1000, self.number * 100)
        )
        self.failure_counts = Counter()
        self.total_attempts = 0
        self.generated_counts = {name: 0 for name in SPLIT_NAMES}
        self.split_counts = {name: 0 for name in SPLIT_NAMES}
        self.split_signature_owner = {}
        self.split_template_owner = {}
        self.train_labels_seen = set()

    def clear_existing_step_models(self):
        resolved_root = self.output_root.resolve()
        if str(resolved_root) == resolved_root.anchor:
            raise ValueError(f"Refuse to clear STEP files from drive root: {resolved_root}")
        self.output_root.mkdir(parents=True, exist_ok=True)
        removed_count = 0
        for step_path in resolved_root.rglob("*.step"):
            step_path.unlink()
            removed_count += 1
        for name in (
            "generation_manifest.jsonl",
            "generation_failure_summary.json",
            "generation_settings.json",
            "split_summary.json",
        ):
            path = resolved_root / name
            if path.exists():
                path.unlink()
        split_records = resolved_root / "split_records"
        if split_records.exists():
            shutil.rmtree(split_records)
        candidate_records = resolved_root / "_parallel_candidates"
        if candidate_records.exists():
            shutil.rmtree(candidate_records)
        print(f"Cleared {removed_count} old STEP files from {resolved_root}")

    def _feature_combinations(self):
        if self.difficulty == "hard":
            for item in HARD_COMPLEX_FEATURE_COMBINATIONS:
                yield list(item)
            return

        groups = (
            ([0, 1, 2, 3], range(1, 5)),
            ([4, 5, 6, 7, 8, 9, 10], range(1, 8)),
            ([11, 12, 13], range(1, 4)),
        )
        first = [item for count in groups[0][1] for item in combinations(groups[0][0], count)]
        second = [item for count in groups[1][1] for item in combinations(groups[1][0], count)]
        third = [item for count in groups[2][1] for item in combinations(groups[2][0], count)]
        for item_a in first:
            for item_b in second:
                for item_c in third:
                    yield list(item_a + item_b + item_c)

    @staticmethod
    def _required_primary_labels(index_combination):
        primary_labels = {
            0: 0,
            1: 1,
            2: 2,
            3: 3,
            4: 4,
            5: 5,
            6: 6,
            7: 7,
            8: 8,
            9: 6,
            10: 8,
            11: 9,
            12: 10,
            13: 11,
        }
        return {primary_labels[index] for index in index_combination}

    def _prepare_split_dirs(self):
        self.output_root.mkdir(parents=True, exist_ok=True)
        for split in SPLIT_NAMES:
            (self.output_root / split).mkdir(parents=True, exist_ok=True)

    def _remaining_split_capacity(self, split):
        return self.split_targets[split] - self.split_counts[split]

    def _all_split_targets_met(self):
        return all(self.split_counts[name] >= self.split_targets[name] for name in SPLIT_NAMES)

    def _normalise_label_histogram(self, histogram):
        normalised = {}
        for label, count in histogram.items():
            label_text = str(label)
            if not label_text:
                raise RuntimeError("Collected STEP contains an unlabelled face.")
            normalised[str(int(float(label_text)))] = int(count)
        return dict(sorted(normalised.items(), key=lambda item: int(item[0])))

    def _find_collected_step(self, part_id):
        if not self.collected_root:
            return None
        for suffix in (".step", ".STEP", ".stp", ".STP"):
            candidate = self.collected_root / f"{part_id}{suffix}"
            if candidate.exists():
                return candidate
        return None

    def _copy_collected_models(self):
        copied = []
        missing = []
        if not self.collected_root:
            return copied, missing
        for part_id, split in self.collected_split_assignment.items():
            if split == "val":
                split = "validate"
            if split not in SPLIT_NAMES:
                raise ValueError(f"Unknown collected split for {part_id}: {split}")
            source_path = self._find_collected_step(part_id)
            if source_path is None:
                missing.append(part_id)
                continue

            summary = read_step_label_summary(source_path)
            labels_histogram = self._normalise_label_histogram(summary["label_histogram"])
            topo_signature = topology_signature(summary["shape"], labels_histogram)
            topo_key = signature_key(topo_signature)
            record = {
                "part_id": part_id,
                "source": "collected_labeled",
                "source_step_path": str(source_path),
                "split": split,
                "face_count": summary["face_count"],
                "label_histogram": labels_histogram,
                "topology_signature": topo_signature,
                "topology_signature_key": topo_key,
            }
            self._ensure_record_can_commit(record)
            destination_path = self.output_root / split / f"{part_id}.step"
            shutil.copy2(source_path, destination_path)
            record["step_path"] = str(destination_path)
            self._commit_record(record)
            self._append_manifest(record)
            copied.append(record)
            print(f"Copied collected model {part_id} -> {split}: {destination_path}", flush=True)
        if missing:
            print(
                "Warning: missing collected STEP files: %s" % ", ".join(sorted(missing)),
                flush=True,
            )
        return copied, missing

    def _ensure_record_can_commit(self, record):
        split = record["split"]
        if self._remaining_split_capacity(split) <= 0:
            raise RuntimeError(f"split_target_already_full:{split}")
        signature = record["topology_signature_key"]
        owner = self.split_signature_owner.get(signature)
        if owner is not None and owner != split:
            raise RuntimeError(
                "topology_signature_cross_split_conflict:"
                f"signature already assigned to {owner}, cannot assign to {split}"
            )
        template = record.get("template_signature_key", "")
        if template:
            template_owner = self.split_template_owner.get(template)
            if template_owner is not None and template_owner != split:
                raise RuntimeError(
                    "template_signature_cross_split_conflict:"
                    f"template already assigned to {template_owner}, cannot assign to {split}"
                )

    def _commit_record(self, record):
        self._ensure_record_can_commit(record)
        split = record["split"]
        signature = record["topology_signature_key"]
        self.split_signature_owner.setdefault(signature, split)
        template = record.get("template_signature_key", "")
        if template:
            self.split_template_owner.setdefault(template, split)
        self.split_counts[split] += 1
        if record.get("source") == "generated":
            self.generated_counts[split] += 1
        if split == "train":
            self.train_labels_seen.update(int(label) for label in record["label_histogram"].keys())
        self._accepted_count += 1

    def _select_split_for_candidate(self, record):
        signature = record["topology_signature_key"]
        topology_owner = self.split_signature_owner.get(signature)
        template = record.get("template_signature_key", "")
        template_owner = self.split_template_owner.get(template) if template else None
        owners = {owner for owner in (topology_owner, template_owner) if owner is not None}
        if len(owners) > 1:
            raise RuntimeError(
                "topology_template_owner_conflict:"
                f"topology={topology_owner}, template={template_owner}"
            )
        if owners:
            owner = next(iter(owners))
            if self._remaining_split_capacity(owner) > 0:
                return owner
            raise RuntimeError(f"signature_owner_split_full:{owner}")

        candidates = [
            split
            for split in SPLIT_NAMES
            if self._remaining_split_capacity(split) > 0
        ]
        if not candidates:
            raise RuntimeError("all_split_targets_full")

        candidate_labels = {int(label) for label in record["label_histogram"].keys()}
        missing_train_labels = set(range(13)) - self.train_labels_seen
        if (
            self.require_train_all_labels
            and "train" in candidates
            and missing_train_labels
            and (candidate_labels & missing_train_labels)
        ):
            return "train"

        return max(
            candidates,
            key=lambda split: (
                self._remaining_split_capacity(split) / max(1, self.split_targets[split]),
                self._remaining_split_capacity(split),
            ),
        )

    def _remove_failed_step_candidates(self, part_id):
        for split in SPLIT_NAMES:
            failed_step_path = self.output_root / split / f"{part_id}.step"
            if failed_step_path.exists():
                failed_step_path.unlink()

    def _record_failure(self, reason):
        self.failure_counts[str(reason)] += 1

    def _parallel_task_iterator(self, combinations_list, temp_root):
        attempt_number = 0
        cycle_index = 0
        while attempt_number < self.max_total_attempts:
            for index_combination in combinations_list:
                for combination_attempt in range(1, self.max_attempts_per_combination + 1):
                    attempt_number += 1
                    if attempt_number > self.max_total_attempts:
                        return
                    yield {
                        "attempt_number": attempt_number,
                        "attempt_seed": self.random_seed + attempt_number - 1,
                        "feature_indices": list(index_combination),
                        "combination_cycle": cycle_index,
                        "combination_attempt": combination_attempt,
                        "difficulty": self.difficulty,
                        "temp_step_path": str(temp_root / f"candidate_{attempt_number}.step"),
                    }
            cycle_index += 1

    def _accept_parallel_record(self, record):
        temp_step_path = Path(record.pop("temp_step_path"))
        try:
            split = self._select_split_for_candidate(record)
            record["split"] = split
            record["part_id"] = self._accepted_count
            step_path = self.output_root / split / f"{record['part_id']}.step"
            step_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(temp_step_path), str(step_path))
            record["step_path"] = str(step_path)
            self._commit_record(record)
            self._append_manifest(record)
            print(
                f"Saved valid model {self._accepted_count}/{self.number} "
                f"[{record['split']} {self.split_counts[record['split']]}/{self.split_targets[record['split']]}]: "
                f"{record['step_path']} (attempt {record['total_attempt_number']})",
                flush=True,
            )
            self._save_failure_summary()
            return True
        except Exception as error:
            temp_step_path.unlink(missing_ok=True)
            reason = f"{type(error).__name__}:{error}"
            self._record_failure(reason)
            print(
                f"Rejected accepted candidate attempt {record.get('total_attempt_number')}, "
                f"features={record.get('feature_indices')}, reason={reason}",
                flush=True,
            )
            return False

    def _create_generated_parts_parallel(self, combinations_list):
        temp_root = self.output_root / "_parallel_candidates"
        if temp_root.exists():
            shutil.rmtree(temp_root)
        temp_root.mkdir(parents=True, exist_ok=True)

        task_iter = self._parallel_task_iterator(combinations_list, temp_root)
        pending = {}
        max_pending = max(self.num_workers * 2, self.num_workers)

        def submit_more(executor):
            while (
                len(pending) < max_pending
                and not self._all_split_targets_met()
                and self.total_attempts < self.max_total_attempts
            ):
                try:
                    task = next(task_iter)
                except StopIteration:
                    break
                self.total_attempts = max(self.total_attempts, int(task["attempt_number"]))
                pending[executor.submit(_build_generated_candidate_worker, task)] = task

        try:
            with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
                submit_more(executor)
                while pending and not self._all_split_targets_met():
                    done, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        task = pending.pop(future)
                        try:
                            result = future.result()
                        except Exception as error:
                            result = {
                                "ok": False,
                                "attempt_number": task["attempt_number"],
                                "feature_indices": task["feature_indices"],
                                "error": f"{type(error).__name__}:{error}",
                            }

                        if result.get("ok"):
                            self._accept_parallel_record(result["record"])
                        else:
                            reason = result.get("error", "unknown_parallel_worker_error")
                            self._record_failure(reason)
                            print(
                                f"Rejected attempt {result.get('attempt_number')}, "
                                f"features={result.get('feature_indices')}, reason={reason}",
                                flush=True,
                            )

                        if self.total_attempts >= self.max_total_attempts and not self._all_split_targets_met():
                            self._save_failure_summary()
                            raise RuntimeError(
                                f"Generation stopped after {self.total_attempts} attempts with "
                                f"{self._accepted_count}/{self.number} valid models. "
                                "Review generation_failure_summary.json before increasing max_total_attempts."
                            )
                    submit_more(executor)
                for future in pending:
                    future.cancel()
        finally:
            if temp_root.exists():
                shutil.rmtree(temp_root, ignore_errors=True)

    def _save_failure_summary(self):
        summary_path = self.output_root / "generation_failure_summary.json"
        summary = {
            "total_attempts": self.total_attempts,
            "accepted_models": self._accepted_count,
            "split_targets": self.split_targets,
            "split_counts": self.split_counts,
            "generated_counts": self.generated_counts,
            "rejected_attempts": int(sum(self.failure_counts.values())),
            "failure_counts": dict(sorted(self.failure_counts.items())),
        }
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    def _append_manifest(self, record):
        manifest_path = self.output_root / "generation_manifest.jsonl"
        with manifest_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.manifest_records.append(dict(record))

    def _write_split_records(self, collected_missing):
        records_dir = self.output_root / "split_records"
        records_dir.mkdir(parents=True, exist_ok=True)
        parameter_regime_counts = {split: Counter() for split in SPLIT_NAMES}
        fields = [
            "sample_index",
            "part_id",
            "split",
            "step_path",
            "source",
            "source_step_path",
            "topology_signature_key",
            "template_signature_key",
            "feature_indices",
            "feature_variant_records",
            "parameter_regime",
            "face_count",
            "label_histogram",
        ]
        rows = []
        for index, record in enumerate(self.manifest_records):
            regime = record.get("parameter_regime", {})
            for key, value in regime.items():
                parameter_regime_counts[record["split"]][f"{key}:{value}"] += 1
            rows.append(
                {
                    "sample_index": index,
                    "part_id": record["part_id"],
                    "split": record["split"],
                    "step_path": record["step_path"],
                    "source": record.get("source", "generated"),
                    "source_step_path": record.get("source_step_path", ""),
                    "topology_signature_key": record["topology_signature_key"],
                    "template_signature_key": record.get("template_signature_key", ""),
                    "feature_indices": json.dumps(record.get("feature_indices", []), ensure_ascii=False),
                    "feature_variant_records": json.dumps(
                        record.get("feature_variant_records", []),
                        ensure_ascii=False,
                    ),
                    "parameter_regime": json.dumps(record.get("parameter_regime", {}), ensure_ascii=False),
                    "face_count": record.get("face_count", ""),
                    "label_histogram": json.dumps(record.get("label_histogram", {}), ensure_ascii=False),
                }
            )

        csv_path = records_dir / "split_manifest.csv"
        with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        (records_dir / "split_manifest.json").write_text(
            json.dumps(rows, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        split_summary = {
            "requested_models": self.number,
            "split_ratios": self.split_ratios,
            "split_targets": self.split_targets,
            "split_counts": self.split_counts,
            "generated_counts": self.generated_counts,
            "collected_split_assignment": self.collected_split_assignment,
            "missing_collected_models": collected_missing,
            "train_labels_seen": sorted(self.train_labels_seen),
            "unique_topology_signatures": len(self.split_signature_owner),
            "unique_generated_templates": len(self.split_template_owner),
            "parameter_regime_counts": {
                split: dict(sorted(counts.items()))
                for split, counts in parameter_regime_counts.items()
            },
            "signature_policy": "one topology signature is assigned to exactly one split",
            "template_policy": "one generated feature_indices template is assigned to exactly one split",
        }
        (self.output_root / "split_summary.json").write_text(
            json.dumps(split_summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def _try_build_part(self, creator, index_combination, part_id):
        self.total_attempts += 1
        attempt_seed = self.random_seed + self.total_attempts - 1
        random.seed(attempt_seed)

        canonical_shape = creator.get_one_part_model_mine(index_combination)
        canonical_validation = validate_shape(canonical_shape)
        if not canonical_validation["valid"]:
            raise RuntimeError("canonical_geometry:" + ",".join(canonical_validation["reasons"]))

        canonical_labels = creator.generate_label(canonical_shape)
        label_validation = validate_label_map(canonical_shape, canonical_labels)
        if not label_validation["valid"]:
            raise RuntimeError("canonical_labels:" + ",".join(label_validation["reasons"]))

        present_labels = {int(value) for value in canonical_labels.values()}
        missing_primary = self._required_primary_labels(index_combination) - present_labels
        if missing_primary:
            raise RuntimeError("selected_features_missing_labels:" + ",".join(map(str, sorted(missing_primary))))

        transformed_shape, transformed_labels, transform_record = transform_shape_and_labels(
            canonical_shape,
            canonical_labels,
            random,
        )
        transformed_validation = validate_shape(transformed_shape)
        if not transformed_validation["valid"]:
            raise RuntimeError("transformed_geometry:" + ",".join(transformed_validation["reasons"]))
        transformed_label_validation = validate_label_map(transformed_shape, transformed_labels)
        if not transformed_label_validation["valid"]:
            raise RuntimeError("transformed_labels:" + ",".join(transformed_label_validation["reasons"]))

        labels_histogram = label_histogram(transformed_labels)
        topo_signature = topology_signature(transformed_shape, labels_histogram)
        record = {
            "part_id": part_id,
            "source": "generated",
            "attempt_seed": attempt_seed,
            "total_attempt_number": self.total_attempts,
            "feature_indices": list(index_combination),
            "feature_variant_records": list(getattr(creator, "selected_feature_variant_records", [])),
            "template_signature_key": template_signature_key(index_combination),
            "feature_thickness_validation": creator.feature_thickness_validation,
            "feature_integration_records": creator.feature_integration_records,
            "feature_clearance_records": creator.feature_clearance_records,
            "base_parameters": {
                name: float(value)
                for name, value in creator.sampled_base_parameters.items()
            },
            "parameter_regime": dict(creator.sampled_parameter_regime),
            "transform": transform_record,
            "face_count": transformed_label_validation["face_count"],
            "label_histogram": labels_histogram,
            "topology_signature": topo_signature,
            "topology_signature_key": signature_key(topo_signature),
            "geometry": transformed_validation,
        }
        split = self._select_split_for_candidate(record)
        record["split"] = split

        step_path = self.output_root / split / f"{part_id}.step"
        shape_with_fid_to_step(str(step_path), transformed_shape, transformed_labels)
        step_validation = validate_step_export(
            step_path,
            transformed_label_validation["face_count"],
            labels_histogram,
        )
        if not step_validation["valid"]:
            step_path.unlink(missing_ok=True)
            raise RuntimeError("step_export:" + ",".join(step_validation["reasons"]))

        record["step_path"] = str(step_path)
        return record

    def create_parts_with_h5_labels(self):
        if self.overwrite_output:
            self.clear_existing_step_models()
        self._prepare_split_dirs()
        self._accepted_count = 0
        self.total_attempts = 0
        self.failure_counts = Counter()
        self.generated_counts = {name: 0 for name in SPLIT_NAMES}
        self.split_counts = {name: 0 for name in SPLIT_NAMES}
        self.split_signature_owner = {}
        self.split_template_owner = {}
        self.train_labels_seen = set()
        self.manifest_records = []
        copied_collected, missing_collected = self._copy_collected_models()
        for split in SPLIT_NAMES:
            if self.split_counts[split] > self.split_targets[split]:
                raise RuntimeError(
                    f"Collected models exceed target count for {split}: "
                    f"{self.split_counts[split]} > {self.split_targets[split]}"
                )
        settings = {
            "requested_models": self.number,
            "difficulty": self.difficulty,
            "random_seed": self.random_seed,
            "num_workers": self.num_workers,
            "max_attempts_per_combination": self.max_attempts_per_combination,
            "max_total_attempts": self.max_total_attempts,
            "split_ratios": self.split_ratios,
            "split_targets": self.split_targets,
            "collected_root": str(self.collected_root) if self.collected_root else "",
            "collected_split_assignment": self.collected_split_assignment,
            "copied_collected_models": len(copied_collected),
            "missing_collected_models": missing_collected,
            "feature_combination_policy": (
                "checked_complex_hard_feature_pool"
                if self.difficulty == "hard"
                else "full_grouped_feature_combination_enumeration"
            ),
            "hard_feature_combination_count": (
                len(HARD_COMPLEX_FEATURE_COMBINATIONS)
                if self.difficulty == "hard"
                else 0
            ),
            "topology_split_policy": (
                "Each topology signature is assigned to exactly one split; "
                "repeated signatures may appear only inside that split."
            ),
            "template_split_policy": (
                "Each generated feature_indices template is assigned to exactly one split; "
                "the same generated template will not appear in train, validate, and test simultaneously."
            ),
            "train_label_coverage_requirement": "labels_0_to_12" if self.require_train_all_labels else "disabled",
            "base_dimensions": (
                "hard_randomized_length_width_bends"
                if self.difficulty == "hard"
                else "original_fixed_values"
            ),
            "base_thickness_range": [0.68, 1.15] if self.difficulty == "hard" else [0.76, 0.84],
            "feature_dimensions": (
                "hard_multi_variant_profiled_holes_continuous_bend_angles"
                if self.difficulty == "hard"
                else "original_fixed_values"
            ),
            "hard_variant_policy": (
                "hard mode may replace square-hole arrays with closed profiled-hole variants "
                "(rectangular, polygonal, concave-star, irregular, arc-mixed, and spline/freeform "
                "closed cutouts) and uses "
                "continuous jittered bend angles; slots/grooves remain slot-like rather than "
                "profiled-hole-like."
                if self.difficulty == "hard"
                else "disabled"
            ),
            "safe_shrink_feature_types": ["common_groove", "vent", "square_hole_array"],
            "safe_shrink_factor_range": [0.75, 0.95],
            "safe_shrink_policy": (
                "hard mode uses broad feature parameter sampling and geometry validation"
                if self.difficulty == "hard"
                else "one_uniform_scale_per_feature_instance; positions_angles_and_array_counts_fixed"
            ),
            "rigid_pose": "uniform_random_3d_rotation_and_bbox_relative_translation",
            "feature_thickness_guard": "all_features_must_match_base_sheet",
            "feature_integration_guard": "each_boolean_must_change_volume_and_keep_one_valid_solid",
            "feature_clearance_guard": "different selected feature tools must not overlap by positive volume",
        }
        (self.output_root / "generation_settings.json").write_text(
            json.dumps(settings, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        combinations_list = list(self._feature_combinations())
        random.Random(self.random_seed).shuffle(combinations_list)
        if self.num_workers > 1:
            self._create_generated_parts_parallel(combinations_list)
        else:
            creator = Part_Label_creator(difficulty=self.difficulty)
            cycle_index = 0
            while not self._all_split_targets_met():
                for index_combination in combinations_list:
                    if self._all_split_targets_met():
                        break
                    accepted = False
                    for combination_attempt in range(1, self.max_attempts_per_combination + 1):
                        if self.total_attempts >= self.max_total_attempts:
                            self._save_failure_summary()
                            raise RuntimeError(
                                f"Generation stopped after {self.total_attempts} attempts with "
                                f"{self._accepted_count}/{self.number} valid models. "
                                "Review generation_failure_summary.json before increasing max_total_attempts."
                            )
                        try:
                            record = self._try_build_part(creator, index_combination, self._accepted_count)
                        except Exception as error:
                            self._remove_failed_step_candidates(self._accepted_count)
                            reason = f"{type(error).__name__}:{error}"
                            self._record_failure(reason)
                            print(
                                f"Rejected attempt {self.total_attempts}, features={index_combination}, reason={reason}",
                                flush=True,
                            )
                            continue

                        record["combination_cycle"] = cycle_index
                        record["combination_attempt"] = combination_attempt
                        self._commit_record(record)
                        self._append_manifest(record)
                        accepted = True
                        print(
                            f"Saved valid model {self._accepted_count}/{self.number} "
                            f"[{record['split']} {self.split_counts[record['split']]}/{self.split_targets[record['split']]}]: "
                            f"{record['step_path']} (attempt {self.total_attempts})",
                            flush=True,
                        )
                        self._save_failure_summary()
                        break

                    if not accepted:
                        self._record_failure("combination_exhausted")
                cycle_index += 1

        missing_train_labels = sorted(set(range(13)) - self.train_labels_seen)
        if self.require_train_all_labels and missing_train_labels:
            self._save_failure_summary()
            raise RuntimeError(
                "Train split does not cover all feature labels. "
                f"Missing labels: {missing_train_labels}"
            )
        self._write_split_records(missing_collected)
        self._save_failure_summary()
        print(
            f"Dataset generation complete: {self._accepted_count} valid models from "
            f"{self.total_attempts} attempts. Split counts: {self.split_counts}.",
            flush=True,
        )


