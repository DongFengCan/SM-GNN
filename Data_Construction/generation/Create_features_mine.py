from math import sin, cos, radians, pi
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakePrism, BRepPrimAPI_MakeRevol
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse, BRepAlgoAPI_Common
from OCC.Core.BRep import BRep_Builder
from OCC.Core.gp import gp_Pnt, gp_Ax1, gp_Ax2, gp_Dir, gp_Circ, gp_Vec
from OCC.Core.GC import GC_MakeSegment, GC_MakeCircle, GC_MakeArcOfCircle
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeWire, BRepBuilderAPI_MakeFace
from OCC.Core.TopoDS import TopoDS_Compound
from OCC.Core.TColgp import TColgp_Array1OfPnt
from OCC.Core.GeomAPI import GeomAPI_PointsToBSpline
import random

from dataset_generation_utils import sample_design_range, sample_safe_shrink_factor


def _fuse_shape_list(shapes):
    shapes = [shape for shape in shapes if shape is not None]
    if not shapes:
        raise ValueError("No shapes to fuse.")
    fused = shapes[0]
    for shape in shapes[1:]:
        fused = BRepAlgoAPI_Fuse(fused, shape).Shape()
    return fused


def _compound_shape_list(shapes):
    shapes = [shape for shape in shapes if shape is not None]
    if not shapes:
        raise ValueError("No shapes to compound.")
    builder = BRep_Builder()
    compound = TopoDS_Compound()
    builder.MakeCompound(compound)
    for shape in shapes:
        builder.Add(compound, shape)
    return compound


def _make_wire_prism(edges, prism_vector):
    wire = BRepBuilderAPI_MakeWire()
    for edge in edges:
        wire.Add(edge)
    face = BRepBuilderAPI_MakeFace(wire.Wire())
    return BRepPrimAPI_MakePrism(face.Face(), prism_vector).Shape()


def _make_polygon_prism(points, prism_vector):
    edges = []
    for index, start in enumerate(points):
        end = points[(index + 1) % len(points)]
        edges.append(BRepBuilderAPI_MakeEdge(GC_MakeSegment(start, end).Value()).Edge())
    return _make_wire_prism(edges, prism_vector)


def _profiled_point_tuples(cx, cy, rx, ry, vertex_count, inner_ratio=0.58, jitter=0.0, phase=0.0):
    points = []
    use_inner = inner_ratio is not None and inner_ratio < 0.95
    total_vertices = int(vertex_count) * (2 if use_inner else 1)
    for index in range(total_vertices):
        angle = phase + 2.0 * 3.141592653589793 * index / total_vertices
        radius_factor = inner_ratio if use_inner and index % 2 else 1.0
        local_jitter = 1.0 + random.uniform(-jitter, jitter)
        points.append(
            (
                cx + rx * radius_factor * local_jitter * cos(angle),
                cy + ry * radius_factor * local_jitter * sin(angle),
            )
        )
    return tuple(points)


def _points_from_xy(point_xy):
    return [gp_Pnt(float(x), float(y), 0.0) for x, y in point_xy]


def _profiled_points(cx, cy, rx, ry, vertex_count, inner_ratio=0.58, jitter=0.0, phase=0.0):
    return _points_from_xy(
        _profiled_point_tuples(
            cx,
            cy,
            rx,
            ry,
            vertex_count,
            inner_ratio=inner_ratio,
            jitter=jitter,
            phase=phase,
        )
    )


def _line_edge(start, end):
    return BRepBuilderAPI_MakeEdge(GC_MakeSegment(start, end).Value()).Edge()


def _profile_bulge_point(start, end, cx, cy, rx, ry, segment_index, strength=0.11):
    mx = (start.X() + end.X()) * 0.5
    my = (start.Y() + end.Y()) * 0.5
    dx = mx - float(cx)
    dy = my - float(cy)
    length = (dx * dx + dy * dy) ** 0.5
    if length <= 1.0e-8:
        sx = end.X() - start.X()
        sy = end.Y() - start.Y()
        length = (sx * sx + sy * sy) ** 0.5
        if length <= 1.0e-8:
            return gp_Pnt(mx, my, 0.0)
        nx = -sy / length
        ny = sx / length
    else:
        nx = dx / length
        ny = dy / length
    sign = 1.0 if segment_index % 3 != 1 else -0.65
    chord = ((end.X() - start.X()) ** 2 + (end.Y() - start.Y()) ** 2) ** 0.5
    bulge = max(0.12, chord * strength, min(float(rx), float(ry)) * 0.04)
    return gp_Pnt(mx + nx * bulge * sign, my + ny * bulge * sign, 0.0)


def _bspline_edge(points):
    array = TColgp_Array1OfPnt(1, len(points))
    for index, point in enumerate(points, start=1):
        array.SetValue(index, point)
    curve = GeomAPI_PointsToBSpline(array).Curve()
    builder = BRepBuilderAPI_MakeEdge(curve)
    if not builder.IsDone():
        return _line_edge(points[0], points[-1])
    return builder.Edge()


def _profile_segment_edge(start, end, cx, cy, rx, ry, segment_kind, segment_index):
    if segment_kind == "arc":
        try:
            mid = _profile_bulge_point(start, end, cx, cy, rx, ry, segment_index, strength=0.13)
            builder = BRepBuilderAPI_MakeEdge(GC_MakeArcOfCircle(start, mid, end).Value())
            if builder.IsDone():
                return builder.Edge()
        except Exception:
            return _line_edge(start, end)
    if segment_kind == "spline":
        mid1 = gp_Pnt(
            start.X() * 0.66 + end.X() * 0.34,
            start.Y() * 0.66 + end.Y() * 0.34,
            0.0,
        )
        mid2 = gp_Pnt(
            start.X() * 0.34 + end.X() * 0.66,
            start.Y() * 0.34 + end.Y() * 0.66,
            0.0,
        )
        bulged = _profile_bulge_point(start, end, cx, cy, rx, ry, segment_index, strength=0.08)
        control1 = gp_Pnt((mid1.X() + bulged.X()) * 0.5, (mid1.Y() + bulged.Y()) * 0.5, 0.0)
        control2 = gp_Pnt((mid2.X() + bulged.X()) * 0.5, (mid2.Y() + bulged.Y()) * 0.5, 0.0)
        try:
            return _bspline_edge([start, control1, control2, end])
        except Exception:
            return _line_edge(start, end)
    return _line_edge(start, end)


def _profile_kind_point_xy(cx, cy, rx, ry, kind, vertex_count, inner_ratio, jitter, phase):
    if kind == "rect":
        return (
            (cx - rx, cy - ry),
            (cx + rx, cy - ry),
            (cx + rx, cy + ry),
            (cx - rx, cy + ry),
        )
    if kind == "hex":
        return _profiled_point_tuples(cx, cy, rx, ry, 6, inner_ratio=1.0, phase=phase)
    if kind == "octagon":
        return _profiled_point_tuples(cx, cy, rx, ry, 8, inner_ratio=1.0, phase=phase)
    if kind == "pentagon":
        return _profiled_point_tuples(cx, cy, rx, ry, 5, inner_ratio=1.0, jitter=jitter, phase=phase)
    if kind in {"concave_star", "asymmetric_star"}:
        return _profiled_point_tuples(
            cx,
            cy,
            rx,
            ry,
            vertex_count,
            inner_ratio=inner_ratio,
            jitter=jitter,
            phase=phase,
        )
    return _profiled_point_tuples(
        cx,
        cy,
        rx,
        ry,
        vertex_count,
        inner_ratio=1.0,
        jitter=jitter,
        phase=phase,
    )


def _profile_segment_kinds(kind, edge_count):
    if kind == "arc_mixed":
        return tuple("arc" if index % 2 == 0 else "line" for index in range(edge_count))
    if kind == "spline_mixed":
        return tuple("spline" if index % 3 != 1 else "arc" for index in range(edge_count))
    if kind == "curved_irregular":
        pattern = ("line", "arc", "spline", "arc")
        return tuple(pattern[index % len(pattern)] for index in range(edge_count))
    return tuple("line" for _ in range(edge_count))




def _angle_with_jitter(base_angles, jitter_deg=7.0, low=28.0, high=155.0):
    angle = random.choice(base_angles) + random.uniform(-jitter_deg, jitter_deg)
    return max(float(low), min(float(high), angle))


def _circle_prism(center, normal_dir, radius, prism_vector):
    circle = gp_Circ(gp_Ax2(center, normal_dir), radius)
    wire = BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(GC_MakeCircle(circle).Value()).Edge())
    face = BRepBuilderAPI_MakeFace(wire.Wire())
    return BRepPrimAPI_MakePrism(face.Face(), prism_vector).Shape()


def _offset_point(center, ux, uy, radius, angle):
    return gp_Pnt(
        center.X() + radius * (ux[0] * cos(angle) + uy[0] * sin(angle)),
        center.Y() + radius * (ux[1] * cos(angle) + uy[1] * sin(angle)),
        center.Z() + radius * (ux[2] * cos(angle) + uy[2] * sin(angle)),
    )


def _half_circle_prism(center, normal_dir, ux, uy, radius, start_angle, prism_vector):
    p1 = _offset_point(center, ux, uy, radius, start_angle)
    pm = _offset_point(center, ux, uy, radius, start_angle + pi * 0.5)
    p2 = _offset_point(center, ux, uy, radius, start_angle + pi)
    arc = BRepBuilderAPI_MakeEdge(GC_MakeArcOfCircle(p1, pm, p2).Value()).Edge()
    chord = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p2, p1).Value()).Edge()
    face = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(arc, chord).Wire())
    return BRepPrimAPI_MakePrism(face.Face(), prism_vector).Shape()


def _split_circle_prism(center, normal_dir, radius, prism_vector, phase=0.0):
    normal = (round(normal_dir.X(), 6), round(normal_dir.Y(), 6), round(normal_dir.Z(), 6))
    if abs(normal[1]) > 0.5:
        ux = (1.0, 0.0, 0.0)
        uy = (0.0, 0.0, 1.0)
    else:
        ux = (1.0, 0.0, 0.0)
        uy = (0.0, 1.0, 0.0)
    half1 = _half_circle_prism(center, normal_dir, ux, uy, radius, phase, prism_vector)
    half2 = _half_circle_prism(center, normal_dir, ux, uy, radius, phase + pi, prism_vector)
    return _fuse_shape_list([half1, half2])


def _capsule_points(cx, cy, length, width, angle, segments=10):
    radius = width * 0.5
    half_span = max(radius * 0.15, length * 0.5 - radius)
    ux, uy = cos(angle), sin(angle)
    c1x, c1y = cx - ux * half_span, cy - uy * half_span
    c2x, c2y = cx + ux * half_span, cy + uy * half_span
    points = []
    for index in range(segments + 1):
        theta = angle + pi / 2.0 - pi * index / segments
        points.append(gp_Pnt(c2x + radius * cos(theta), c2y + radius * sin(theta), 0.0))
    for index in range(segments + 1):
        theta = angle - pi / 2.0 - pi * index / segments
        points.append(gp_Pnt(c1x + radius * cos(theta), c1y + radius * sin(theta), 0.0))
    return points


def _annular_sector_points(cx, cy, inner_radius, outer_radius, start_angle, end_angle, segments=12):
    points = []
    for index in range(segments + 1):
        theta = start_angle + (end_angle - start_angle) * index / segments
        points.append(gp_Pnt(cx + outer_radius * cos(theta), cy + outer_radius * sin(theta), 0.0))
    if inner_radius <= 0.05:
        points.append(gp_Pnt(cx, cy, 0.0))
    else:
        for index in range(segments, -1, -1):
            theta = start_angle + (end_angle - start_angle) * index / segments
            points.append(gp_Pnt(cx + inner_radius * cos(theta), cy + inner_radius * sin(theta), 0.0))
    return points


def _point_on_xy_arc(cx, cy, radius, angle):
    return gp_Pnt(cx + radius * cos(angle), cy + radius * sin(angle), 0.0)


def _make_slot_prism(cx, cy, length, width, angle, prism_vector):
    radius = width * 0.5
    half_span = max(radius * 0.15, length * 0.5 - radius)
    ux, uy = cos(angle), sin(angle)
    px, py = -sin(angle), cos(angle)
    c1x, c1y = cx - ux * half_span, cy - uy * half_span
    c2x, c2y = cx + ux * half_span, cy + uy * half_span

    p1 = gp_Pnt(c1x + px * radius, c1y + py * radius, 0.0)
    p2 = gp_Pnt(c2x + px * radius, c2y + py * radius, 0.0)
    p3 = gp_Pnt(c2x - px * radius, c2y - py * radius, 0.0)
    p4 = gp_Pnt(c1x - px * radius, c1y - py * radius, 0.0)
    end_mid = gp_Pnt(c2x + ux * radius, c2y + uy * radius, 0.0)
    start_mid = gp_Pnt(c1x - ux * radius, c1y - uy * radius, 0.0)

    e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value()).Edge()
    e2 = BRepBuilderAPI_MakeEdge(GC_MakeArcOfCircle(p2, end_mid, p3).Value()).Edge()
    e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p4).Value()).Edge()
    e4 = BRepBuilderAPI_MakeEdge(GC_MakeArcOfCircle(p4, start_mid, p1).Value()).Edge()
    face = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(e1, e2, e3, e4).Wire())
    return BRepPrimAPI_MakePrism(face.Face(), prism_vector).Shape()


def _make_annular_sector_prism(cx, cy, inner_radius, outer_radius, start_angle, end_angle, prism_vector):
    center = gp_Pnt(cx, cy, 0.0)
    mid_angle = (start_angle + end_angle) * 0.5
    outer_start = _point_on_xy_arc(cx, cy, outer_radius, start_angle)
    outer_mid = _point_on_xy_arc(cx, cy, outer_radius, mid_angle)
    outer_end = _point_on_xy_arc(cx, cy, outer_radius, end_angle)
    outer_arc = BRepBuilderAPI_MakeEdge(
        GC_MakeArcOfCircle(outer_start, outer_mid, outer_end).Value()
    ).Edge()

    if inner_radius <= 0.05:
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(center, outer_start).Value()).Edge()
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(outer_end, center).Value()).Edge()
        wire = BRepBuilderAPI_MakeWire(e1, outer_arc, e2)
    else:
        inner_start = _point_on_xy_arc(cx, cy, inner_radius, start_angle)
        inner_mid = _point_on_xy_arc(cx, cy, inner_radius, mid_angle)
        inner_end = _point_on_xy_arc(cx, cy, inner_radius, end_angle)
        start_edge = BRepBuilderAPI_MakeEdge(GC_MakeSegment(inner_start, outer_start).Value()).Edge()
        end_edge = BRepBuilderAPI_MakeEdge(GC_MakeSegment(outer_end, inner_end).Value()).Edge()
        inner_arc = BRepBuilderAPI_MakeEdge(
            GC_MakeArcOfCircle(inner_end, inner_mid, inner_start).Value()
        ).Edge()
        wire = BRepBuilderAPI_MakeWire(start_edge, outer_arc, end_edge, inner_arc)

    face = BRepBuilderAPI_MakeFace(wire.Wire())
    return BRepPrimAPI_MakePrism(face.Face(), prism_vector).Shape()


def _make_circular_arc_slot_prism(cx, cy, centerline_radius, slot_width, start_angle, end_angle, prism_vector):
    half_width = slot_width * 0.5
    inner_radius = max(0.05, centerline_radius - half_width)
    outer_radius = centerline_radius + half_width
    center = gp_Pnt(cx, cy, 0.0)

    outer_circle = gp_Circ(gp_Ax2(center, gp_Dir(0.0, 0.0, 1.0)), outer_radius)
    inner_circle = gp_Circ(gp_Ax2(center, gp_Dir(0.0, 0.0, 1.0)), inner_radius)
    outer_start = _point_on_xy_arc(cx, cy, outer_radius, start_angle)
    outer_end = _point_on_xy_arc(cx, cy, outer_radius, end_angle)
    inner_start = _point_on_xy_arc(cx, cy, inner_radius, start_angle)
    inner_end = _point_on_xy_arc(cx, cy, inner_radius, end_angle)

    outer_arc = BRepBuilderAPI_MakeEdge(
        GC_MakeArcOfCircle(outer_circle, start_angle, end_angle, True).Value()
    ).Edge()
    inner_arc = BRepBuilderAPI_MakeEdge(
        GC_MakeArcOfCircle(inner_circle, end_angle, start_angle, False).Value()
    ).Edge()

    end_center = _point_on_xy_arc(cx, cy, centerline_radius, end_angle)
    end_tangent = (-sin(end_angle), cos(end_angle))
    end_mid = gp_Pnt(
        end_center.X() + half_width * end_tangent[0],
        end_center.Y() + half_width * end_tangent[1],
        0.0,
    )
    end_cap = BRepBuilderAPI_MakeEdge(GC_MakeArcOfCircle(outer_end, end_mid, inner_end).Value()).Edge()

    start_center = _point_on_xy_arc(cx, cy, centerline_radius, start_angle)
    start_tangent = (-sin(start_angle), cos(start_angle))
    start_mid = gp_Pnt(
        start_center.X() - half_width * start_tangent[0],
        start_center.Y() - half_width * start_tangent[1],
        0.0,
    )
    start_cap = BRepBuilderAPI_MakeEdge(GC_MakeArcOfCircle(inner_start, start_mid, outer_start).Value()).Edge()

    face = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(outer_arc, end_cap, inner_arc, start_cap).Wire())
    return BRepPrimAPI_MakePrism(face.Face(), prism_vector).Shape()

class BaseSheet(object):  # 
    def __init__(self, flange_length, flange_width, flange_thickness, bend_radius,
                 bend_height, bend1_radius,bend1_height, bend2_radius,
                 bend2_length, bend3_radius, bend3_height, bend3_width, groove1_length,groove1_width,
                 bend4_radius, bend4_height, bend4_width, groove2_length, groove2_width, bend5_radius,
                 bend5_length, bend5_width, groove3_length, groove3_width):

        self.flange_length = float(flange_length)  # 
        self.flange_width = float(flange_width)  # 
        self.flange_thickness = float(flange_thickness)  # ?
        self.bend_radius = float(bend_radius)  # ?
        self.bend_height = float(bend_height)  # ?
        self.bend1_radius = float(bend1_radius)  # 
        self.bend1_height = float(bend1_height)  # 
        self.bend2_radius = float(bend2_radius)  # ?
        self.bend2_length = float(bend2_length)  # ?
        self.bend3_radius = float(bend3_radius)  # ?
        self.bend3_height = float(bend3_height)  # ?
        self.bend3_width = float(bend3_width)  # ?
        self.groove1_length = float(groove1_length)  # ?
        self.groove1_width = float(groove1_width)  # ?
        self.bend4_radius = float(bend4_radius)  # ?
        self.bend4_height = float(bend4_height)  # ?
        self.bend4_width = float(bend4_width)  # ?
        self.groove2_length = float(groove2_length)  # ?
        self.groove2_width = float(groove2_width)  # ?
        self.bend5_angle = float(radians(70))  # ?
        self.bend5_radius = float(bend5_radius)  # ?
        self.bend5_length = float(bend5_length)  # ?
        self.bend5_width = float(bend5_width)  # ?
        self.groove3_length = float(groove3_length)  # ?
        self.groove3_width = float(groove3_width)  # ?

    def base_flange(self):  # 
        p1 = gp_Pnt(0., 0., 0.)  # 
        p2 = gp_Pnt(self.flange_length, 0., 0.)
        p3 = gp_Pnt(0., self.flange_width, 0.)
        p4 = gp_Pnt(self.flange_length, self.flange_width, 0.)  # ?
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value()).Edge()
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p3).Value()).Edge()
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p2, p4).Value()).Edge()
        e4 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p4).Value()).Edge()  # 
        f1 = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(e1, e2, e3, e4).Wire())  # 
        flange = BRepPrimAPI_MakePrism(f1.Face(), gp_Vec(0., 0., self.flange_thickness))  # 

        return flange.Shape()

    def bend_part1(self):
        c1 = gp_Pnt(0., 0., self.bend_radius)  # 
        circle1 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 1., 0.)), self.bend_radius)  # 
        circle2 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 1., 0.)), self.bend_radius - self.flange_thickness)  # 
        circle_arc1 = GC_MakeArcOfCircle(circle1, radians(180), radians(270), True)  # ?
        circle_arc2 = GC_MakeArcOfCircle(circle2, radians(180), radians(270), True)  # ?
        circle_arc_e1 = BRepBuilderAPI_MakeEdge(circle_arc1.Value())  # 
        circle_arc_e2 = BRepBuilderAPI_MakeEdge(circle_arc2.Value())  # 
        p1 = gp_Pnt(-self.bend_radius, 0., self.bend_radius)
        p2 = gp_Pnt(self.flange_thickness - self.bend_radius, 0., self.bend_radius)
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value())
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(0., 0., 0.), gp_Pnt(0., 0., self.flange_thickness)).Value())
        circle_arc_w1 = BRepBuilderAPI_MakeWire(circle_arc_e1.Edge(), e1.Edge(), circle_arc_e2.Edge(), e2.Edge())
        circle_arc_f1 = BRepBuilderAPI_MakeFace(circle_arc_w1.Wire())  # 
        arc1 = BRepPrimAPI_MakePrism(circle_arc_f1.Face(), gp_Vec(0., self.flange_width, 0.))  # ?

        c2 = gp_Pnt(self.flange_length, 0., self.bend1_radius)  # 
        circle3 = gp_Circ(gp_Ax2(c2, gp_Dir(0., 1., 0.)), self.bend1_radius)  # 
        circle4 = gp_Circ(gp_Ax2(c2, gp_Dir(0., 1., 0.)), self.bend1_radius - self.flange_thickness)  # 
        circle_arc3 = GC_MakeArcOfCircle(circle3, radians(90), radians(180), True)  # ?
        circle_arc4 = GC_MakeArcOfCircle(circle4, radians(90), radians(180), True)  # ?
        circle_arc_e3 = BRepBuilderAPI_MakeEdge(circle_arc3.Value())  # 
        circle_arc_e4 = BRepBuilderAPI_MakeEdge(circle_arc4.Value())  # 
        p3 = gp_Pnt(self.flange_length + self.bend1_radius, 0., self.bend1_radius)
        p4 = gp_Pnt(self.flange_length + self.bend1_radius - self.flange_thickness, 0., self.bend1_radius)
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p4).Value())
        e4 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(self.flange_length, 0., 0.),
                                                    gp_Pnt(self.flange_length, 0., self.flange_thickness)).Value())
        circle_arc_w2 = BRepBuilderAPI_MakeWire(circle_arc_e3.Edge(), e3.Edge(), circle_arc_e4.Edge(), e4.Edge())
        circle_arc_f2 = BRepBuilderAPI_MakeFace(circle_arc_w2.Wire())  # 
        arc2 = BRepPrimAPI_MakePrism(circle_arc_f2.Face(), gp_Vec(0., self.flange_width, 0.))  # ?

        c3 = gp_Pnt(self.flange_length + self.bend1_radius + self.bend2_radius - self.flange_thickness, 0.,
                    self.bend1_radius + self.bend1_height)  # 
        circle5 = gp_Circ(gp_Ax2(c3, gp_Dir(0., 1., 0.)), self.bend2_radius)  # 
        circle6 = gp_Circ(gp_Ax2(c3, gp_Dir(0., 1., 0.)), self.bend2_radius - self.flange_thickness)  # 
        circle_arc5 = GC_MakeArcOfCircle(circle5, -radians(90), radians(0), True)  # ?
        circle_arc6 = GC_MakeArcOfCircle(circle6, -radians(90), radians(0), True)  # ?
        circle_arc_e5 = BRepBuilderAPI_MakeEdge(circle_arc5.Value())  # 
        circle_arc_e6 = BRepBuilderAPI_MakeEdge(circle_arc6.Value())  # 
        p5 = gp_Pnt(self.flange_length + self.bend1_radius + self.bend2_radius - self.flange_thickness, 0.,
                    self.bend1_radius + self.bend1_height + self.bend2_radius)
        p6 = gp_Pnt(self.flange_length + self.bend1_radius + self.bend2_radius - self.flange_thickness, 0.,
                    self.bend1_radius + self.bend1_height + self.bend2_radius - self.flange_thickness)
        p7 = gp_Pnt(self.flange_length + self.bend1_radius, 0., self.bend1_radius + self.bend1_height)
        p8 = gp_Pnt(self.flange_length + self.bend1_radius - self.flange_thickness, 0.,
                    self.bend1_radius + self.bend1_height)
        e5 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p5, p6).Value())
        e6 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p7, p8).Value())  # 
        circle_arc_w3 = BRepBuilderAPI_MakeWire(circle_arc_e5.Edge(), e5.Edge(), circle_arc_e6.Edge(), e6.Edge())
        circle_arc_f3 = BRepBuilderAPI_MakeFace(circle_arc_w3.Wire())  # 
        arc3 = BRepPrimAPI_MakePrism(circle_arc_f3.Face(), gp_Vec(0., self.flange_width, 0.))  # ?
        bend_arc = BRepAlgoAPI_Fuse(BRepAlgoAPI_Fuse(arc1.Shape(), arc2.Shape()).Shape(), arc3.Shape())

        return bend_arc.Shape()

    def flange_part1(self):  # 
        p1 = gp_Pnt(-self.bend_radius, 0., self.bend_radius)
        p2 = gp_Pnt(self.flange_thickness - self.bend_radius, 0., self.bend_radius)
        p3 = gp_Pnt(-self.bend_radius, self.flange_width, self.bend_radius)
        p4 = gp_Pnt(self.flange_thickness - self.bend_radius, self.flange_width, self.bend_radius)
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value()).Edge()
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p3).Value()).Edge()
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p2, p4).Value()).Edge()
        e4 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p4).Value()).Edge()
        edge_flange_f1 = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(e1, e2, e3, e4).Wire())  # ?
        flange1 = BRepPrimAPI_MakePrism(edge_flange_f1.Face(), gp_Vec(0., 0., self.bend_height))  # 

        p5 = gp_Pnt(self.flange_length + self.bend1_radius, 0., self.bend1_radius)
        p6 = gp_Pnt(self.flange_length + self.bend1_radius - self.flange_thickness, 0., self.bend1_radius)
        p7 = gp_Pnt(self.flange_length + self.bend1_radius, self.flange_width, self.bend1_radius)
        p8 = gp_Pnt(self.flange_length + self.bend1_radius - self.flange_thickness, self.flange_width,
                    self.bend1_radius)
        e5 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p5, p6).Value()).Edge()
        e6 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p5, p7).Value()).Edge()
        e7 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p6, p8).Value()).Edge()
        e8 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p7, p8).Value()).Edge()
        edge_flange_f2 = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(e5, e6, e7, e8).Wire())  # ?
        flange2 = BRepPrimAPI_MakePrism(edge_flange_f2.Face(), gp_Vec(0., 0., self.bend1_height))  # 

        inter_radius = self.bend2_radius - self.flange_thickness
        p9 = gp_Pnt(self.flange_length + self.bend1_radius + inter_radius, 0.,
                    self.bend1_radius + self.bend1_height + self.bend2_radius)
        p10 = gp_Pnt(self.flange_length + self.bend1_radius + inter_radius, 0.,
                     self.bend1_radius + self.bend1_height + inter_radius)
        p11 = gp_Pnt(self.flange_length + self.bend1_radius + inter_radius, self.flange_width,
                     self.bend1_radius + self.bend1_height + self.bend2_radius)
        p12 = gp_Pnt(self.flange_length + self.bend1_radius + inter_radius, self.flange_width,
                     self.bend1_radius + self.bend1_height + inter_radius)
        e9 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p9, p10).Value()).Edge()
        e10 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p9, p11).Value()).Edge()
        e11 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p10, p12).Value()).Edge()
        e12 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p11, p12).Value()).Edge()
        edge_flange_f3 = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(e9, e10, e11, e12).Wire())  # ?
        flange3 = BRepPrimAPI_MakePrism(edge_flange_f3.Face(), gp_Vec(self.bend2_length, 0., 0.))  # 
        flange = BRepAlgoAPI_Fuse(BRepAlgoAPI_Fuse(flange1.Shape(), flange2.Shape()).Shape(), flange3.Shape())
        bend_flange = BRepAlgoAPI_Fuse(flange.Shape(), self.base_flange())

        return bend_flange.Shape()

    def cut_flange(self):
        p1 = gp_Pnt(self.flange_length/2 - self.bend4_width/2 - self.groove2_width, 0., 0.)
        p2 = gp_Pnt(self.flange_length/2 - self.bend4_width/2 - self.groove2_width, self.groove2_length, 0.)
        p3 = gp_Pnt(self.flange_length/2 - self.bend4_width/2, self.groove2_length, 0)
        p4 = gp_Pnt(self.flange_length/2 - self.bend4_width/2, self.bend4_radius, 0.)
        p5 = gp_Pnt(self.flange_length/2 + self.bend4_width/2, self.bend4_radius, 0.)
        p6 = gp_Pnt(self.flange_length/2 + self.bend4_width/2, self.groove2_length, 0.)
        p7 = gp_Pnt(self.flange_length/2 + self.bend4_width/2 + self.groove2_width, self.groove2_length, 0.)
        p8 = gp_Pnt(self.flange_length/2 + self.bend4_width/2 + self.groove2_width, 0., 0.)  # 
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value()).Edge()
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p2, p3).Value()).Edge()
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p4).Value()).Edge()
        e4 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p4, p5).Value()).Edge()
        e5 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p5, p6).Value()).Edge()
        e6 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p6, p7).Value()).Edge()
        e7 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p7, p8).Value()).Edge()
        e8 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p8, p1).Value()).Edge()  # ?
        w1 = BRepBuilderAPI_MakeWire(e1, e2, e3, e4)
        w1.Add(BRepBuilderAPI_MakeWire(e5, e6, e7, e8).Wire())
        f1 = BRepBuilderAPI_MakeFace(w1.Wire())  # 
        cut1 = BRepPrimAPI_MakePrism(f1.Face(), gp_Vec(0., 0., self.flange_thickness))  # 

        inter_radius = self.bend2_radius - self.flange_thickness
        x1 = self.flange_length + self.bend1_radius + inter_radius + self.bend2_length
        z1 = self.bend1_radius + self.bend1_height + inter_radius
        p9 = gp_Pnt(x1, self.flange_width/2 - self.bend3_width/2 - self.groove1_width, z1)
        p10 = gp_Pnt(x1 - self.groove1_length, self.flange_width/2 - self.bend3_width/2 - self.groove1_width, z1)
        p11 = gp_Pnt(x1 - self.groove1_length, self.flange_width/2 - self.bend3_width/2, z1)
        p12 = gp_Pnt(x1 - self.bend3_radius, self.flange_width/2 - self.bend3_width/2, z1)
        p13 = gp_Pnt(x1 - self.bend3_radius, self.flange_width/2 + self.bend3_width/2, z1)
        p14 = gp_Pnt(x1 - self.groove1_length, self.flange_width/2 + self.bend3_width/2, z1)
        p15 = gp_Pnt(x1 - self.groove1_length, self.flange_width/2 + self.bend3_width/2 + self.groove1_width, z1)
        p16 = gp_Pnt(x1, self.flange_width/2 + self.bend3_width/2 + self.groove1_width, z1)  # 
        e9 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p9, p10).Value()).Edge()
        e10 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p10, p11).Value()).Edge()
        e11 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p11, p12).Value()).Edge()
        e12 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p12, p13).Value()).Edge()
        e13 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p13, p14).Value()).Edge()
        e14 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p14, p15).Value()).Edge()
        e15 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p15, p16).Value()).Edge()
        e16 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p16, p9).Value()).Edge()  # ?
        w2 = BRepBuilderAPI_MakeWire(e9, e10, e11, e12)
        w2.Add(BRepBuilderAPI_MakeWire(e13, e14, e15, e16).Wire())
        f2 = BRepBuilderAPI_MakeFace(w2.Wire())  # 
        cut2 = BRepPrimAPI_MakePrism(f2.Face(), gp_Vec(0., 0., self.flange_thickness))  # 

        y2 = self.flange_width / 2
        z2 = self.bend_radius + self.bend_height
        p17 = gp_Pnt(-self.bend_radius, y2 - self.bend5_width / 2 - self.groove3_width, z2)
        p18 = gp_Pnt(-self.bend_radius, y2 - self.bend5_width / 2 - self.groove3_width, z2 - self.groove3_length)
        p19 = gp_Pnt(-self.bend_radius, y2 - self.bend5_width / 2, z2 - self.groove3_length)
        p20 = gp_Pnt(-self.bend_radius, y2 - self.bend5_width / 2, z2 - self.bend5_radius)
        p21 = gp_Pnt(-self.bend_radius, y2 + self.bend5_width / 2, z2 - self.bend5_radius)
        p22 = gp_Pnt(-self.bend_radius, y2 + self.bend5_width / 2, z2 - self.groove3_length)
        p23 = gp_Pnt(-self.bend_radius, y2 + self.bend5_width / 2 + self.groove3_width, z2 - self.groove3_length)
        p24 = gp_Pnt(-self.bend_radius, y2 + self.bend5_width / 2 + self.groove3_width, z2)  # 
        e17 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p17, p18).Value()).Edge()
        e18 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p18, p19).Value()).Edge()
        e19 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p19, p20).Value()).Edge()
        e20 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p20, p21).Value()).Edge()
        e21 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p21, p22).Value()).Edge()
        e22 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p22, p23).Value()).Edge()
        e23 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p23, p24).Value()).Edge()
        e24 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p24, p17).Value()).Edge()  # ?
        w3 = BRepBuilderAPI_MakeWire(e17, e18, e19, e20)
        w3.Add(BRepBuilderAPI_MakeWire(e21, e22, e23, e24).Wire())
        f3 = BRepBuilderAPI_MakeFace(w3.Wire())  # 
        cut3 = BRepPrimAPI_MakePrism(f3.Face(), gp_Vec(self.flange_thickness, 0., 0.))  # 
        cut_flange = BRepAlgoAPI_Fuse(BRepAlgoAPI_Fuse(cut1.Shape(), cut2.Shape()).Shape(), cut3.Shape())

        return cut_flange.Shape()

    def bend_part(self):
        x1 = self.flange_length + self.bend1_radius + self.bend2_radius - self.flange_thickness + self.bend2_length
        y1 = self.flange_width / 2 - self.bend3_width / 2
        z1 = self.bend1_radius + self.bend1_height + self.bend2_radius - self.flange_thickness
        c1 = gp_Pnt(x1 - self.bend3_radius, y1, z1 + self.bend3_radius)  # 
        circle1 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 1., 0.)), self.bend3_radius)  # 
        circle2 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 1., 0.)), self.bend3_radius - self.flange_thickness)  # 
        circle_arc1 = GC_MakeArcOfCircle(circle1, radians(90), radians(180), True)  # ?
        circle_arc2 = GC_MakeArcOfCircle(circle2, radians(90), radians(180), True)  # ?
        circle_arc_e1 = BRepBuilderAPI_MakeEdge(circle_arc1.Value())  # 
        circle_arc_e2 = BRepBuilderAPI_MakeEdge(circle_arc2.Value())  # 
        p1 = gp_Pnt(x1, y1, z1 + self.bend3_radius)
        p2 = gp_Pnt(x1 - self.flange_thickness, y1, z1 + self.bend3_radius)
        p3 = gp_Pnt(x1 - self.bend3_radius, y1, z1)
        p4 = gp_Pnt(x1 - self.bend3_radius, y1, z1 + self.flange_thickness)
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value())
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p4).Value())  # 
        circle_arc_w1 = BRepBuilderAPI_MakeWire(circle_arc_e1.Edge(), e1.Edge(), circle_arc_e2.Edge(), e2.Edge())
        circle_arc_f1 = BRepBuilderAPI_MakeFace(circle_arc_w1.Wire())  # 
        arc1 = BRepPrimAPI_MakePrism(circle_arc_f1.Face(), gp_Vec(0., self.bend3_width, 0.))  # ?

        x2 = self.flange_length / 2 - self.bend4_width / 2
        c2 = gp_Pnt(x2, self.bend4_radius, self.flange_thickness - self.bend4_radius)  # 
        circle3 = gp_Circ(gp_Ax2(c2, gp_Dir(1., 0., 0.)), self.bend4_radius)  # 
        circle4 = gp_Circ(gp_Ax2(c2, gp_Dir(1., 0., 0.)), self.bend4_radius - self.flange_thickness)  # 
        circle_arc3 = GC_MakeArcOfCircle(circle3, radians(0), radians(90), True)  # ?
        circle_arc4 = GC_MakeArcOfCircle(circle4, radians(0), radians(90), True)  # ?
        circle_arc_e3 = BRepBuilderAPI_MakeEdge(circle_arc3.Value())  # 
        circle_arc_e4 = BRepBuilderAPI_MakeEdge(circle_arc4.Value())  # 
        p5 = gp_Pnt(x2, 0., self.flange_thickness - self.bend4_radius)
        p6 = gp_Pnt(x2, self.flange_thickness, self.flange_thickness - self.bend4_radius)
        p7 = gp_Pnt(x2, self.bend4_radius, self.flange_thickness)
        p8 = gp_Pnt(x2, self.bend4_radius, 0.)
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p5, p6).Value())
        e4 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p7, p8).Value())  # 
        circle_arc_w2 = BRepBuilderAPI_MakeWire(circle_arc_e3.Edge(), e3.Edge(), circle_arc_e4.Edge(), e4.Edge())
        circle_arc_f2 = BRepBuilderAPI_MakeFace(circle_arc_w2.Wire())  # 
        arc2 = BRepPrimAPI_MakePrism(circle_arc_f2.Face(), gp_Vec(self.bend4_width, 0., 0.))  # ?

        inter_radius = self.bend5_radius - self.flange_thickness
        y2 = self.flange_width / 2 - self.bend5_width / 2
        z2 = self.bend_radius + self.bend_height - self.bend5_radius
        c3 = gp_Pnt(self.bend5_radius - self.bend_radius, y2, z2)  # 
        circle5 = gp_Circ(gp_Ax2(c3, gp_Dir(0., 1., 0.)), self.bend5_radius)  # 
        circle6 = gp_Circ(gp_Ax2(c3, gp_Dir(0., 1., 0.)), inter_radius)  # 
        circle_arc5 = GC_MakeArcOfCircle(circle5, radians(270), radians(270) + self.bend5_angle, True)
        circle_arc6 = GC_MakeArcOfCircle(circle6, radians(270), radians(270) + self.bend5_angle, True)
        circle_arc_e5 = BRepBuilderAPI_MakeEdge(circle_arc5.Value())  # 
        circle_arc_e6 = BRepBuilderAPI_MakeEdge(circle_arc6.Value())  # 
        dx1 = self.bend5_radius - self.bend5_radius * cos(self.bend5_angle)
        dx2 = self.bend5_radius - inter_radius * cos(self.bend5_angle)  # y
        dz1 = self.bend5_radius * sin(self.bend5_angle)
        dz2 = inter_radius * sin(self.bend5_angle)  # z?
        p9 = gp_Pnt(dx1 - self.bend_radius, y2, z2 + dz1)
        p10 = gp_Pnt(dx2 - self.bend_radius, y2, z2 + dz2)
        p11 = gp_Pnt(-self.bend_radius, y2, z2)
        p12 = gp_Pnt(self.flange_thickness - self.bend_radius, y2, z2)
        e5 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p9, p10).Value())
        e6 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p11, p12).Value())  # 
        circle_arc_w3 = BRepBuilderAPI_MakeWire(circle_arc_e5.Edge(), e5.Edge(), circle_arc_e6.Edge(), e6.Edge())
        circle_arc_f3 = BRepBuilderAPI_MakeFace(circle_arc_w3.Wire())  # 
        arc3 = BRepPrimAPI_MakePrism(circle_arc_f3.Face(), gp_Vec(0., self.bend5_width, 0.))  # ?
        arc = BRepAlgoAPI_Fuse(BRepAlgoAPI_Fuse(arc1.Shape(), arc2.Shape()).Shape(), arc3.Shape())
        bend_arc = BRepAlgoAPI_Fuse(arc.Shape(), self.bend_part1())

        return bend_arc.Shape()

    def flange_part(self):
        x1 = self.flange_length + self.bend1_radius + self.bend2_radius - self.flange_thickness + self.bend2_length
        y1 = self.flange_width / 2 - self.bend3_width / 2
        z1 = self.bend1_radius + self.bend1_height + self.bend2_radius - self.flange_thickness
        p1 = gp_Pnt(x1, y1, z1 + self.bend3_radius)
        p2 = gp_Pnt(x1 - self.flange_thickness, y1, z1 + self.bend3_radius)
        p3 = gp_Pnt(x1, y1 + self.bend3_width, z1 + self.bend3_radius)
        p4 = gp_Pnt(x1 - self.flange_thickness, y1 + self.bend3_width, z1 + self.bend3_radius)
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value()).Edge()
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p3).Value()).Edge()
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p2, p4).Value()).Edge()
        e4 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p4).Value()).Edge()
        edge_flange_f1 = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(e1, e2, e3, e4).Wire())  # ?
        flange1 = BRepPrimAPI_MakePrism(edge_flange_f1.Face(), gp_Vec(0., 0., self.bend3_height))  # 

        x2 = self.flange_length / 2 - self.bend4_width / 2
        p5 = gp_Pnt(x2, 0., self.flange_thickness - self.bend4_radius)
        p6 = gp_Pnt(x2, self.flange_thickness, self.flange_thickness - self.bend4_radius)
        p7 = gp_Pnt(x2 + self.bend4_width, 0., self.flange_thickness - self.bend4_radius)
        p8 = gp_Pnt(x2 + self.bend4_width, self.flange_thickness, self.flange_thickness - self.bend4_radius)
        e5 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p5, p6).Value()).Edge()
        e6 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p5, p7).Value()).Edge()
        e7 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p6, p8).Value()).Edge()
        e8 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p7, p8).Value()).Edge()
        edge_flange_f2 = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(e5, e6, e7, e8).Wire())  # ?
        flange2 = BRepPrimAPI_MakePrism(edge_flange_f2.Face(), gp_Vec(0., 0., -self.bend4_height))  # 

        inter_radius = self.bend5_radius - self.flange_thickness
        y2 = self.flange_width / 2 - self.bend5_width / 2
        z2 = self.bend_radius + self.bend_height - self.bend5_radius
        dx1 = self.bend5_radius - self.bend5_radius * cos(self.bend5_angle)
        dx2 = self.bend5_radius - inter_radius * cos(self.bend5_angle)  # y
        dz1 = self.bend5_radius * sin(self.bend5_angle)
        dz2 = inter_radius * sin(self.bend5_angle)  # z?
        p9 = gp_Pnt(dx1 - self.bend_radius, y2, z2 + dz1)
        p10 = gp_Pnt(dx2 - self.bend_radius, y2, z2 + dz2)
        p11 = gp_Pnt(dx1 - self.bend_radius, y2 + self.bend5_width, z2 + dz1)
        p12 = gp_Pnt(dx2 - self.bend_radius, y2 + self.bend5_width, z2 + dz2)
        e9 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p9, p10).Value()).Edge()
        e10 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p9, p11).Value()).Edge()
        e11 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p10, p12).Value()).Edge()
        e12 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p11, p12).Value()).Edge()
        edge_flange_f3 = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(e9, e10, e11, e12).Wire())  # ?
        n1 = gp_Vec(self.bend5_length * sin(self.bend5_angle), 0., self.bend5_length * cos(self.bend5_angle))
        flange3 = BRepPrimAPI_MakePrism(edge_flange_f3.Face(), n1)  # 
        flange = BRepAlgoAPI_Fuse(BRepAlgoAPI_Fuse(flange1.Shape(), flange2.Shape()).Shape(), flange3.Shape())
        bend_flange = BRepAlgoAPI_Fuse(flange.Shape(), self.flange_part1())

        return bend_flange.Shape()

    def feature_local(self):
        bend1 = BRepAlgoAPI_Cut(self.flange_part(), self.cut_flange())
        bend = BRepAlgoAPI_Fuse(bend1.Shape(), self.bend_part())

        return bend.Shape()


class FlangHole(object):  # ?
    def __init__(self, flange_length, flange_width, flange_thickness, bend4_radius,
                 bend4_height, hole_radius,hole_depth, round_radius, hole_x_offset=0.0, hole_z_offset=0.0):

        self.flange_length = float(flange_length)  # 
        self.flange_width = float(flange_width)  # 
        self.flange_thickness = float(flange_thickness)  # ?
        self.bend4_radius = float(bend4_radius)  # ?
        self.bend4_height = float(bend4_height)  # ?
        self.hole_x_position = self.flange_length/2  # 
        self.hole_z_position = self.flange_thickness - self.bend4_radius - self.bend4_height/2  # 
        self.hole_radius = float(hole_radius)  # ?
        self.hole_depth = float(hole_depth)  # 
        self.round_radius = float(round_radius)  # 

    def cut_flange(self):
        origin = gp_Pnt(self.hole_x_position, 0., self.hole_z_position)  # 
        circle = gp_Circ(gp_Ax2(origin, gp_Dir(0., 1., 0.)), self.hole_radius + self.round_radius)  # 
        circle_circ = GC_MakeCircle(circle)
        circle_e = BRepBuilderAPI_MakeEdge(circle_circ.Value())
        circle_w = BRepBuilderAPI_MakeWire(circle_e.Edge())
        circle_f = BRepBuilderAPI_MakeFace(circle_w.Wire())
        flange = BRepPrimAPI_MakePrism(circle_f.Face(), gp_Vec(0., self.flange_thickness, 0.))  # 

        return flange.Shape()

    def feature_local(self):
        y = self.flange_thickness
        c1 = gp_Pnt(self.hole_x_position, y + self.round_radius,
                    self.hole_z_position + self.hole_radius + self.round_radius)
        circle1 = gp_Circ(gp_Ax2(c1, gp_Dir(1., 0., 0.)), self.round_radius)
        circle1_arc = GC_MakeArcOfCircle(circle1, radians(90), radians(180), True)  # ?
        circle1_e = BRepBuilderAPI_MakeEdge(circle1_arc.Value())
        p1 = gp_Pnt(self.hole_x_position, y + self.round_radius, self.hole_z_position + self.hole_radius)
        p2 = gp_Pnt(self.hole_x_position, y + self.hole_depth, self.hole_z_position + self.hole_radius)
        p3 = gp_Pnt(self.hole_x_position, y + self.hole_depth, self.hole_z_position)
        p4 = gp_Pnt(self.hole_x_position, y, self.hole_z_position)
        p5 = gp_Pnt(self.hole_x_position, y, self.hole_z_position + self.hole_radius + self.round_radius)
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value())
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p2, p3).Value())
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p4).Value())
        e4 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p4, p5).Value())
        w1 = BRepBuilderAPI_MakeWire(e1.Edge(), e2.Edge(), e3.Edge(), e4.Edge())
        w1.Add(circle1_e.Edge())
        f1 = BRepBuilderAPI_MakeFace(w1.Wire())  # 
        flang_hole = BRepPrimAPI_MakeRevol(f1.Face(), gp_Ax1(p3, gp_Dir(0., 1., 0.)))  # ?

        circle2 = gp_Circ(gp_Ax2(c1, gp_Dir(1., 0., 0.)), self.round_radius + self.flange_thickness)
        circle2_arc = GC_MakeArcOfCircle(circle2, radians(90), radians(180), True)  # ?
        circle2_e = BRepBuilderAPI_MakeEdge(circle2_arc.Value())
        p6 = gp_Pnt(self.hole_x_position, y + self.round_radius,
                    self.hole_z_position + self.hole_radius - self.flange_thickness)
        p7 = gp_Pnt(self.hole_x_position, y + self.hole_depth,
                    self.hole_z_position + self.hole_radius - self.flange_thickness)
        p8 = gp_Pnt(self.hole_x_position, y + self.hole_depth, self.hole_z_position)
        p9 = gp_Pnt(self.hole_x_position, 0., self.hole_z_position)
        p10 = gp_Pnt(self.hole_x_position, 0., self.hole_z_position + self.hole_radius + self.round_radius)
        e5 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p6, p7).Value())
        e6 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p7, p8).Value())
        e7 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p8, p9).Value())
        e8 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p9, p10).Value())
        w2 = BRepBuilderAPI_MakeWire(e5.Edge(), e6.Edge(), e7.Edge(), e8.Edge())
        w2.Add(circle2_e.Edge())
        f2 = BRepBuilderAPI_MakeFace(w2.Wire())  # 
        inter_hole = BRepPrimAPI_MakeRevol(f2.Face(), gp_Ax1(p3, gp_Dir(0., 1., 0.)))  # 
        compound_fuse = BRepAlgoAPI_Fuse(self.cut_flange(), flang_hole.Shape())
        compound = BRepAlgoAPI_Cut(compound_fuse.Shape(), inter_hole.Shape())

        return compound.Shape()


class OffsetFlangHole(FlangHole):
    def __init__(self, flange_length, flange_width, flange_thickness, bend4_radius,
                 bend4_height, hole_radius, hole_depth, round_radius, hole_x_offset=0.0, hole_z_offset=0.0):
        super().__init__(
            flange_length,
            flange_width,
            flange_thickness,
            bend4_radius,
            bend4_height,
            hole_radius,
            hole_depth,
            round_radius,
        )
        self.hole_x_offset = float(hole_x_offset)
        self.hole_z_offset = float(hole_z_offset)
        jitter = random.uniform(0.88, 1.16)
        self.hole_radius *= jitter
        self.hole_depth *= random.uniform(0.9, 1.14)
        self.round_radius *= random.uniform(0.85, 1.18)
        self.hole_x_position += self.hole_x_offset
        self.hole_z_position += self.hole_z_offset
        self.variant_id = f"flang_hole_offset_{self.hole_x_offset:.2f}_{self.hole_z_offset:.2f}"
class Swelling(object):  # 
    def __init__(self, flange_length, flange_width, flange_thickness, bend1_radius,
                 bend1_height, bend2_radius,bend2_length, bend3_radius,
                 bend3_height, bend3_width, swelling_radius, swelling_height, round_radius):

        self.flange_length = float(flange_length)  # 
        self.flange_width = float(flange_width)  # 
        self.flange_thickness = float(flange_thickness)  # ?
        self.bend1_radius = float(bend1_radius)  # 
        self.bend1_height = float(bend1_height)  # 
        self.bend2_radius = float(bend2_radius)  # ?
        self.bend2_length = float(bend2_length)  # ?
        self.bend3_radius = float(bend3_radius)  # ?
        self.bend3_height = float(bend3_height)  # ?
        self.bend3_width = float(bend3_width)  # ?
        self.swelling_y_position = self.flange_width/2  # y
        z = self.bend1_radius + self.bend1_height + self.bend2_radius - self.flange_thickness + self.bend3_radius
        self.swelling_z_position = z + self.bend3_height/2 + 1.0  # z
        self.swelling_radius = float(swelling_radius) * random.uniform(0.88, 1.18)  # 
        self.swelling_height = float(swelling_height) * random.uniform(0.9, 1.14)  # 
        self.round_radius = float(round_radius) * random.uniform(0.82, 1.16)  # 

    def cut_flange(self):  # 
        x = self.flange_length + self.bend1_radius + self.bend2_radius - self.flange_thickness + self.bend2_length
        origin = gp_Pnt(x, self.swelling_y_position, self.swelling_z_position)
        circle = gp_Circ(gp_Ax2(origin, gp_Dir(1., 0., 0.)), self.swelling_radius + self.round_radius)  # 
        circle_circ = GC_MakeCircle(circle)
        circle_e = BRepBuilderAPI_MakeEdge(circle_circ.Value())
        circle_w = BRepBuilderAPI_MakeWire(circle_e.Edge())
        circle_f = BRepBuilderAPI_MakeFace(circle_w.Wire())
        flange = BRepPrimAPI_MakePrism(circle_f.Face(), gp_Vec(-self.flange_thickness, 0., 0.))  # 

        return flange.Shape()

    def feature_local(self):
        x = self.flange_length + self.bend1_radius + self.bend2_radius - self.flange_thickness + self.bend2_length
        c1 = gp_Pnt(x + self.round_radius, self.swelling_y_position,
                    self.swelling_z_position + self.swelling_radius + self.round_radius)
        circle1 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 1., 0.)), self.round_radius)
        circle1_arc = GC_MakeArcOfCircle(circle1, radians(180), radians(270), True)  # ?
        circle1_e = BRepBuilderAPI_MakeEdge(circle1_arc.Value())
        decrement = self.round_radius + self.flange_thickness
        p1 = gp_Pnt(x + self.round_radius, self.swelling_y_position, self.swelling_z_position + self.swelling_radius)
        p2 = gp_Pnt(x + self.swelling_height - decrement, self.swelling_y_position,
                    self.swelling_z_position + self.swelling_radius)
        p3 = gp_Pnt(x + self.swelling_height - decrement, self.swelling_y_position, self.swelling_z_position)
        p4 = gp_Pnt(x, self.swelling_y_position, self.swelling_z_position)
        p5 = gp_Pnt(x, self.swelling_y_position, self.swelling_z_position + self.swelling_radius + self.round_radius)
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value())
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p2, p3).Value())
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p4).Value())
        e4 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p4, p5).Value())
        w1 = BRepBuilderAPI_MakeWire(e1.Edge(), e2.Edge(), e3.Edge(), e4.Edge())
        w1.Add(circle1_e.Edge())
        f1 = BRepBuilderAPI_MakeFace(w1.Wire())  # 
        bump_1 = BRepPrimAPI_MakeRevol(f1.Face(), gp_Ax1(p3, gp_Dir(-1., 0., 0.)))  # ?

        p6 = gp_Pnt(x + self.swelling_height - decrement, self.swelling_y_position, self.swelling_z_position)
        p7 = gp_Pnt(x + self.swelling_height, self.swelling_y_position, self.swelling_z_position)
        p8 = gp_Pnt(x + self.swelling_height, self.swelling_y_position,
                    self.swelling_z_position + self.swelling_radius - decrement)
        p9 = gp_Pnt(x + self.swelling_height - decrement, self.swelling_y_position,
                    self.swelling_z_position + self.swelling_radius)
        e5 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p6, p7).Value())
        e6 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p6, p9).Value())
        e7 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p7, p8).Value())
        c2 = gp_Pnt(x + self.swelling_height - decrement, self.swelling_y_position,
                    self.swelling_z_position + self.swelling_radius - decrement)
        circle2 = gp_Circ(gp_Ax2(c2, gp_Dir(0., 1., 0.)), decrement)
        circle_arc2 = GC_MakeArcOfCircle(circle2, radians(0), radians(90), True)
        circle2_e = BRepBuilderAPI_MakeEdge(circle_arc2.Value())
        r_outline1_w = BRepBuilderAPI_MakeWire(e5.Edge(), e6.Edge(), e7.Edge(), circle2_e.Edge())  # ?
        r_outline1_f = BRepBuilderAPI_MakeFace(r_outline1_w.Wire())  # ?
        round_1 = BRepPrimAPI_MakeRevol(r_outline1_f.Face(), gp_Ax1(p3, gp_Dir(-1., 0., 0.)))  # 
        bump = BRepAlgoAPI_Fuse(bump_1.Shape(), round_1.Shape())  # ?

        circle3 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 1., 0.)), decrement)
        circle3_arc = GC_MakeArcOfCircle(circle3, radians(180), radians(270), True)  # ?
        circle3_e = BRepBuilderAPI_MakeEdge(circle3_arc.Value())
        p10 = gp_Pnt(x + self.round_radius, self.swelling_y_position,
                     self.swelling_z_position + self.swelling_radius - self.flange_thickness)
        p11 = gp_Pnt(x + self.swelling_height - decrement, self.swelling_y_position,
                     self.swelling_z_position + self.swelling_radius - self.flange_thickness)
        p12 = gp_Pnt(x + self.swelling_height - decrement, self.swelling_y_position, self.swelling_z_position)
        p13 = gp_Pnt(x - self.flange_thickness, self.swelling_y_position, self.swelling_z_position)
        p14 = gp_Pnt(x - self.flange_thickness, self.swelling_y_position,
                     self.swelling_z_position + self.swelling_radius + self.round_radius)
        e8 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p10, p11).Value())
        e9 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p11, p12).Value())
        e10 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p12, p13).Value())
        e11 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p13, p14).Value())
        w2 = BRepBuilderAPI_MakeWire(e8.Edge(), e9.Edge(), e10.Edge(), e11.Edge())
        w2.Add(circle3_e.Edge())
        f2 = BRepBuilderAPI_MakeFace(w2.Wire())  # 
        inter_hole_1 = BRepPrimAPI_MakeRevol(f2.Face(), gp_Ax1(p3, gp_Dir(-1., 0., 0.)))  # ?

        p15 = gp_Pnt(x + self.swelling_height - decrement, self.swelling_y_position, self.swelling_z_position)
        p16 = gp_Pnt(x + self.swelling_height - self.flange_thickness, self.swelling_y_position,
                     self.swelling_z_position)
        p17 = gp_Pnt(x + self.swelling_height - self.flange_thickness, self.swelling_y_position,
                     self.swelling_z_position + self.swelling_radius - decrement)
        p18 = gp_Pnt(x + self.swelling_height - decrement, self.swelling_y_position,
                     self.swelling_z_position + self.swelling_radius - self.flange_thickness)
        e12 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p15, p16).Value())
        e13 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p15, p18).Value())
        e14 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p16, p17).Value())
        circle4 = gp_Circ(gp_Ax2(c2, gp_Dir(0., 1., 0.)), self.round_radius)
        circle_arc4 = GC_MakeArcOfCircle(circle4, radians(0), radians(90), True)
        circle4_e = BRepBuilderAPI_MakeEdge(circle_arc4.Value())
        r_outline2_w = BRepBuilderAPI_MakeWire(e12.Edge(), e13.Edge(), e14.Edge(), circle4_e.Edge())  # ?
        r_outline2_f = BRepBuilderAPI_MakeFace(r_outline2_w.Wire())  # ?
        round_2 = BRepPrimAPI_MakeRevol(r_outline2_f.Face(), gp_Ax1(p3, gp_Dir(-1., 0., 0.)))  # 
        inter_hole = BRepAlgoAPI_Fuse(inter_hole_1.Shape(), round_2.Shape())  # ?
        compound_fuse = BRepAlgoAPI_Fuse(self.cut_flange(), bump.Shape())
        compound = BRepAlgoAPI_Cut(compound_fuse.Shape(), inter_hole.Shape())

        return compound.Shape()


class BendGroove(object):  # ?
    def __init__(self, flange_length, flange_width, flange_thickness, bend_radius,
                 bend_height, bend1_angle,bend1_radius,bend1_height, bend1_width, groove_length, groove_width):

        self.flange_length = float(flange_length)  # 
        self.flange_width = float(flange_width)  # 
        self.flange_thickness = float(flange_thickness)  # ?
        self.bend_radius = float(bend_radius)  # ?
        self.bend_height = float(bend_height)  # ?
        self.bend1_angle = float(radians(bend1_angle))  # 
        self.bend1_radius = float(bend1_radius)  # ?
        self.bend1_height = float(bend1_height)  # ?
        self.bend1_width = float(bend1_width)  # 
        self.groove_length = float(groove_length)  # 
        self.groove_width = float(groove_width)  # 

    def cut_flange(self):
        f_p1 = self.bend_radius + self.bend_height/2 - self.bend1_width/2 - 1.0
        f_p2 = self.bend_radius + self.bend_height/2 + self.bend1_width/2 - 1.0
        p1 = gp_Pnt(-self.bend_radius, self.flange_width, f_p1 - self.groove_width)
        p2 = gp_Pnt(-self.bend_radius, self.flange_width - self.groove_length, f_p1 - self.groove_width)
        p3 = gp_Pnt(-self.bend_radius, self.flange_width - self.groove_length, f_p1)
        p4 = gp_Pnt(-self.bend_radius, self.flange_width - self.bend1_radius, f_p1)
        p5 = gp_Pnt(-self.bend_radius, self.flange_width - self.bend1_radius, f_p2)
        p6 = gp_Pnt(-self.bend_radius, self.flange_width - self.groove_length, f_p2)
        p7 = gp_Pnt(-self.bend_radius, self.flange_width - self.groove_length, f_p2 + self.groove_width)
        p8 = gp_Pnt(-self.bend_radius, self.flange_width, f_p2 + self.groove_width)  # 
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value()).Edge()
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p2, p3).Value()).Edge()
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p4).Value()).Edge()
        e4 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p4, p5).Value()).Edge()
        e5 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p5, p6).Value()).Edge()
        e6 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p6, p7).Value()).Edge()
        e7 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p7, p8).Value()).Edge()
        e8 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p8, p1).Value()).Edge()  # ?
        w1 = BRepBuilderAPI_MakeWire(e1, e2, e3, e4)
        w2 = BRepBuilderAPI_MakeWire(e5, e6, e7, e8)
        w1.Add(w2.Wire())
        f1 = BRepBuilderAPI_MakeFace(w1.Wire())  # 
        cut_flange = BRepPrimAPI_MakePrism(f1.Face(), gp_Vec(self.flange_thickness, 0., 0.))  # 

        return cut_flange.Shape()

    def bend_part(self):
        f_p = self.bend_radius + self.bend_height / 2 - self.bend1_width / 2 - 1.0
        inter_radius = self.bend1_radius - self.flange_thickness
        c1 = gp_Pnt(self.bend1_radius - self.bend_radius, self.flange_width - self.bend1_radius, f_p)  # 
        circle1 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 0., 1.)), self.bend1_radius)  # 
        circle2 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 0., 1.)), inter_radius)  # 
        circle_arc1 = GC_MakeArcOfCircle(circle1, radians(180) - self.bend1_angle, radians(180), True)
        circle_arc2 = GC_MakeArcOfCircle(circle2, radians(180) - self.bend1_angle, radians(180), True)
        circle_arc_e1 = BRepBuilderAPI_MakeEdge(circle_arc1.Value())  # 
        circle_arc_e2 = BRepBuilderAPI_MakeEdge(circle_arc2.Value())  # 
        x1 = self.bend1_radius - self.bend1_radius * cos(self.bend1_angle)
        x2 = self.bend1_radius - inter_radius * cos(self.bend1_angle)  # x
        y1 = self.bend1_radius * sin(self.bend1_angle)
        y2 = inter_radius * sin(self.bend1_angle)  # y?
        p1 = gp_Pnt(x1 - self.bend_radius, self.flange_width - self.bend1_radius + y1, f_p)
        p2 = gp_Pnt(x2 - self.bend_radius, self.flange_width - self.bend1_radius + y2, f_p)
        p3 = gp_Pnt(-self.bend_radius, self.flange_width - self.bend1_radius, f_p)
        p4 = gp_Pnt(self.flange_thickness - self.bend_radius, self.flange_width - self.bend1_radius, f_p)
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value())
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p4).Value())  # 
        circle_arc_w1 = BRepBuilderAPI_MakeWire(circle_arc_e1.Edge(), e1.Edge(), circle_arc_e2.Edge(), e2.Edge())
        circle_arc_f1 = BRepBuilderAPI_MakeFace(circle_arc_w1.Wire())  # 
        bend_arc = BRepPrimAPI_MakePrism(circle_arc_f1.Face(), gp_Vec(0., 0., self.bend1_width))  # ?

        return bend_arc.Shape()

    def flange_part(self):
        inter_radius = self.bend1_radius - self.flange_thickness
        f_p = self.bend_radius + self.bend_height / 2 - self.bend1_width / 2 - 1.0
        x1 = self.bend1_radius - self.bend1_radius * cos(self.bend1_angle)
        x2 = self.bend1_radius - inter_radius * cos(self.bend1_angle)  # x
        y1 = self.bend1_radius * sin(self.bend1_angle)
        y2 = inter_radius * sin(self.bend1_angle)  # y?
        p1 = gp_Pnt(x1 - self.bend_radius, self.flange_width - self.bend1_radius + y1, f_p)
        p2 = gp_Pnt(x2 - self.bend_radius, self.flange_width - self.bend1_radius + y2, f_p)
        p3 = gp_Pnt(x1 - self.bend_radius, self.flange_width - self.bend1_radius + y1, f_p + self.bend1_width)
        p4 = gp_Pnt(x2 - self.bend_radius, self.flange_width - self.bend1_radius + y2, f_p + self.bend1_width)
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value())
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p3).Value())
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p2, p4).Value())
        e4 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p4).Value())
        edge_flange_w = BRepBuilderAPI_MakeWire(e1.Edge(), e2.Edge(), e3.Edge(), e4.Edge())
        edge_flange_f = BRepBuilderAPI_MakeFace(edge_flange_w.Wire())  # ?
        n1 = gp_Vec(self.bend1_height * sin(self.bend1_angle), self.bend1_height * cos(self.bend1_angle), 0.)
        bend_flange = BRepPrimAPI_MakePrism(edge_flange_f.Face(), n1)  # 

        return bend_flange.Shape()

    def feature_local(self):
        narrow_bend = BRepAlgoAPI_Fuse(self.bend_part(), self.flange_part())  # ?

        return narrow_bend.Shape()


class Rib(object):  # 
    def __init__(self, flange_length, flange_width, flange_thickness, bend1_radius, bend1_height,
                 bend2_radius,bend2_length, bend3_radius, bend3_height, bend3_width,
                 rib_length, rib_width):

        self.flange_length = float(flange_length)  # 
        self.flange_width = float(flange_width)  # 
        self.flange_thickness = float(flange_thickness)  # ?
        self.bend1_radius = float(bend1_radius)  # 
        self.bend1_height = float(bend1_height)  # 
        self.bend2_radius = float(bend2_radius)  # ?
        self.bend2_length = float(bend2_length)  # ?
        self.bend3_radius = float(bend3_radius)  # ?
        self.bend3_height = float(bend3_height)  # ?
        self.bend3_width = float(bend3_width)  # ?
        self.rib_length = float(rib_length)  # ?
        self.rib_width = float(rib_width)  # 
        self.rib_position = self.flange_width/2 - self.rib_width/2  # y

    def fuse_feature(self):
        x = self.flange_length + self.bend1_radius + self.bend2_radius - self.flange_thickness + self.bend2_length
        z = self.bend1_radius + self.bend1_height + self.bend2_radius - self.flange_thickness
        c1 = gp_Pnt(x - self.bend3_radius, self.rib_position + self.flange_thickness, z + self.bend3_radius)  # 
        circle1 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 1., 0.)), self.bend3_radius)  # 
        circle2 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 1., 0.)), self.bend3_radius - self.flange_thickness)  # 
        circle_arc1 = GC_MakeArcOfCircle(circle1, radians(90), radians(180), True)  # ?
        circle_arc2 = GC_MakeArcOfCircle(circle2, radians(90), radians(180), True)
        p1 = gp_Pnt(x - self.flange_thickness, self.rib_position + self.flange_thickness, z + self.bend3_radius)
        p2 = gp_Pnt(x, self.rib_position + self.flange_thickness, z + self.bend3_radius)
        p3 = gp_Pnt(x - self.bend3_radius, self.rib_position + self.flange_thickness, z + self.flange_thickness)
        p4 = gp_Pnt(x - self.bend3_radius, self.rib_position + self.flange_thickness, z)
        circle_arc_e1 = BRepBuilderAPI_MakeEdge(circle_arc1.Value())
        circle_arc_e2 = BRepBuilderAPI_MakeEdge(circle_arc2.Value())
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value())
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p4).Value())
        circle_arc_w1 = BRepBuilderAPI_MakeWire(circle_arc_e1.Edge(), e1.Edge(), circle_arc_e2.Edge(), e2.Edge())
        circle_arc_f1 = BRepBuilderAPI_MakeFace(circle_arc_w1.Wire())  # 
        n1 = gp_Vec(0., self.rib_width - 2 * self.flange_thickness, 0.)
        bend_arc = BRepPrimAPI_MakePrism(circle_arc_f1.Face(), n1)  # ?

        p5 = gp_Pnt(x - self.flange_thickness, self.rib_position + self.rib_width - self.flange_thickness,
                    z + self.bend3_radius)
        p6 = gp_Pnt(x, self.rib_position + self.rib_width - self.flange_thickness, z + self.bend3_radius)
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value())
        e4 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p5).Value())
        e5 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p2, p6).Value())
        e6 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p5, p6).Value())
        fuse1_w = BRepBuilderAPI_MakeWire(e3.Edge(), e4.Edge(), e5.Edge(), e6.Edge())
        fuse1_f = BRepBuilderAPI_MakeFace(fuse1_w.Wire())  # ?
        fuse1 = BRepPrimAPI_MakePrism(fuse1_f.Face(), gp_Vec(0., 0., self.rib_length))  # 

        p7 = gp_Pnt(x - self.bend3_radius, self.rib_position + self.rib_width - self.flange_thickness,
                    z + self.flange_thickness)
        p8 = gp_Pnt(x - self.bend3_radius, self.rib_position + self.rib_width - self.flange_thickness, z)
        e7 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p4).Value())
        e8 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p7).Value())
        e9 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p4, p8).Value())
        e10 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p7, p8).Value())
        fuse2_w = BRepBuilderAPI_MakeWire(e7.Edge(), e8.Edge(), e9.Edge(), e10.Edge())
        fuse2_f = BRepBuilderAPI_MakeFace(fuse2_w.Wire())
        fuse2 = BRepPrimAPI_MakePrism(fuse2_f.Face(), gp_Vec(-self.rib_length, 0., 0.))
        fuse = BRepAlgoAPI_Fuse(bend_arc.Shape(), fuse1.Shape())
        fuse_feature = BRepAlgoAPI_Fuse(fuse.Shape(), fuse2.Shape())

        return fuse_feature.Shape()

    def cut_flange(self):
        x = self.flange_length + self.bend1_radius + self.bend2_radius - self.flange_thickness + self.bend2_length
        z = self.bend1_radius + self.bend1_height + self.bend2_radius - self.flange_thickness
        c1 = gp_Pnt(x - self.bend3_radius, self.rib_position, z + self.bend3_radius)  # 
        circle1 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 1., 0.)), self.bend3_radius - self.flange_thickness)  # 
        circle_arc1 = GC_MakeArcOfCircle(circle1, radians(90), radians(180), True)  # ?
        p1 = gp_Pnt(x - self.flange_thickness, self.rib_position, z + self.bend3_radius)
        p2 = gp_Pnt(x - self.flange_thickness, self.rib_position, z + self.bend3_radius + self.rib_length)
        p3 = gp_Pnt(x - self.bend3_radius, self.rib_position, z + self.flange_thickness)
        p4 = gp_Pnt(x - self.bend3_radius - self.rib_length, self.rib_position, z + self.flange_thickness)
        circle_arc1_e = BRepBuilderAPI_MakeEdge(circle_arc1.Value())
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value())
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p4).Value())
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p2, p4).Value())
        w1 = BRepBuilderAPI_MakeWire(circle_arc1_e.Edge(), e1.Edge(), e2.Edge(), e3.Edge())
        f1 = BRepBuilderAPI_MakeFace(w1.Wire())
        rib_feature = BRepPrimAPI_MakePrism(f1.Face(), gp_Vec(0., self.rib_width, 0.))
        cut_flange = BRepAlgoAPI_Fuse(rib_feature.Shape(), self.fuse_feature())

        return cut_flange.Shape()

    def feature_local(self):
        x = self.flange_length + self.bend1_radius + self.bend2_radius - self.flange_thickness + self.bend2_length
        z = self.bend1_radius + self.bend1_height + self.bend2_radius - self.flange_thickness
        c1 = gp_Pnt(x - self.bend3_radius, self.rib_position + self.flange_thickness, z + self.bend3_radius)  # 
        circle1 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 1., 0.)), self.bend3_radius)  # 
        circle_arc1 = GC_MakeArcOfCircle(circle1, radians(90), radians(180), True)  # ?
        p1 = gp_Pnt(x, self.rib_position + self.flange_thickness, z + self.bend3_radius)
        p2 = gp_Pnt(x, self.rib_position + self.flange_thickness, z + self.bend3_radius + self.rib_length)
        p3 = gp_Pnt(x - self.bend3_radius, self.rib_position + self.flange_thickness, z)
        p4 = gp_Pnt(x - self.bend3_radius - self.rib_length, self.rib_position + self.flange_thickness, z)
        circle_arc1_e = BRepBuilderAPI_MakeEdge(circle_arc1.Value()).Edge()
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value()).Edge()
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p4).Value()).Edge()
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p2, p4).Value()).Edge()
        f1 = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(circle_arc1_e, e1, e2, e3).Wire())
        rib = BRepPrimAPI_MakePrism(f1.Face(), gp_Vec(0., self.rib_width - 2 * self.flange_thickness, 0.)).Shape()
        cut_feature = BRepAlgoAPI_Cut(self.cut_flange(), rib)

        return cut_feature.Shape()

    def bend_part(self):
        x = self.flange_length + self.bend1_radius + self.bend2_radius - self.flange_thickness + self.bend2_length
        y = self.flange_width / 2 - self.bend3_width / 2
        z = self.bend1_radius + self.bend1_height + self.bend2_radius - self.flange_thickness
        c1 = gp_Pnt(x - self.bend3_radius, y, z + self.bend3_radius)  # 
        circle1 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 1., 0.)), self.bend3_radius)  # 
        circle2 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 1., 0.)), self.bend3_radius - self.flange_thickness)  # 
        circle_arc1 = GC_MakeArcOfCircle(circle1, radians(90), radians(180), True)  # ?
        circle_arc2 = GC_MakeArcOfCircle(circle2, radians(90), radians(180), True)  # ?
        circle_arc_e1 = BRepBuilderAPI_MakeEdge(circle_arc1.Value())  # 
        circle_arc_e2 = BRepBuilderAPI_MakeEdge(circle_arc2.Value())  # 
        segment1 = GC_MakeSegment(gp_Pnt(x, y, z + self.bend3_radius),
                                  gp_Pnt(x - self.flange_thickness, y, z + self.bend3_radius))
        segment2 = GC_MakeSegment(gp_Pnt(x - self.bend3_radius, y, z),
                                  gp_Pnt(x - self.bend3_radius, y, z + self.flange_thickness))
        e1 = BRepBuilderAPI_MakeEdge(segment1.Value()).Edge()
        e2 = BRepBuilderAPI_MakeEdge(segment2.Value()).Edge()  # 
        circle_arc_w1 = BRepBuilderAPI_MakeWire(circle_arc_e1.Edge(), e1, circle_arc_e2.Edge(), e2)
        circle_arc_f1 = BRepBuilderAPI_MakeFace(circle_arc_w1.Wire())  # 
        arc = BRepPrimAPI_MakePrism(circle_arc_f1.Face(), gp_Vec(0., self.bend3_width, 0.))  # ?
        bend_arc = BRepAlgoAPI_Fuse(BRepAlgoAPI_Cut(arc.Shape(), self.fuse_feature()).Shape(), self.feature_local())

        return bend_arc.Shape()


class VariableRib(Rib):
    def __init__(self, flange_length, flange_width, flange_thickness, bend1_radius, bend1_height,
                 bend2_radius, bend2_length, bend3_radius, bend3_height, bend3_width,
                 rib_length, rib_width, rib_count=None):
        super().__init__(
            flange_length,
            flange_width,
            flange_thickness,
            bend1_radius,
            bend1_height,
            bend2_radius,
            bend2_length,
            bend3_radius,
            bend3_height,
            bend3_width,
            rib_length,
            rib_width,
        )
        max_count = max(1, int((self.bend3_width - self.flange_thickness * 2.0) // max(self.rib_width * 1.45, 1.0)))
        self.rib_count = int(rib_count if rib_count is not None else random.randint(1, max(1, min(5, max_count))))
        self.rib_positions = self._sample_rib_positions()
        self.variant_id = f"rib_multi_{len(self.rib_positions)}"

    def _sample_rib_positions(self):
        positions = []
        y_low = self.flange_width / 2.0 - self.bend3_width / 2.0 + self.flange_thickness
        y_high = self.flange_width / 2.0 + self.bend3_width / 2.0 - self.rib_width - self.flange_thickness
        attempts = 0
        while len(positions) < self.rib_count and attempts < self.rib_count * 80:
            attempts += 1
            if y_low >= y_high:
                break
            y = random.uniform(y_low, y_high)
            if all(abs(y - old_y) >= self.rib_width * random.uniform(1.25, 1.75) for old_y in positions):
                positions.append(y)
        return positions or [self.flange_width / 2.0 - self.rib_width / 2.0]

    def _with_position(self, method_name):
        old_position = self.rib_position
        old_single_mode = getattr(self, "_single_rib_mode", False)
        shapes = []
        try:
            self._single_rib_mode = True
            for position in self.rib_positions:
                self.rib_position = position
                shapes.append(getattr(Rib, method_name)(self))
        finally:
            self.rib_position = old_position
            self._single_rib_mode = old_single_mode
        return _fuse_shape_list(shapes)

    def fuse_feature(self):
        if getattr(self, "_single_rib_mode", False):
            return Rib.fuse_feature(self)
        return self._with_position("fuse_feature")

    def cut_flange(self):
        if getattr(self, "_single_rib_mode", False):
            return Rib.cut_flange(self)
        return self._with_position("cut_flange")

    def feature_local(self):
        if getattr(self, "_single_rib_mode", False):
            return Rib.feature_local(self)
        return self._with_position("feature_local")


class Rip(object):  # 
    def __init__(self, flange_length, flange_width, flange_thickness, rip_width, rip_depth):

        self.flange_length = float(flange_length)  # 
        self.flange_width = float(flange_width)  # 
        self.flange_thickness = float(flange_thickness)  # ?
        self.rip_width = float(rip_width)  # ?
        self.rip_depth = float(rip_depth)  # ?
        self.rip_position = self.flange_length/2 - self.rip_width/2 - 1.0  # 

    def feature_local(self):  # 
        p1 = gp_Pnt(self.rip_position, self.flange_width, 0.)
        p2 = gp_Pnt(self.rip_position, self.flange_width - self.rip_depth, 0.)
        p3 = gp_Pnt(self.rip_position + self.rip_width, self.flange_width - self.rip_depth, 0.)
        p4 = gp_Pnt(self.rip_position + self.rip_width, self.flange_width, 0.)  # ?
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value()).Edge()
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p4).Value()).Edge()
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p2, p3).Value()).Edge()
        e4 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p4, p3).Value()).Edge()  # 
        w1 = BRepBuilderAPI_MakeWire(e1, e2, e3, e4)  # 
        f1 = BRepBuilderAPI_MakeFace(w1.Wire())  # 
        rip = BRepPrimAPI_MakePrism(f1.Face(), gp_Vec(0., 0., self.flange_thickness))  # 

        return rip.Shape()


class VariableRip(Rip):
    def __init__(self, flange_length, flange_width, flange_thickness, rip_width, rip_depth, profile_kind=None):
        super().__init__(flange_length, flange_width, flange_thickness, rip_width, rip_depth)
        self.rip_profile_kind = profile_kind or random.choice(["rect", "trapezoid", "profiled", "zigzag", "stepped"])
        self.edge_side = "top"
        self.rip_points = self._rotate_points_to_edge(self._top_edge_points())
        self.rip_point_count = len(self.rip_points)
        self.variant_id = f"rip_{self.rip_profile_kind}_{self.edge_side}_{self.rip_point_count}pts"

    def _top_edge_points(self):
        width = self.rip_width * random.uniform(0.75, 1.45)
        depth = self.rip_depth * random.uniform(0.65, 1.35)
        bend_keepout = max(4.0, self.flange_thickness * 3.0)
        x_low = bend_keepout
        x_high = self.flange_length - width - bend_keepout
        x0 = random.uniform(x_low, max(x_low, x_high))
        x1 = min(self.flange_length - 0.4, x0 + width)
        y_edge = self.flange_width
        y_inner = max(0.4, y_edge - depth)
        if self.rip_profile_kind == "rect":
            return [gp_Pnt(x0, y_edge, 0.0), gp_Pnt(x0, y_inner, 0.0),
                    gp_Pnt(x1, y_inner, 0.0), gp_Pnt(x1, y_edge, 0.0)]
        if self.rip_profile_kind == "trapezoid":
            inset = width * random.uniform(0.12, 0.28)
            return [gp_Pnt(x0, y_edge, 0.0), gp_Pnt(x0 + inset, y_inner, 0.0),
                    gp_Pnt(x1 - inset, y_inner, 0.0), gp_Pnt(x1, y_edge, 0.0)]
        if self.rip_profile_kind == "zigzag":
            mid = (x0 + x1) * 0.5
            return [gp_Pnt(x0, y_edge, 0.0), gp_Pnt(x0 + width * 0.18, y_inner + depth * 0.2, 0.0),
                    gp_Pnt(mid, y_inner, 0.0), gp_Pnt(x1 - width * 0.18, y_inner + depth * 0.2, 0.0),
                    gp_Pnt(x1, y_edge, 0.0)]
        if self.rip_profile_kind == "stepped":
            step_count = random.randint(2, 4)
            points = [gp_Pnt(x0, y_edge, 0.0), gp_Pnt(x0, y_inner + depth * random.uniform(0.1, 0.35), 0.0)]
            for index in range(step_count):
                t0 = (index + 0.5) / step_count
                local_x = x0 + width * t0
                local_depth = depth * random.uniform(0.55, 1.0)
                points.append(gp_Pnt(local_x, y_edge - local_depth, 0.0))
                if index < step_count - 1:
                    t1 = (index + 1.0) / step_count
                    points.append(gp_Pnt(x0 + width * t1, y_edge - local_depth, 0.0))
            points.append(gp_Pnt(x1, y_inner + depth * random.uniform(0.1, 0.35), 0.0))
            points.append(gp_Pnt(x1, y_edge, 0.0))
            return points
        points = [gp_Pnt(x0, y_edge, 0.0)]
        inner_count = random.randint(2, 8)
        for index in range(inner_count):
            t = (index + 1) / (inner_count + 1)
            local_x = x0 + width * t + random.uniform(-width * 0.08, width * 0.08)
            local_y = y_edge - depth * random.uniform(0.45, 1.0)
            points.append(gp_Pnt(local_x, local_y, 0.0))
        points.append(gp_Pnt(x1, y_edge, 0.0))
        return points

    def _rotate_points_to_edge(self, points):
        if self.edge_side == "top":
            return points
        rotated = []
        for point in points:
            x = point.X()
            y = point.Y()
            if self.edge_side == "bottom":
                rotated.append(gp_Pnt(x, self.flange_width - y, 0.0))
            elif self.edge_side == "left":
                rotated.append(gp_Pnt(self.flange_width - y, x, 0.0))
            else:
                rotated.append(gp_Pnt(y, x, 0.0))
        return rotated

    def feature_local(self):
        return _make_polygon_prism(self.rip_points, gp_Vec(0.0, 0.0, self.flange_thickness))


class CommonHole(object):  # 
    def __init__(self, flange_length, flange_width, flange_thickness, bend4_radius, bend4_height,
                 bend4_width, hole_spacing, small_hole_radius, hole_count=4, split_segments=None):

        self.flange_length = float(flange_length)  # 
        self.flange_width = float(flange_width)  # 
        self.flange_thickness = float(flange_thickness)  # ?
        self.bend4_radius = float(bend4_radius)  # ?
        self.bend4_height = float(bend4_height)  # ?
        self.bend4_width = float(bend4_width)  # ?
        self.hole_spacing = float(hole_spacing)  # 
        self.small_hole_radius = float(small_hole_radius)  # 
        self.hole_count = max(1, int(hole_count))
        self.split_segments = int(split_segments if split_segments is not None else random.choice([1, 1, 2]))
        self.split_phase = random.uniform(0.0, pi)
        self.variant_id = f"common_hole_fixed_{self.hole_count}_split{self.split_segments}"

    def _hole_tool(self, center, normal, radius, vector, phase_offset=0.0):
        if self.split_segments == 2:
            return _split_circle_prism(
                center,
                normal,
                radius,
                vector,
                phase=self.split_phase + float(phase_offset),
            )
        return _circle_prism(center, normal, radius, vector)

    def feature_local(self):  # ?
        f_p1 = self.flange_length/2 - self.bend4_width/2 + self.hole_spacing
        f_p2 = self.flange_length/2 + self.bend4_width/2 - self.hole_spacing
        z = self.flange_thickness - self.bend4_radius
        c1 = gp_Pnt(f_p1, 0., z - self.bend4_height + self.hole_spacing)
        c2 = gp_Pnt(f_p1, 0., z - self.hole_spacing)
        c3 = gp_Pnt(f_p2, 0., z - self.bend4_height + self.hole_spacing)
        c4 = gp_Pnt(f_p2, 0., z - self.hole_spacing)
        n1 = gp_Vec(0., self.flange_thickness, 0.)  # 
        tools = [
            self._hole_tool(c1, gp_Dir(0., 1., 0.), self.small_hole_radius, n1, 0.0),
            self._hole_tool(c2, gp_Dir(0., 1., 0.), self.small_hole_radius, n1, pi * 0.25),
            self._hole_tool(c3, gp_Dir(0., 1., 0.), self.small_hole_radius, n1, pi * 0.5),
            self._hole_tool(c4, gp_Dir(0., 1., 0.), self.small_hole_radius, n1, pi * 0.75),
        ]
        return _fuse_shape_list(tools)


class VariableCommonHole(CommonHole):
    def __init__(self, flange_length, flange_width, flange_thickness, bend4_radius, bend4_height,
                 bend4_width, hole_spacing, small_hole_radius, hole_count=4, split_segments=None):
        super().__init__(
            flange_length,
            flange_width,
            flange_thickness,
            bend4_radius,
            bend4_height,
            bend4_width,
            hole_spacing,
            small_hole_radius,
            hole_count=hole_count,
            split_segments=split_segments,
        )
        self.variant_id = f"common_hole_multi_{self.hole_count}_split{self.split_segments}"
        self.hole_specs = self._sample_hole_specs()

    def _sample_hole_specs(self):
        f_p1 = self.flange_length / 2 - self.bend4_width / 2 + self.hole_spacing
        f_p2 = self.flange_length / 2 + self.bend4_width / 2 - self.hole_spacing
        z = self.flange_thickness - self.bend4_radius
        z1 = z - self.bend4_height + self.hole_spacing
        z2 = z - self.hole_spacing
        radius = self.small_hole_radius
        if self.hole_count == 4:
            return [(f_p1, z1, radius), (f_p1, z2, radius), (f_p2, z1, radius), (f_p2, z2, radius)]
        specs = []
        x_low = min(f_p1, f_p2) + radius * 2.2
        x_high = max(f_p1, f_p2) - radius * 2.2
        z_low = min(z1, z2) + radius * 2.2
        z_high = max(z1, z2) - radius * 2.2
        if x_low >= x_high or z_low >= z_high:
            return [(f_p1, z1, radius), (f_p2, z2, radius)][: self.hole_count]
        attempts = 0
        while len(specs) < self.hole_count and attempts < self.hole_count * 80:
            attempts += 1
            local_radius = radius * random.uniform(0.78, 1.18)
            cx = random.uniform(x_low, x_high)
            cz = random.uniform(z_low, z_high)
            if all(((cx - ox) ** 2 + (cz - oz) ** 2) ** 0.5 >= (local_radius + oradius) * 2.4
                   for ox, oz, oradius in specs):
                specs.append((cx, cz, local_radius))
        return specs or [((f_p1 + f_p2) * 0.5, (z1 + z2) * 0.5, radius)]

    def feature_local(self):
        tools = []
        prism_vector = gp_Vec(0., self.flange_thickness, 0.)
        normal = gp_Dir(0., 1., 0.)
        for index, (cx, cz, radius) in enumerate(self.hole_specs):
            center = gp_Pnt(cx, 0., cz)
            tools.append(self._hole_tool(center, normal, radius, prism_vector, phase_offset=index * pi * 0.25))
        return _fuse_shape_list(tools)


class MultiPlateCommonHole(VariableCommonHole):
    def __init__(self, flange_length, flange_width, flange_thickness, bend4_radius, bend4_height,
                 bend4_width, hole_spacing, small_hole_radius, hole_count=4, plate_modes=None):
        self.plate_modes = list(plate_modes or ["base", "side_y"])
        super().__init__(
            flange_length,
            flange_width,
            flange_thickness,
            bend4_radius,
            bend4_height,
            bend4_width,
            hole_spacing,
            small_hole_radius,
            hole_count=hole_count,
        )
        self.split_segments = random.choice([1, 1, 2])
        used_modes = sorted({spec[0] for spec in self.hole_specs})
        self.variant_id = f"common_hole_multiplate_{self.hole_count}_{'-'.join(used_modes)}_split{self.split_segments}"

    def _sample_hole_specs(self):
        specs = []
        attempts = 0
        radius_base = self.small_hole_radius
        while len(specs) < self.hole_count and attempts < self.hole_count * 120:
            attempts += 1
            mode = random.choice(self.plate_modes)
            radius = radius_base * random.uniform(0.65, 1.25)
            if mode == "base":
                margin = radius * 2.4 + 2.0
                x_low, x_high = margin, self.flange_length - margin
                y_low, y_high = margin, self.flange_width - margin
                if x_low >= x_high or y_low >= y_high:
                    continue
                cx = random.uniform(x_low, x_high)
                cy = random.uniform(y_low, y_high)
                key = (cx, cy)
            else:
                x_center = self.flange_length / 2.0
                x_span = max(self.bend4_width * 0.5 - radius * 2.4, radius)
                z_top = self.flange_thickness - self.bend4_radius - self.hole_spacing
                z_bottom = self.flange_thickness - self.bend4_radius - self.bend4_height + self.hole_spacing
                z_low = min(z_bottom, z_top) + radius * 2.1
                z_high = max(z_bottom, z_top) - radius * 2.1
                if z_low >= z_high:
                    continue
                cx = random.uniform(x_center - x_span, x_center + x_span)
                cy = random.uniform(z_low, z_high)
                key = (cx, cy)
            if all(((key[0] - old[1]) ** 2 + (key[1] - old[2]) ** 2) ** 0.5 >= (radius + old[3]) * 2.35
                   for old in specs):
                specs.append((mode, key[0], key[1], radius))
        if specs:
            return specs
        return [("base", self.flange_length * 0.5, self.flange_width * 0.5, radius_base)]

    def feature_local(self):
        tools = []
        for index, (mode, a, b, radius) in enumerate(self.hole_specs):
            if mode == "base":
                center = gp_Pnt(a, b, 0.0)
                normal = gp_Dir(0.0, 0.0, 1.0)
                vector = gp_Vec(0.0, 0.0, self.flange_thickness)
            else:
                center = gp_Pnt(a, 0.0, b)
                normal = gp_Dir(0.0, 1.0, 0.0)
                vector = gp_Vec(0.0, self.flange_thickness, 0.0)
            tools.append(self._hole_tool(center, normal, radius, vector, phase_offset=index * pi * 0.25))
        return _fuse_shape_list(tools)


class CommonGroove(object):  # 
    def __init__(self, flange_length, flange_width, flange_thickness, groove_spacing, groove_angle, groove_length,
                 groove_width):

        self.flange_length = float(flange_length)  # 
        self.flange_width = float(flange_width)  # 
        self.flange_thickness = float(flange_thickness)  # ?
        self.groove_spacing = float(groove_spacing)  # ?
        self.groove_angle = float(radians(groove_angle))  # 
        self.groove_length = float(groove_length)  # ?
        self.groove_width = float(groove_width)  # ?

    def feature_local(self):  # ?
        delta_y_1 = self.groove_length/2 * cos(self.groove_angle)
        delta_y_2 = self.groove_width/2 * sin(self.groove_angle)
        delta_x_1 = self.groove_length/2 * sin(self.groove_angle)
        delta_x_2 = self.groove_width/2 * cos(self.groove_angle)
        y1 = self.flange_width/2 + self.groove_spacing
        y2 = self.flange_width / 2 - self.groove_spacing
        x1 = self.flange_length/2 + self.groove_spacing/2
        x2 = self.flange_length/2 - self.groove_spacing/2
        p1 = gp_Pnt(x1 + delta_x_1 + delta_x_2, y1 - delta_y_1 + delta_y_2, 0.)
        p2 = gp_Pnt(x1 + delta_x_1 - delta_x_2, y1 - delta_y_1 - delta_y_2, 0.)
        p3 = gp_Pnt(x1 - delta_x_1 + delta_x_2, y1 + delta_y_1 + delta_y_2, 0.)
        p4 = gp_Pnt(x1 - delta_x_1 - delta_x_2, y1 + delta_y_1 - delta_y_2, 0.)
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p3).Value()).Edge()
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p2, p4).Value()).Edge()  # ?
        c1 = gp_Pnt(x1 + delta_x_1, y1 - delta_y_1, 0.)
        c2 = gp_Pnt(x1 - delta_x_1, y1 + delta_y_1, 0.)  # 
        circle_1 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 0., 1.)), self.groove_width/2)
        circle_2 = gp_Circ(gp_Ax2(c2, gp_Dir(0., 0., 1.)), self.groove_width/2)
        circle_are_1 = GC_MakeArcOfCircle(circle_1, self.groove_angle + radians(180), self.groove_angle, True)
        circle_arc_2 = GC_MakeArcOfCircle(circle_2, self.groove_angle, self.groove_angle + radians(180), True)  # ?
        circle_e_1 = BRepBuilderAPI_MakeEdge(circle_are_1.Value()).Edge()
        circle_e_2 = BRepBuilderAPI_MakeEdge(circle_arc_2.Value()).Edge()  # ?
        groove_f1 = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(circle_e_1, e1, circle_e_2, e2).Wire())
        groove1 = BRepPrimAPI_MakePrism(groove_f1.Face(), gp_Vec(0., 0., self.flange_thickness))

        p5 = gp_Pnt(x1 + delta_x_1 + delta_x_2, y2 + delta_y_1 - delta_y_2, 0.)
        p6 = gp_Pnt(x1 + delta_x_1 - delta_x_2, y2 + delta_y_1 + delta_y_2, 0.)
        p7 = gp_Pnt(x1 - delta_x_1 + delta_x_2, y2 - delta_y_1 - delta_y_2, 0.)
        p8 = gp_Pnt(x1 - delta_x_1 - delta_x_2, y2 - delta_y_1 + delta_y_2, 0.)
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p5, p7).Value()).Edge()
        e4 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p6, p8).Value()).Edge()  # ?
        c3 = gp_Pnt(x1 + delta_x_1, y2 + delta_y_1, 0.)
        c4 = gp_Pnt(x1 - delta_x_1, y2 - delta_y_1, 0.)  # 
        circle_3 = gp_Circ(gp_Ax2(c3, gp_Dir(0., 0., 1.)), self.groove_width / 2)
        circle_4 = gp_Circ(gp_Ax2(c4, gp_Dir(0., 0., 1.)), self.groove_width / 2)
        circle_are_3 = GC_MakeArcOfCircle(circle_3, -self.groove_angle, -self.groove_angle + radians(180), True)
        circle_arc_4 = GC_MakeArcOfCircle(circle_4, -self.groove_angle + radians(180), -self.groove_angle, True)
        circle_e_3 = BRepBuilderAPI_MakeEdge(circle_are_3.Value()).Edge()
        circle_e_4 = BRepBuilderAPI_MakeEdge(circle_arc_4.Value()).Edge()  # ?
        groove_f2 = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(circle_e_3, e3, circle_e_4, e4).Wire())
        groove2 = BRepPrimAPI_MakePrism(groove_f2.Face(), gp_Vec(0., 0., self.flange_thickness))

        p9 = gp_Pnt(x2 - delta_x_1 - delta_x_2, y1 - delta_y_1 + delta_y_2, 0.)
        p10 = gp_Pnt(x2 - delta_x_1 + delta_x_2, y1 - delta_y_1 - delta_y_2, 0.)
        p11 = gp_Pnt(x2 + delta_x_1 - delta_x_2, y1 + delta_y_1 + delta_y_2, 0.)
        p12 = gp_Pnt(x2 + delta_x_1 + delta_x_2, y1 + delta_y_1 - delta_y_2, 0.)
        e5 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p9, p11).Value()).Edge()
        e6 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p10, p12).Value()).Edge()  # ?
        c5 = gp_Pnt(x2 - delta_x_1, y1 - delta_y_1, 0.)
        c6 = gp_Pnt(x2 + delta_x_1, y1 + delta_y_1, 0.)  # 
        circle_5 = gp_Circ(gp_Ax2(c5, gp_Dir(0., 0., 1.)), self.groove_width / 2)
        circle_6 = gp_Circ(gp_Ax2(c6, gp_Dir(0., 0., 1.)), self.groove_width / 2)
        circle_are_5 = GC_MakeArcOfCircle(circle_5, -self.groove_angle + radians(180), -self.groove_angle, True)
        circle_arc_6 = GC_MakeArcOfCircle(circle_6, -self.groove_angle, -self.groove_angle + radians(180), True)
        circle_e_5 = BRepBuilderAPI_MakeEdge(circle_are_5.Value()).Edge()
        circle_e_6 = BRepBuilderAPI_MakeEdge(circle_arc_6.Value()).Edge()  # ?
        groove_f3 = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(circle_e_5, e5, circle_e_6, e6).Wire())
        groove3 = BRepPrimAPI_MakePrism(groove_f3.Face(), gp_Vec(0., 0., self.flange_thickness))

        p13 = gp_Pnt(x2 - delta_x_1 - delta_x_2, y2 + delta_y_1 - delta_y_2, 0.)
        p14 = gp_Pnt(x2 - delta_x_1 + delta_x_2, y2 + delta_y_1 + delta_y_2, 0.)
        p15 = gp_Pnt(x2 + delta_x_1 - delta_x_2, y2 - delta_y_1 - delta_y_2, 0.)
        p16 = gp_Pnt(x2 + delta_x_1 + delta_x_2, y2 - delta_y_1 + delta_y_2, 0.)
        e7 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p13, p15).Value()).Edge()
        e8 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p14, p16).Value()).Edge()  # ?
        c7 = gp_Pnt(x2 - delta_x_1, y2 + delta_y_1, 0.)
        c8 = gp_Pnt(x2 + delta_x_1, y2 - delta_y_1, 0.)  # 
        circle_7 = gp_Circ(gp_Ax2(c7, gp_Dir(0., 0., 1.)), self.groove_width / 2)
        circle_8 = gp_Circ(gp_Ax2(c8, gp_Dir(0., 0., 1.)), self.groove_width / 2)
        circle_are_7 = GC_MakeArcOfCircle(circle_7, self.groove_angle, self.groove_angle + radians(180), True)
        circle_arc_8 = GC_MakeArcOfCircle(circle_8, self.groove_angle + radians(180), self.groove_angle, True)  # ?
        circle_e_7 = BRepBuilderAPI_MakeEdge(circle_are_7.Value()).Edge()
        circle_e_8 = BRepBuilderAPI_MakeEdge(circle_arc_8.Value()).Edge()  # ?
        groove_f4 = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(circle_e_7, e7, circle_e_8, e8).Wire())
        groove4 = BRepPrimAPI_MakePrism(groove_f4.Face(), gp_Vec(0., 0., self.flange_thickness))
        groove = BRepAlgoAPI_Fuse(BRepAlgoAPI_Fuse(groove1.Shape(), groove2.Shape()).Shape(),
                                  BRepAlgoAPI_Fuse(groove3.Shape(), groove4.Shape()).Shape())

        return groove.Shape()


class VariableSlotGroove(CommonGroove):
    def __init__(self, flange_length, flange_width, flange_thickness, groove_spacing, groove_angle, groove_length,
                 groove_width, slot_count=None):
        super().__init__(flange_length, flange_width, flange_thickness, groove_spacing, groove_angle,
                         groove_length, groove_width)
        self.slot_count = int(slot_count if slot_count is not None else random.randint(1, 7))
        self.slot_specs = self._sample_slot_specs()
        self.variant_id = f"slot_random_{len(self.slot_specs)}"

    def _sample_slot_specs(self):
        specs = []
        attempts = 0
        while len(specs) < self.slot_count and attempts < self.slot_count * 120:
            attempts += 1
            length = self.groove_length * random.uniform(0.65, 1.45)
            width = self.groove_width * random.uniform(0.45, 0.95)
            angle = random.uniform(0.0, pi)
            radius = width * 0.5
            margin = max(length * 0.55 + radius + 1.5, self.flange_thickness * 3.0 + 4.0)
            if margin * 2.0 >= min(self.flange_length, self.flange_width):
                length = min(length, min(self.flange_length, self.flange_width) * 0.28)
                margin = length * 0.55 + radius + 1.5
            x_low, x_high = margin, self.flange_length - margin
            y_low, y_high = margin, self.flange_width - margin
            if x_low >= x_high or y_low >= y_high:
                continue
            cx = random.uniform(x_low, x_high)
            cy = random.uniform(y_low, y_high)
            keepout = length * 0.55 + width
            if all(((cx - ox) ** 2 + (cy - oy) ** 2) ** 0.5 >= keepout + old_keepout
                   for ox, oy, old_keepout in [(s[0], s[1], s[2] * 0.55 + s[3]) for s in specs]):
                specs.append((cx, cy, length, width, angle))
        if specs:
            return specs
        return [(self.flange_length * 0.5, self.flange_width * 0.5, self.groove_length, self.groove_width,
                 self.groove_angle)]

    def feature_local(self):
        tools = []
        for cx, cy, length, width, angle in self.slot_specs:
            tools.append(_make_slot_prism(cx, cy, length, width, angle, gp_Vec(0.0, 0.0, self.flange_thickness)))
        return _fuse_shape_list(tools)


class Vent(object):  # ?
    def __init__(self, flange_length, flange_width, flange_thickness,
                 vent_x_position, vent_y_position, vent_spacing,first_radius, hole_width=()):

        self.flange_length = float(flange_length)  # 
        self.flange_width = float(flange_width)  # 
        self.flange_thickness = float(flange_thickness)  # ?
        self.vent_x_position = float(vent_x_position)  # x
        self.vent_y_position = float(vent_y_position)  # y
        self.vent_spacing = float(vent_spacing)  # 
        self.first_radius = float(first_radius)  # ?
        self.hole_width = hole_width  # 

    def feature_local(self):
        # ?
        c = gp_Pnt(self.vent_x_position - self.vent_spacing/2, self.vent_y_position + self.vent_spacing/2, 0.)  # 
        axis = gp_Dir(0., 0., 1.)
        circle_axis = gp_Ax2(c, axis)  # ?
        circle = gp_Circ(circle_axis, self.first_radius)
        circle_arc = GC_MakeArcOfCircle(circle, radians(90), radians(180), True)
        p1 = gp_Pnt(self.vent_x_position - self.vent_spacing/2 - self.first_radius,
                    self.vent_y_position + self.vent_spacing/2, 0.)
        p2 = gp_Pnt(self.vent_x_position - self.vent_spacing/2,
                    self.vent_y_position + self.vent_spacing/2 + self.first_radius, 0.)
        circle_arc_e = BRepBuilderAPI_MakeEdge(circle_arc.Value())
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(c, p1).Value())
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(c, p2).Value())
        w1 = BRepBuilderAPI_MakeWire(circle_arc_e.Edge(), e1.Edge(), e2.Edge())
        f1 = BRepBuilderAPI_MakeFace(w1.Wire())
        n1 = gp_Vec(0., 0., self.flange_thickness)
        vent = BRepPrimAPI_MakePrism(f1.Face(), n1)
        vent_radius = self.first_radius + self.vent_spacing
        for i in self.hole_width:
            i = float(i)
            circle1 = gp_Circ(circle_axis, vent_radius)
            circle_arc1 = GC_MakeArcOfCircle(circle1, radians(90), radians(180), True)
            p3 = gp_Pnt(self.vent_x_position - self.vent_spacing/2 - vent_radius,
                        self.vent_y_position + self.vent_spacing/2, 0.)
            p4 = gp_Pnt(self.vent_x_position - self.vent_spacing/2,
                        self.vent_y_position + self.vent_spacing/2 + vent_radius, 0.)
            vent_radius += i
            circle2 = gp_Circ(circle_axis, vent_radius)
            circle_arc2 = GC_MakeArcOfCircle(circle2, radians(90), radians(180), True)
            p5 = gp_Pnt(self.vent_x_position - self.vent_spacing/2 - vent_radius,
                        self.vent_y_position + self.vent_spacing/2, 0.)
            p6 = gp_Pnt(self.vent_x_position - self.vent_spacing/2,
                        self.vent_y_position + self.vent_spacing/2 + vent_radius, 0.)
            circle_arc_e1 = BRepBuilderAPI_MakeEdge(circle_arc1.Value())
            circle_arc_e2 = BRepBuilderAPI_MakeEdge(circle_arc2.Value())
            e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p5).Value())
            e4 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p4, p6).Value())
            w2 = BRepBuilderAPI_MakeWire(circle_arc_e1.Edge(), e3.Edge(), e4.Edge())
            w2.Add(circle_arc_e2.Edge())
            f2 = BRepBuilderAPI_MakeFace(w2.Wire())
            hole = BRepPrimAPI_MakePrism(f2.Face(), n1)
            vent = BRepAlgoAPI_Fuse(vent.Shape(), hole.Shape())
            vent_radius = vent_radius + self.vent_spacing

        # ?
        c1 = gp_Pnt(self.vent_x_position + self.vent_spacing / 2, self.vent_y_position + self.vent_spacing / 2,
                    0.)  # 
        circle_axis_1 = gp_Ax2(c1, axis)  # ?
        circle_3 = gp_Circ(circle_axis_1, self.first_radius)
        circle_arc_3 = GC_MakeArcOfCircle(circle_3, radians(0), radians(90), True)
        p7 = gp_Pnt(self.vent_x_position + self.vent_spacing / 2 + self.first_radius,
                    self.vent_y_position + self.vent_spacing / 2, 0.)
        p8 = gp_Pnt(self.vent_x_position + self.vent_spacing / 2,
                    self.vent_y_position + self.vent_spacing / 2 + self.first_radius, 0.)
        circle_arc_e3 = BRepBuilderAPI_MakeEdge(circle_arc_3.Value())
        e5 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(c1, p7).Value())
        e6 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(c1, p8).Value())
        w3 = BRepBuilderAPI_MakeWire(circle_arc_e3.Edge(), e5.Edge(), e6.Edge())
        f3 = BRepBuilderAPI_MakeFace(w3.Wire())
        vent1 = BRepPrimAPI_MakePrism(f3.Face(), n1)
        vent_radius = self.first_radius + self.vent_spacing
        for i in self.hole_width:
            i = float(i)
            circle4 = gp_Circ(circle_axis_1, vent_radius)
            circle_arc4 = GC_MakeArcOfCircle(circle4, radians(0), radians(90), True)
            p9 = gp_Pnt(self.vent_x_position + self.vent_spacing / 2 + vent_radius,
                        self.vent_y_position + self.vent_spacing / 2, 0.)
            p10 = gp_Pnt(self.vent_x_position + self.vent_spacing / 2,
                         self.vent_y_position + self.vent_spacing / 2 + vent_radius, 0.)
            vent_radius += i
            circle5 = gp_Circ(circle_axis_1, vent_radius)
            circle_arc5 = GC_MakeArcOfCircle(circle5, radians(0), radians(90), True)
            p11 = gp_Pnt(self.vent_x_position + self.vent_spacing / 2 + vent_radius,
                         self.vent_y_position + self.vent_spacing / 2, 0.)
            p12 = gp_Pnt(self.vent_x_position + self.vent_spacing / 2,
                         self.vent_y_position + self.vent_spacing / 2 + vent_radius, 0.)
            circle_arc_e4 = BRepBuilderAPI_MakeEdge(circle_arc4.Value())
            circle_arc_e5 = BRepBuilderAPI_MakeEdge(circle_arc5.Value())
            e7 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p9, p11).Value())
            e8 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p10, p12).Value())
            w4 = BRepBuilderAPI_MakeWire(circle_arc_e4.Edge(), e7.Edge(), e8.Edge())
            w4.Add(circle_arc_e5.Edge())
            f4 = BRepBuilderAPI_MakeFace(w4.Wire())
            hole1 = BRepPrimAPI_MakePrism(f4.Face(), n1)
            vent1 = BRepAlgoAPI_Fuse(vent1.Shape(), hole1.Shape())
            vent_radius = vent_radius + self.vent_spacing

        # ?
        c2 = gp_Pnt(self.vent_x_position + self.vent_spacing / 2, self.vent_y_position - self.vent_spacing / 2,
                    0.)  # 
        circle_axis_2 = gp_Ax2(c2, axis)  # ?
        circle_6 = gp_Circ(circle_axis_2, self.first_radius)
        circle_arc_6 = GC_MakeArcOfCircle(circle_6, -radians(90), radians(0), True)
        p13 = gp_Pnt(self.vent_x_position + self.vent_spacing / 2 + self.first_radius,
                     self.vent_y_position - self.vent_spacing / 2, 0.)
        p14 = gp_Pnt(self.vent_x_position + self.vent_spacing / 2,
                     self.vent_y_position - self.vent_spacing / 2 - self.first_radius, 0.)
        circle_arc_e6 = BRepBuilderAPI_MakeEdge(circle_arc_6.Value())
        e9 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(c2, p13).Value())
        e10 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(c2, p14).Value())
        w5 = BRepBuilderAPI_MakeWire(circle_arc_e6.Edge(), e9.Edge(), e10.Edge())
        f5 = BRepBuilderAPI_MakeFace(w5.Wire())
        vent2 = BRepPrimAPI_MakePrism(f5.Face(), n1)
        vent_radius = self.first_radius + self.vent_spacing
        for i in self.hole_width:
            i = float(i)
            circle7 = gp_Circ(circle_axis_2, vent_radius)
            circle_arc7 = GC_MakeArcOfCircle(circle7, -radians(90), radians(0), True)
            p15 = gp_Pnt(self.vent_x_position + self.vent_spacing / 2 + vent_radius,
                         self.vent_y_position - self.vent_spacing / 2, 0.)
            p16 = gp_Pnt(self.vent_x_position + self.vent_spacing / 2,
                         self.vent_y_position - self.vent_spacing / 2 - vent_radius, 0.)
            vent_radius += i
            circle8 = gp_Circ(circle_axis_2, vent_radius)
            circle_arc8 = GC_MakeArcOfCircle(circle8, -radians(90), radians(0), True)
            p17 = gp_Pnt(self.vent_x_position + self.vent_spacing / 2 + vent_radius,
                         self.vent_y_position - self.vent_spacing / 2, 0.)
            p18 = gp_Pnt(self.vent_x_position + self.vent_spacing / 2,
                         self.vent_y_position - self.vent_spacing / 2 - vent_radius, 0.)
            circle_arc_e7 = BRepBuilderAPI_MakeEdge(circle_arc7.Value())
            circle_arc_e8 = BRepBuilderAPI_MakeEdge(circle_arc8.Value())
            e11 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p15, p17).Value())
            e12 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p16, p18).Value())
            w6 = BRepBuilderAPI_MakeWire(circle_arc_e7.Edge(), e11.Edge(), e12.Edge())
            w6.Add(circle_arc_e8.Edge())
            f6 = BRepBuilderAPI_MakeFace(w6.Wire())
            hole2 = BRepPrimAPI_MakePrism(f6.Face(), n1)
            vent2 = BRepAlgoAPI_Fuse(vent2.Shape(), hole2.Shape())
            vent_radius = vent_radius + self.vent_spacing

        # ?
        c3 = gp_Pnt(self.vent_x_position - self.vent_spacing / 2, self.vent_y_position - self.vent_spacing / 2,
                    0.)  # 
        circle_axis_3 = gp_Ax2(c3, axis)  # ?
        circle_9 = gp_Circ(circle_axis_3, self.first_radius)
        circle_arc_9 = GC_MakeArcOfCircle(circle_9, -radians(180), -radians(90), True)
        p19 = gp_Pnt(self.vent_x_position - self.vent_spacing / 2 - self.first_radius,
                     self.vent_y_position - self.vent_spacing / 2, 0.)
        p20 = gp_Pnt(self.vent_x_position - self.vent_spacing / 2,
                     self.vent_y_position - self.vent_spacing / 2 - self.first_radius, 0.)
        circle_arc_e9 = BRepBuilderAPI_MakeEdge(circle_arc_9.Value())
        e13 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(c3, p19).Value())
        e14 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(c3, p20).Value())
        w7 = BRepBuilderAPI_MakeWire(circle_arc_e9.Edge(), e13.Edge(), e14.Edge())
        f7 = BRepBuilderAPI_MakeFace(w7.Wire())
        vent3 = BRepPrimAPI_MakePrism(f7.Face(), n1)
        vent_radius = self.first_radius + self.vent_spacing
        for i in self.hole_width:
            i = float(i)
            circle10 = gp_Circ(circle_axis_3, vent_radius)
            circle_arc10 = GC_MakeArcOfCircle(circle10, -radians(180), -radians(90), True)
            p21 = gp_Pnt(self.vent_x_position - self.vent_spacing / 2 - vent_radius,
                         self.vent_y_position - self.vent_spacing / 2, 0.)
            p22 = gp_Pnt(self.vent_x_position - self.vent_spacing / 2,
                         self.vent_y_position - self.vent_spacing / 2 - vent_radius, 0.)
            vent_radius += i
            circle11 = gp_Circ(circle_axis_3, vent_radius)
            circle_arc11 = GC_MakeArcOfCircle(circle11, -radians(180), -radians(90), True)
            p23 = gp_Pnt(self.vent_x_position - self.vent_spacing / 2 - vent_radius,
                         self.vent_y_position - self.vent_spacing / 2, 0.)
            p24 = gp_Pnt(self.vent_x_position - self.vent_spacing / 2,
                         self.vent_y_position - self.vent_spacing / 2 - vent_radius, 0.)
            circle_arc_e10 = BRepBuilderAPI_MakeEdge(circle_arc10.Value())
            circle_arc_e11 = BRepBuilderAPI_MakeEdge(circle_arc11.Value())
            e15 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p21, p23).Value())
            e16 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p22, p24).Value())
            w8 = BRepBuilderAPI_MakeWire(circle_arc_e10.Edge(), e15.Edge(), e16.Edge())
            w8.Add(circle_arc_e11.Edge())
            f8 = BRepBuilderAPI_MakeFace(w8.Wire())
            hole3 = BRepPrimAPI_MakePrism(f8.Face(), n1)
            vent3 = BRepAlgoAPI_Fuse(vent3.Shape(), hole3.Shape())
            vent_radius = vent_radius + self.vent_spacing

        vent4 = BRepAlgoAPI_Fuse(vent.Shape(), vent1.Shape())
        vent5 = BRepAlgoAPI_Fuse(vent2.Shape(), vent3.Shape())
        vent_feature = BRepAlgoAPI_Fuse(vent4.Shape(), vent5.Shape())

        return vent_feature.Shape()


class VariableVent(Vent):
    def __init__(self, flange_length, flange_width, flange_thickness,
                 vent_x_position, vent_y_position, vent_spacing, first_radius, hole_width=(),
                 sector_count=None, ring_count=None, cluster_count=None):
        super().__init__(
            flange_length,
            flange_width,
            flange_thickness,
            vent_x_position,
            vent_y_position,
            vent_spacing,
            first_radius,
            hole_width,
        )
        self.sector_count = int(sector_count if sector_count is not None else random.choice([3, 4, 5, 6, 7, 8]))
        self.ring_count = max(3, int(ring_count if ring_count is not None else random.randint(3, 5)))
        self.cluster_count = 1
        self.cut_depth = self.flange_thickness
        self.max_allowed_outer_radius = self._max_allowed_outer_radius()
        self.center_radius = self._sample_center_radius()
        self.ring_rib_width = self._sample_ring_rib_width()
        self.slot_width = self._sample_slot_width()
        self.sector_gap_angle = self._sample_sector_gap_angle()
        self.radial_rib_width = self.sector_gap_angle
        self.outer_radius = self._fit_arc_slot_parameters()
        self.first_radius = self.center_radius
        self.vent_spacing = self.ring_rib_width
        self.ring_widths = [self.slot_width for _ in range(self.ring_count)]
        self.ring_bands = self._build_ring_bands()
        self.max_outer_radius = self.outer_radius
        self.vent_specs = self._sample_vent_specs()
        self.vent_phase = random.uniform(0.0, 2.0 * pi / self.sector_count)
        self.vent_sector_fill = None
        self.variant_id = f"vent_concentric{self.sector_count}_rings_{self.ring_count}_clusters_{self.cluster_count}"

    def _max_allowed_outer_radius(self):
        return max(6.0, min(self.flange_length, self.flange_width) * 0.30 - 5.0)

    def _sample_center_radius(self):
        return random.uniform(1.8, min(3.4, max(1.9, self.max_allowed_outer_radius * 0.28)))

    def _sample_ring_rib_width(self):
        return random.uniform(0.65, 1.10)

    def _sample_slot_width(self):
        if self.hole_width:
            width = min(float(value) for value in self.hole_width)
        else:
            width = random.uniform(0.45, 0.85)
        return max(0.42, min(0.90, width * random.uniform(0.65, 0.95)))

    def _sample_sector_gap_angle(self):
        step = 2.0 * pi / max(1, self.sector_count)
        return random.uniform(step * 0.12, step * 0.24)

    def _required_outer_radius(self):
        return (
            self.center_radius
            + self.ring_count * self.slot_width
            + max(0, self.ring_count - 1) * self.ring_rib_width
            + self.ring_rib_width
        )

    def _fit_arc_slot_parameters(self):
        for _ in range(8):
            required_outer_radius = self._required_outer_radius()
            if required_outer_radius <= self.max_allowed_outer_radius:
                return required_outer_radius
            if self.ring_count > 3:
                self.ring_count -= 1
                continue
            scale = self.max_allowed_outer_radius / max(required_outer_radius, 1.0)
            self.center_radius = max(1.6, self.center_radius * scale)
            self.ring_rib_width = max(0.45, self.ring_rib_width * scale)
            self.slot_width = max(0.35, self.slot_width * scale)
        return min(self.max_allowed_outer_radius, self._required_outer_radius())

    def _build_ring_bands(self):
        ring_bands = []
        radius = self.center_radius
        for _ in range(self.ring_count):
            outer_radius = radius + self.slot_width
            ring_bands.append((radius, outer_radius))
            radius = outer_radius + self.ring_rib_width
        return ring_bands

    def _max_outer_radius(self):
        if not self.ring_bands:
            return self.outer_radius
        return self.outer_radius

    def _shrink_to_fit_base(self):
        max_allowed_radius = self._max_allowed_outer_radius()
        if self.outer_radius <= max_allowed_radius:
            return
        scale = max_allowed_radius / max(self.outer_radius, 1.0)
        self.center_radius = max(1.6, self.center_radius * scale)
        self.ring_rib_width = max(0.45, self.ring_rib_width * scale)
        self.slot_width = max(0.35, self.slot_width * scale)
        self.outer_radius = self._required_outer_radius()
        self.first_radius = self.center_radius
        self.vent_spacing = self.ring_rib_width
        self.ring_widths = [self.slot_width for _ in range(self.ring_count)]
        self.ring_bands = self._build_ring_bands()
        self.max_outer_radius = self.outer_radius

    def _sample_vent_specs(self):
        self._shrink_to_fit_base()
        max_radius = self.max_outer_radius
        specs = []
        attempts = 0
        margin = max(max_radius + 7.0, min(self.flange_length, self.flange_width) * 0.18)
        if margin * 2.0 >= min(self.flange_length, self.flange_width):
            margin = min(self.flange_length, self.flange_width) * 0.40
            max_radius = max(4.5, margin - 7.0)
            if max_radius < self.outer_radius:
                scale = max_radius / max(self.outer_radius, 1.0)
                self.center_radius = max(1.4, self.center_radius * scale)
                self.ring_rib_width = max(0.35, self.ring_rib_width * scale)
                self.slot_width = max(0.30, self.slot_width * scale)
                self.outer_radius = self._required_outer_radius()
                self.first_radius = self.center_radius
                self.vent_spacing = self.ring_rib_width
                self.ring_widths = [self.slot_width for _ in range(self.ring_count)]
                self.ring_bands = self._build_ring_bands()
                max_radius = self.outer_radius
            self.max_outer_radius = max_radius
        while len(specs) < self.cluster_count and attempts < 120:
            attempts += 1
            if margin >= self.flange_length - margin or margin >= self.flange_width - margin:
                break
            cx = random.uniform(margin, self.flange_length - margin)
            cy = random.uniform(margin, self.flange_width - margin)
            if all(((cx - ox) ** 2 + (cy - oy) ** 2) ** 0.5 >= max_radius + old_radius + 3.0
                   for ox, oy, old_radius in specs):
                specs.append((cx, cy, max_radius))
        if specs:
            return specs
        cx = min(max(self.vent_x_position, margin), self.flange_length - margin)
        cy = min(max(self.vent_y_position, margin), self.flange_width - margin)
        return [(cx, cy, max_radius)]

    def feature_tools(self):
        tools = []
        step = 2.0 * pi / self.sector_count
        for cx, cy, max_radius in self.vent_specs:
            for sector_index in range(self.sector_count):
                sector_start = self.vent_phase + step * sector_index
                sector_end = sector_start + step
                for inner_radius, outer_radius in self.ring_bands:
                    sector_gap_angle = min(self.sector_gap_angle, step * 0.60)
                    start_angle = sector_start + sector_gap_angle * 0.5
                    end_angle = sector_end - sector_gap_angle * 0.5
                    if end_angle <= start_angle + 0.05 or outer_radius > max_radius:
                        continue
                    tools.append(
                        _make_annular_sector_prism(
                            cx,
                            cy,
                            inner_radius,
                            outer_radius,
                            start_angle,
                            end_angle,
                            gp_Vec(0.0, 0.0, self.cut_depth),
                        )
                    )
        if not tools:
            raise ValueError("VariableVent generated no annular sector tools")
        return tools

    def feature_local(self):
        tools = self.feature_tools()
        return _compound_shape_list(tools)


class Array(object):  # 
    def __init__(self, flange_length, flange_width, flange_thickness,
                 array_length, array_width,array_x_position, array_y_position, array_spacing, array_num=()):

        self.flange_length = float(flange_length)  # 
        self.flange_width = float(flange_width)  # 
        self.flange_thickness = float(flange_thickness)  # ?
        self.array_length = float(array_length)  # ?
        self.array_width = float(array_width)  # ?
        self.array_x_position = float(array_x_position)  # x
        self.array_y_position = float(array_y_position)  # y
        self.array_spacing = float(array_spacing)  # 
        self.array_num = array_num  # m?

    def feature_local(self):  # 
        p1 = gp_Pnt(self.array_x_position, self.array_y_position, 0.)
        p2 = gp_Pnt(self.array_x_position + self.array_length, self.array_y_position, 0.)
        p3 = gp_Pnt(self.array_x_position, self.array_y_position + self.array_width, 0.)
        p4 = gp_Pnt(self.array_x_position + self.array_length,
                    self.array_y_position + self.array_width, 0.)  # ?
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value()).Edge()
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p3).Value()).Edge()
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p2, p4).Value()).Edge()
        e4 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p4).Value()).Edge()  # 
        w1 = BRepBuilderAPI_MakeWire(e1, e2, e3, e4)  # 
        f1 = BRepBuilderAPI_MakeFace(w1.Wire())  # 
        array = BRepPrimAPI_MakePrism(f1.Face(), gp_Vec(0., 0., self.flange_thickness))  # 

        for j in range(0, self.array_num[1], 1):
            j = float(j)
            y = self.array_width * j + self.array_spacing * j
            for i in range(0, self.array_num[0], 1):
                i = float(i)
                x = self.array_length * i + self.array_spacing * i
                p5 = gp_Pnt(self.array_x_position + x, self.array_y_position + y, 0.)
                p6 = gp_Pnt(self.array_x_position + self.array_length + x, self.array_y_position + y, 0.)
                p7 = gp_Pnt(self.array_x_position + x, self.array_y_position + self.array_width + y, 0.)
                p8 = gp_Pnt(self.array_x_position + self.array_length + x,
                            self.array_y_position + self.array_width + y, 0.)  # ?
                e5 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p5, p6).Value()).Edge()
                e6 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p5, p7).Value()).Edge()
                e7 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p6, p8).Value()).Edge()
                e8 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p7, p8).Value()).Edge()  # 
                w2 = BRepBuilderAPI_MakeWire(e5, e6, e7, e8)  # 
                f2 = BRepBuilderAPI_MakeFace(w2.Wire())  # 
                rip_flange = BRepPrimAPI_MakePrism(f2.Face(), gp_Vec(0., 0., self.flange_thickness))  # 

                array = BRepAlgoAPI_Fuse(array.Shape(), rip_flange.Shape())  # ?

        return array.Shape()


class ProfiledHoleArray(Array):
    def __init__(self, flange_length, flange_width, flange_thickness,
                 array_length, array_width, array_x_position, array_y_position,
                 array_spacing, array_num=(), profile_kind="mixed"):
        super().__init__(
            flange_length,
            flange_width,
            flange_thickness,
            array_length,
            array_width,
            array_x_position,
            array_y_position,
            array_spacing,
            array_num,
        )
        self.profile_kind = profile_kind
        self.variant_id = f"profiled_hole_{profile_kind}_{int(array_num[0])}x{int(array_num[1])}"
        self.hole_specs = self._sample_hole_specs()

    def _choose_profile_kind(self):
        if self.profile_kind != "mixed":
            return self.profile_kind
        return random.choice([
            "rect",
            "hex",
            "octagon",
            "concave_star",
            "irregular_polygon",
            "arc_mixed",
            "spline_mixed",
            "curved_irregular",
        ])

    def _make_spec(self, cx, cy, rx, ry, kind, vertex_count, inner_ratio, jitter, phase):
        point_xy = _profile_kind_point_xy(
            cx,
            cy,
            rx,
            ry,
            kind,
            vertex_count,
            inner_ratio,
            jitter,
            phase,
        )
        segment_kinds = _profile_segment_kinds(kind, len(point_xy))
        return (
            cx,
            cy,
            rx,
            ry,
            kind,
            vertex_count,
            inner_ratio,
            jitter,
            phase,
            point_xy,
            segment_kinds,
        )

    def _sample_hole_specs(self):
        specs = []
        for j in range(0, self.array_num[1], 1):
            for i in range(0, self.array_num[0], 1):
                cx = self.array_x_position + self.array_length * (i + 0.5) + self.array_spacing * i
                cy = self.array_y_position + self.array_width * (j + 0.5) + self.array_spacing * j
                kind = self._choose_profile_kind()
                rx = self.array_length * random.uniform(0.42, 0.54)
                ry = self.array_width * random.uniform(0.42, 0.54)
                vertex_count = random.choice([5, 6, 7, 8])
                if kind == "concave_star":
                    inner_ratio = random.uniform(0.42, 0.68)
                    jitter = random.uniform(0.0, 0.06)
                elif kind in {"irregular_polygon", "arc_mixed", "spline_mixed", "curved_irregular"}:
                    inner_ratio = 1.0
                    jitter = random.uniform(0.04, 0.14)
                else:
                    inner_ratio = 1.0
                    jitter = 0.0
                phase = random.uniform(0.0, radians(45.0))
                specs.append(self._make_spec(cx, cy, rx, ry, kind, vertex_count, inner_ratio, jitter, phase))
        return specs

    def _points_for_spec(self, spec):
        if len(spec) > 9 and spec[9]:
            return _points_from_xy(spec[9])
        cx, cy, rx, ry, kind, vertex_count, inner_ratio, jitter, phase = spec[:9]
        if kind == "rect":
            return [
                gp_Pnt(cx - rx, cy - ry, 0.0),
                gp_Pnt(cx + rx, cy - ry, 0.0),
                gp_Pnt(cx + rx, cy + ry, 0.0),
                gp_Pnt(cx - rx, cy + ry, 0.0),
            ]
        if kind == "hex":
            return _profiled_points(cx, cy, rx, ry, 6, inner_ratio=1.0, phase=phase)
        if kind == "octagon":
            return _profiled_points(cx, cy, rx, ry, 8, inner_ratio=1.0, phase=phase)
        if kind == "concave_star":
            return _profiled_points(cx, cy, rx, ry, vertex_count, inner_ratio=inner_ratio, phase=phase)
        return _profiled_points(cx, cy, rx, ry, vertex_count, inner_ratio=1.0, jitter=jitter, phase=phase)

    def _segment_kinds_for_spec(self, spec, edge_count):
        if len(spec) > 10 and spec[10]:
            return tuple(spec[10])
        kind = spec[4]
        return _profile_segment_kinds(kind, edge_count)

    def _edges_for_spec(self, spec):
        cx, cy, rx, ry = spec[:4]
        points = self._points_for_spec(spec)
        segment_kinds = self._segment_kinds_for_spec(spec, len(points))
        edges = []
        for index, start in enumerate(points):
            end = points[(index + 1) % len(points)]
            segment_kind = segment_kinds[index % len(segment_kinds)]
            edges.append(_profile_segment_edge(start, end, cx, cy, rx, ry, segment_kind, index))
        return edges

    def feature_local(self):
        prism_vector = gp_Vec(0., 0., self.flange_thickness)
        tools = [_make_wire_prism(self._edges_for_spec(spec), prism_vector) for spec in self.hole_specs]
        return _fuse_shape_list(tools)


class ProfiledFreeformHole(ProfiledHoleArray):
    def __init__(self, flange_length, flange_width, flange_thickness,
                 nominal_length, nominal_width, profile_kind="mixed", profile_count=1):
        self.flange_length = float(flange_length)
        self.flange_width = float(flange_width)
        self.flange_thickness = float(flange_thickness)
        self.array_length = float(nominal_length)
        self.array_width = float(nominal_width)
        self.array_spacing = 0.0
        self.array_num = (max(1, int(profile_count)), 1)
        self.profile_kind = profile_kind
        self.profile_count = max(1, int(profile_count))
        self.hole_specs = self._sample_hole_specs()
        kinds = sorted({spec[4] for spec in self.hole_specs})
        self.variant_id = f"profiled_freeform_{self.profile_count}_{'-'.join(kinds)}"

    def _choose_profile_kind(self):
        if self.profile_kind != "mixed":
            return self.profile_kind
        return random.choice([
            "pentagon",
            "hex",
            "octagon",
            "concave_star",
            "irregular_polygon",
            "asymmetric_star",
            "arc_mixed",
            "spline_mixed",
            "curved_irregular",
        ])

    def _sample_hole_specs(self):
        specs = []
        attempts = 0
        while len(specs) < self.profile_count and attempts < self.profile_count * 120:
            attempts += 1
            kind = self._choose_profile_kind()
            rx = self.array_length * random.uniform(0.38, 0.9)
            ry = self.array_width * random.uniform(0.55, 1.55)
            if random.random() < 0.45:
                rx, ry = ry, rx
            margin_x = rx * 1.35 + 2.0
            margin_y = ry * 1.35 + 2.0
            if margin_x * 2.0 >= self.flange_length or margin_y * 2.0 >= self.flange_width:
                scale = min(self.flange_length / max(margin_x * 2.2, 1.0),
                            self.flange_width / max(margin_y * 2.2, 1.0),
                            1.0)
                rx *= max(0.35, scale)
                ry *= max(0.35, scale)
                margin_x = rx * 1.35 + 2.0
                margin_y = ry * 1.35 + 2.0
            if margin_x >= self.flange_length - margin_x or margin_y >= self.flange_width - margin_y:
                continue
            cx = random.uniform(margin_x, self.flange_length - margin_x)
            cy = random.uniform(margin_y, self.flange_width - margin_y)
            keepout = max(rx, ry) * 1.8
            if any(((cx - old[0]) ** 2 + (cy - old[1]) ** 2) ** 0.5 < keepout + max(old[2], old[3]) * 1.8
                   for old in specs):
                continue
            if kind == "pentagon":
                vertex_count = 5
                inner_ratio = 1.0
                jitter = random.uniform(0.04, 0.14)
            elif kind == "asymmetric_star":
                vertex_count = random.choice([5, 6, 7, 8])
                inner_ratio = random.uniform(0.32, 0.58)
                jitter = random.uniform(0.05, 0.18)
            elif kind == "concave_star":
                vertex_count = random.choice([5, 6, 7, 8, 9])
                inner_ratio = random.uniform(0.36, 0.72)
                jitter = random.uniform(0.0, 0.08)
            elif kind == "irregular_polygon":
                vertex_count = random.choice([5, 6, 7, 8, 9, 10, 11, 12])
                inner_ratio = 1.0
                jitter = random.uniform(0.10, 0.24)
            elif kind in {"arc_mixed", "spline_mixed", "curved_irregular"}:
                vertex_count = random.choice([5, 6, 7, 8, 9])
                inner_ratio = 1.0
                jitter = random.uniform(0.06, 0.18)
            elif kind == "hex":
                vertex_count = 6
                inner_ratio = 1.0
                jitter = random.uniform(0.0, 0.08)
            else:
                vertex_count = 8
                inner_ratio = 1.0
                jitter = random.uniform(0.0, 0.08)
            phase = random.uniform(0.0, 2.0 * pi)
            specs.append(self._make_spec(cx, cy, rx, ry, kind, vertex_count, inner_ratio, jitter, phase))
        if specs:
            return specs
        cx = self.flange_length * 0.5
        cy = self.flange_width * 0.5
        return [
            self._make_spec(
                cx,
                cy,
                self.array_length * 0.5,
                self.array_width * 0.8,
                "curved_irregular",
                8,
                1.0,
                0.16,
                random.uniform(0.0, 2.0 * pi),
            )
        ]

    def _points_for_spec(self, spec):
        if len(spec) > 9 and spec[9]:
            return super()._points_for_spec(spec)
        cx, cy, rx, ry, kind, vertex_count, inner_ratio, jitter, phase = spec[:9]
        if kind == "pentagon":
            return _profiled_points(cx, cy, rx, ry, 5, inner_ratio=1.0, jitter=jitter, phase=phase)
        if kind == "asymmetric_star":
            return _profiled_points(
                cx, cy, rx, ry, vertex_count,
                inner_ratio=inner_ratio,
                jitter=jitter,
                phase=phase,
            )
        return super()._points_for_spec(spec)


class ProfiledGroove(object):  # ?
    def __init__(self, flange_length, flange_width, flange_thickness,
                 bend_radius, bend_height, bend5_radius, bend5_width,
                 groove_position, groove_w_in_bend, groove_l_in_bend, groove_l_in_flange, groove_num):

        self.flange_length = float(flange_length)  # 
        self.flange_width = float(flange_width)  # 
        self.flange_thickness = float(flange_thickness)  # ?
        self.bend_radius = float(bend_radius)  # ?
        self.bend_height = float(bend_height)  # ?
        self.bend5_angle = float(radians(70))  # ?
        self.bend5_radius = float(bend5_radius)  # ?
        self.bend5_width = float(bend5_width)  # ?
        self.groove_position = float(groove_position)  # 
        self.groove_w_in_bend = float(groove_w_in_bend)  # ?
        self.groove_l_in_bend = float(groove_l_in_bend)  # ?
        self.groove_l_in_flange = float(groove_l_in_flange)  # ?
        self.groove_num = int(groove_num)  # 

    def single_flange(self, position):
        z = self.bend_radius + self.bend_height - self.bend5_radius
        inter_radius = self.bend5_radius - self.flange_thickness
        c1 = gp_Pnt(self.bend5_radius - self.bend_radius, position, z)  # 
        circle1 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 1., 0.)), self.bend5_radius)  # 
        circle2 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 1., 0.)), inter_radius)  # 
        circle_arc1 = GC_MakeArcOfCircle(circle1, radians(270), radians(270) + self.bend5_angle, True)
        circle_arc2 = GC_MakeArcOfCircle(circle2, radians(270), radians(270) + self.bend5_angle, True)
        circle_arc_e1 = BRepBuilderAPI_MakeEdge(circle_arc1.Value())  # 
        circle_arc_e2 = BRepBuilderAPI_MakeEdge(circle_arc2.Value())  # 
        x1 = -self.bend_radius + self.bend5_radius - self.bend5_radius * cos(self.bend5_angle)
        x2 = -self.bend_radius + self.bend5_radius - inter_radius * cos(self.bend5_angle)  # x
        z1 = z + self.bend5_radius * sin(self.bend5_angle)
        z2 = z + inter_radius * sin(self.bend5_angle)  # z?
        p1 = gp_Pnt(-self.bend_radius, position, z)
        p2 = gp_Pnt(self.flange_thickness - self.bend_radius, position, z)
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(x1, position, z1), gp_Pnt(x2, position, z2)).Value())
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value())  # 
        circle_arc_w1 = BRepBuilderAPI_MakeWire(circle_arc_e1.Edge(), e1.Edge(), circle_arc_e2.Edge(), e2.Edge())
        circle_arc_f1 = BRepBuilderAPI_MakeFace(circle_arc_w1.Wire())  # 
        bend_arc = BRepPrimAPI_MakePrism(circle_arc_f1.Face(), gp_Vec(0., self.groove_w_in_bend, 0.))  # ?

        c2 = gp_Pnt(x1 + self.groove_l_in_bend * sin(self.bend5_angle), position + self.groove_w_in_bend/2,
                    z1 + self.groove_l_in_bend * cos(self.bend5_angle))
        axis_1 = gp_Dir(cos(self.bend5_angle), 0., -sin(self.bend5_angle))
        circle3 = gp_Circ(gp_Ax2(c2, axis_1), self.groove_w_in_bend / 2)
        circle_arc3 = GC_MakeArcOfCircle(circle3, radians(90), -radians(90), True)
        p3 = gp_Pnt(x1, position + self.groove_w_in_bend, z1)
        p4 = gp_Pnt(x1 + self.groove_l_in_bend * sin(self.bend5_angle), position,
                    z1 + self.groove_l_in_bend * cos(self.bend5_angle))
        p5 = gp_Pnt(x1 + self.groove_l_in_bend * sin(self.bend5_angle), position + self.groove_w_in_bend,
                    z1 + self.groove_l_in_bend * cos(self.bend5_angle))
        circle_arc_e3 = BRepBuilderAPI_MakeEdge(circle_arc3.Value()).Edge()
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(x1, position, z1), p3).Value()).Edge()
        e4 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(x1, position, z1), p4).Value()).Edge()
        e5 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p5).Value()).Edge()
        groove1_f = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(e3, e4, e5, circle_arc_e3).Wire())
        n1 = gp_Vec(self.flange_thickness * cos(self.bend5_angle), 0., -self.flange_thickness * sin(self.bend5_angle))
        groove1 = BRepPrimAPI_MakePrism(groove1_f.Face(), n1)  # 

        c3 = gp_Pnt(-self.bend_radius, position + self.groove_w_in_bend/2, z - self.groove_l_in_flange)
        circle4 = gp_Circ(gp_Ax2(c3, gp_Dir(1., 0., 0.)), self.groove_w_in_bend / 2)  # 
        circle_arc4 = GC_MakeArcOfCircle(circle4, radians(90), -radians(90), True)  # ?
        p6 = gp_Pnt(-self.bend_radius, position, z - self.groove_l_in_flange)
        p7 = gp_Pnt(-self.bend_radius, position + self.groove_w_in_bend, z)
        p8 = gp_Pnt(-self.bend_radius, position + self.groove_w_in_bend, z - self.groove_l_in_flange)
        circle_arc_e4 = BRepBuilderAPI_MakeEdge(circle_arc4.Value()).Edge()
        e6 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(-self.bend_radius, position, z), p6).Value()).Edge()
        e7 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(-self.bend_radius, position, z), p7).Value()).Edge()
        e8 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p7, p8).Value()).Edge()
        groove2_f = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(circle_arc_e4, e6, e7, e8).Wire())
        groove2 = BRepPrimAPI_MakePrism(groove2_f.Face(), gp_Vec(self.flange_thickness, 0., 0.))
        groove = BRepAlgoAPI_Fuse(BRepAlgoAPI_Fuse(bend_arc.Shape(), groove1.Shape()).Shape(), groove2.Shape())

        return groove

    def feature_local(self):
        cut_feature = self.single_flange(self.groove_position)
        p = self.groove_position
        for i in range(self.groove_num):
            p_increment = p + (self.groove_w_in_bend + 2.0) * i
            single = self.single_flange(p_increment)
            cut_feature = BRepAlgoAPI_Fuse(cut_feature.Shape(), single.Shape())

        return cut_feature.Shape()

    def bend_part(self):
        inter_radius = self.bend5_radius - self.flange_thickness
        y1 = self.flange_width / 2 - self.bend5_width / 2
        z1 = self.bend_radius + self.bend_height - self.bend5_radius
        c1 = gp_Pnt(self.bend5_radius - self.bend_radius, y1, z1)  # 
        circle1 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 1., 0.)), self.bend5_radius)  # 
        circle2 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 1., 0.)), inter_radius)  # 
        circle_arc1 = GC_MakeArcOfCircle(circle1, radians(270), radians(270) + self.bend5_angle, True)
        circle_arc2 = GC_MakeArcOfCircle(circle2, radians(270), radians(270) + self.bend5_angle, True)
        circle_arc_e1 = BRepBuilderAPI_MakeEdge(circle_arc1.Value())  # 
        circle_arc_e2 = BRepBuilderAPI_MakeEdge(circle_arc2.Value())  # 
        dx1 = self.bend5_radius - self.bend5_radius * cos(self.bend5_angle)
        dx2 = self.bend5_radius - inter_radius * cos(self.bend5_angle)  # y
        dz1 = self.bend5_radius * sin(self.bend5_angle)
        dz2 = inter_radius * sin(self.bend5_angle)  # z?
        p1 = gp_Pnt(dx1 - self.bend_radius, y1, z1 + dz1)
        p2 = gp_Pnt(dx2 - self.bend_radius, y1, z1 + dz2)
        p3 = gp_Pnt(-self.bend_radius, y1, z1)
        p4 = gp_Pnt(self.flange_thickness - self.bend_radius, y1, z1)
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value())
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p4).Value())  # 
        circle_arc_w1 = BRepBuilderAPI_MakeWire(circle_arc_e1.Edge(), e1.Edge(), circle_arc_e2.Edge(), e2.Edge())
        circle_arc_f1 = BRepBuilderAPI_MakeFace(circle_arc_w1.Wire())  # 
        arc = BRepPrimAPI_MakePrism(circle_arc_f1.Face(), gp_Vec(0., self.bend5_width, 0.))  # ?
        bend_arc = BRepAlgoAPI_Cut(arc.Shape(), self.feature_local())

        return bend_arc.Shape()


class ProfiledArray(object):  # ?
    def __init__(self, flange_length, flange_width, flange_thickness,
                 bend_radius, bend_height, array_position,array_w_in_bend, array_l_in_bend, array_l_in_flange, array_num):

        self.flange_length = float(flange_length)  # 
        self.flange_width = float(flange_width)  # 
        self.flange_thickness = float(flange_thickness)  # ?
        self.bend_radius = float(bend_radius)  # ?
        self.bend_height = float(bend_height)  # ?
        self.array_position = float(array_position)  # ?
        self.array_w_in_bend = float(array_w_in_bend)  # 
        self.array_l_in_bend = float(array_l_in_bend)  # 
        self.array_l_in_flange = float(array_l_in_flange)  # ?
        self.array_num = int(array_num)  # ?

    def single_flange(self, position):
        inter_radius = self.bend_radius - self.flange_thickness
        circle1 = gp_Circ(gp_Ax2(gp_Pnt(0., position, self.bend_radius), gp_Dir(0., 1., 0.)), self.bend_radius)  # 
        circle2 = gp_Circ(gp_Ax2(gp_Pnt(0., position, self.bend_radius), gp_Dir(0., 1., 0.)), inter_radius)  # 
        circle_arc1 = GC_MakeArcOfCircle(circle1, radians(180), radians(270), True)  # ?
        circle_arc2 = GC_MakeArcOfCircle(circle2, radians(180), radians(270), True)  # ?
        circle_arc_e1 = BRepBuilderAPI_MakeEdge(circle_arc1.Value())  # 
        circle_arc_e2 = BRepBuilderAPI_MakeEdge(circle_arc2.Value())  # 
        p1 = gp_Pnt(-self.bend_radius, position, self.bend_radius)
        p2 = gp_Pnt(-inter_radius, position, self.bend_radius)
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value())
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(0., position, 0.),
                                                    gp_Pnt(0., position, self.flange_thickness)).Value())
        circle_arc_w1 = BRepBuilderAPI_MakeWire(circle_arc_e1.Edge(), e1.Edge(), circle_arc_e2.Edge(), e2.Edge())
        circle_arc_f1 = BRepBuilderAPI_MakeFace(circle_arc_w1.Wire())  # 
        bend_arc = BRepPrimAPI_MakePrism(circle_arc_f1.Face(), gp_Vec(0., self.array_w_in_bend, 0.))  # ?

        p3 = gp_Pnt(-self.bend_radius, position + self.array_w_in_bend, self.bend_radius)
        p4 = gp_Pnt(-self.bend_radius, position, self.bend_radius + self.array_l_in_bend)
        p5 = gp_Pnt(-self.bend_radius, position + self.array_w_in_bend, self.bend_radius + self.array_l_in_bend)
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p3).Value()).Edge()
        e4 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p4).Value()).Edge()
        e5 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p5).Value()).Edge()
        e6 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p4, p5).Value()).Edge()
        array1_f = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(e3, e4, e5, e6).Wire())  # ?
        array1 = BRepPrimAPI_MakePrism(array1_f.Face(), gp_Vec(self.flange_thickness, 0., 0.))  # 

        p6 = gp_Pnt(0., position + self.array_w_in_bend, 0.)
        p7 = gp_Pnt(self.array_l_in_flange, position, 0.)
        p8 = gp_Pnt(self.array_l_in_flange, position + self.array_w_in_bend, 0.)
        e7 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(0., position, 0.), p6).Value()).Edge()
        e8 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(0., position, 0.), p7).Value()).Edge()
        e9 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p6, p8).Value()).Edge()
        e10 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p7, p8).Value()).Edge()
        array2_f = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(e7, e8, e9, e10).Wire())
        array2 = BRepPrimAPI_MakePrism(array2_f.Face(), gp_Vec(0., 0., self.flange_thickness))
        array = BRepAlgoAPI_Fuse(BRepAlgoAPI_Fuse(bend_arc.Shape(), array1.Shape()).Shape(), array2.Shape())

        return array

    def feature_local(self):
        cut_feature = self.single_flange(self.array_position)
        p = self.array_position
        for i in range(self.array_num):
            p_increment = p + (self.array_w_in_bend + 5.0) * i
            single = self.single_flange(p_increment)
            cut_feature = BRepAlgoAPI_Fuse(cut_feature.Shape(), single.Shape())

        return cut_feature.Shape()

    def bend_part(self):
        c1 = gp_Pnt(0., 0., self.bend_radius)  # 
        circle1 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 1., 0.)), self.bend_radius)  # 
        circle2 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 1., 0.)), self.bend_radius - self.flange_thickness)  # 
        circle_arc1 = GC_MakeArcOfCircle(circle1, radians(180), radians(270), True)  # ?
        circle_arc2 = GC_MakeArcOfCircle(circle2, radians(180), radians(270), True)  # ?
        circle_arc_e1 = BRepBuilderAPI_MakeEdge(circle_arc1.Value())  # 
        circle_arc_e2 = BRepBuilderAPI_MakeEdge(circle_arc2.Value())  # 
        p1 = gp_Pnt(-self.bend_radius, 0., self.bend_radius)
        p2 = gp_Pnt(self.flange_thickness - self.bend_radius, 0., self.bend_radius)
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value())
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(0., 0., 0.), gp_Pnt(0., 0., self.flange_thickness)).Value())
        circle_arc_w1 = BRepBuilderAPI_MakeWire(circle_arc_e1.Edge(), e1.Edge(), circle_arc_e2.Edge(), e2.Edge())
        circle_arc_f1 = BRepBuilderAPI_MakeFace(circle_arc_w1.Wire())  # 
        arc = BRepPrimAPI_MakePrism(circle_arc_f1.Face(), gp_Vec(0., self.flange_width, 0.))  # ?
        bend_arc = BRepAlgoAPI_Cut(arc.Shape(), self.feature_local())

        return bend_arc.Shape()


class Bend(object):  # 
    def __init__(self, flange_length, flange_width, flange_thickness, bend4_radius, bend4_height,
                 bend4_width, bend5_radius, bend5_angle, bend5_length, segment_count=1):

        self.flange_length = float(flange_length)  # 
        self.flange_width = float(flange_width)  # 
        self.flange_thickness = float(flange_thickness)  # ?
        self.bend4_radius = float(bend4_radius)  # ?
        self.bend4_height = float(bend4_height)  # ?
        self.bend4_width = float(bend4_width)  # ?
        self.bend5_radius = float(bend5_radius)  # 
        self.bend5_angle = float(radians(bend5_angle))  # ?
        self.bend5_length = float(bend5_length)  # ?

        self.segment_count = max(1, int(segment_count))
        self.variant_id = f"bend_angle_{float(bend5_angle):.1f}_segments_{self.segment_count}"

    def _circle_point(self, center, radius, angle):
        return gp_Pnt(
            center.X() + radius * cos(angle),
            center.Y() + radius * sin(angle),
            center.Z(),
        )

    def _annular_arc_panel(self, center, radius, inner_radius, start_angle, end_angle, prism_vector):
        outer_circle = gp_Circ(gp_Ax2(center, gp_Dir(0., 0., 1.)), radius)
        inner_circle = gp_Circ(gp_Ax2(center, gp_Dir(0., 0., 1.)), inner_radius)
        outer_start = self._circle_point(center, radius, start_angle)
        outer_end = self._circle_point(center, radius, end_angle)
        inner_start = self._circle_point(center, inner_radius, start_angle)
        inner_end = self._circle_point(center, inner_radius, end_angle)
        outer_arc = BRepBuilderAPI_MakeEdge(
            GC_MakeArcOfCircle(outer_circle, start_angle, end_angle, True).Value()
        ).Edge()
        inner_arc = BRepBuilderAPI_MakeEdge(
            GC_MakeArcOfCircle(inner_circle, end_angle, start_angle, False).Value()
        ).Edge()
        end_edge = BRepBuilderAPI_MakeEdge(GC_MakeSegment(outer_end, inner_end).Value()).Edge()
        start_edge = BRepBuilderAPI_MakeEdge(GC_MakeSegment(inner_start, outer_start).Value()).Edge()
        wire = BRepBuilderAPI_MakeWire(outer_arc, end_edge, inner_arc, start_edge)
        face = BRepBuilderAPI_MakeFace(wire.Wire())
        return BRepPrimAPI_MakePrism(face.Face(), prism_vector).Shape()

    def _faceted_bend_panel(self, center, radius, inner_radius, start_angle, end_angle, prism_vector):
        outer_start = self._circle_point(center, radius, start_angle)
        outer_end = self._circle_point(center, radius, end_angle)
        inner_start = self._circle_point(center, inner_radius, start_angle)
        inner_end = self._circle_point(center, inner_radius, end_angle)
        return _make_polygon_prism(
            [outer_start, outer_end, inner_end, inner_start],
            prism_vector,
        )

    def _segmented_bend_part(self):
        inter_radius = self.bend5_radius - self.flange_thickness
        x = self.flange_length / 2 - self.bend4_width / 2
        y = self.flange_thickness
        z = self.flange_thickness - self.bend4_radius
        prism_vector = gp_Vec(0., 0., -self.bend4_height)
        panels = []
        left_center = gp_Pnt(x, y - self.bend5_radius, z)
        right_center = gp_Pnt(x + self.bend4_width, y - self.bend5_radius, z)
        for segment in range(self.segment_count):
            start_delta = self.bend5_angle * segment / self.segment_count
            end_delta = self.bend5_angle * (segment + 1) / self.segment_count
            panels.append(
                self._faceted_bend_panel(
                    left_center,
                    self.bend5_radius,
                    inter_radius,
                    radians(90) + start_delta,
                    radians(90) + end_delta,
                    prism_vector,
                )
            )
            panels.append(
                self._faceted_bend_panel(
                    right_center,
                    self.bend5_radius,
                    inter_radius,
                    radians(90) - end_delta,
                    radians(90) - start_delta,
                    prism_vector,
                )
            )
        return _fuse_shape_list(panels)

    def bend_part(self):
        if self.segment_count > 1:
            return self._segmented_bend_part()
        inter_radius = self.bend5_radius - self.flange_thickness
        x = self.flange_length / 2 - self.bend4_width / 2
        y = self.flange_thickness
        z = self.flange_thickness - self.bend4_radius
        c1 = gp_Pnt(x, y - self.bend5_radius, z)  # 
        circle1 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 0., 1.)), self.bend5_radius)  # 
        circle2 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 0., 1.)), inter_radius)  # 
        circle_arc1 = GC_MakeArcOfCircle(circle1, radians(90), radians(90) + self.bend5_angle, True)
        circle_arc2 = GC_MakeArcOfCircle(circle2, radians(90), radians(90) + self.bend5_angle, True)
        circle_arc_e1 = BRepBuilderAPI_MakeEdge(circle_arc1.Value()).Edge()  # 
        circle_arc_e2 = BRepBuilderAPI_MakeEdge(circle_arc2.Value()).Edge()  # 
        x1 = x - self.bend5_radius * sin(self.bend5_angle)
        x2 = x - inter_radius * sin(self.bend5_angle)  # x
        y1 = y - self.bend5_radius + self.bend5_radius * cos(self.bend5_angle)
        y2 = y - self.bend5_radius + inter_radius * cos(self.bend5_angle)  # y
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(x1, y1, z), gp_Pnt(x2, y2, z)).Value()).Edge()
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(x, y, z), gp_Pnt(x, 0., z)).Value()).Edge()  # 
        circle_arc_w1 = BRepBuilderAPI_MakeWire(circle_arc_e1, e1, circle_arc_e2, e2)
        circle_arc_f1 = BRepBuilderAPI_MakeFace(circle_arc_w1.Wire())  # 
        arc1 = BRepPrimAPI_MakePrism(circle_arc_f1.Face(), gp_Vec(0., 0., -self.bend4_height))  # ?

        c2 = gp_Pnt(x + self.bend4_width, y - self.bend5_radius, z)  # 
        circle3 = gp_Circ(gp_Ax2(c2, gp_Dir(0., 0., 1.)), self.bend5_radius)  # 
        circle4 = gp_Circ(gp_Ax2(c2, gp_Dir(0., 0., 1.)), inter_radius)  # 
        circle_arc3 = GC_MakeArcOfCircle(circle3, radians(90) - self.bend5_angle, radians(90), True)
        circle_arc4 = GC_MakeArcOfCircle(circle4, radians(90) - self.bend5_angle, radians(90), True)
        circle_arc_e3 = BRepBuilderAPI_MakeEdge(circle_arc3.Value()).Edge()  # 
        circle_arc_e4 = BRepBuilderAPI_MakeEdge(circle_arc4.Value()).Edge()  # 
        x3 = x + self.bend4_width + self.bend5_radius * sin(self.bend5_angle)
        x4 = x + self.bend4_width + inter_radius * sin(self.bend5_angle)  # z?
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(x3, y1, z), gp_Pnt(x4, y2, z)).Value()).Edge()
        e4 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(x + self.bend4_width, y, z),
                                                    gp_Pnt(x + self.bend4_width, 0., z)).Value()).Edge()
        circle_arc_w2 = BRepBuilderAPI_MakeWire(circle_arc_e3, e3, circle_arc_e4, e4)
        circle_arc_f2 = BRepBuilderAPI_MakeFace(circle_arc_w2.Wire())  # 
        arc2 = BRepPrimAPI_MakePrism(circle_arc_f2.Face(), gp_Vec(0., 0., -self.bend4_height))  # ?
        bend_arc = BRepAlgoAPI_Fuse(arc1.Shape(), arc2.Shape())

        return bend_arc.Shape()

    def flange_part(self):
        inter_radius = self.bend5_radius - self.flange_thickness
        x = self.flange_length / 2 - self.bend4_width / 2
        z = self.flange_thickness - self.bend4_radius
        x1 = x - self.bend5_radius * sin(self.bend5_angle)
        x2 = x - inter_radius * sin(self.bend5_angle)  # x
        y1 = self.flange_thickness - self.bend5_radius + self.bend5_radius * cos(self.bend5_angle)
        y2 = self.flange_thickness - self.bend5_radius + inter_radius * cos(self.bend5_angle)  # y
        p1 = gp_Pnt(x1, y1, z - self.bend4_height)
        p2 = gp_Pnt(x2, y2, z - self.bend4_height)
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(x1, y1, z), gp_Pnt(x2, y2, z)).Value()).Edge()
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(x1, y1, z), p1).Value()).Edge()
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(x2, y2, z), p2).Value()).Edge()
        e4 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value()).Edge()
        edge_flange_f1 = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(e1, e2, e3, e4).Wire())  # ?
        n1 = gp_Vec(-self.bend5_length * cos(self.bend5_angle), -self.bend5_length * sin(self.bend5_angle), 0.)
        flange1 = BRepPrimAPI_MakePrism(edge_flange_f1.Face(), n1)  # 

        x3 = x + self.bend4_width + self.bend5_radius * sin(self.bend5_angle)
        x4 = x + self.bend4_width + inter_radius * sin(self.bend5_angle)  # z?
        p3 = gp_Pnt(x3, y1, z - self.bend4_height)
        p4 = gp_Pnt(x4, y2, z - self.bend4_height)
        e5 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(x3, y1, z), gp_Pnt(x4, y2, z)).Value()).Edge()
        e6 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(x3, y1, z), p3).Value()).Edge()
        e7 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(x4, y2, z), p4).Value()).Edge()
        e8 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p4).Value()).Edge()
        edge_flange_f2 = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(e5, e6, e7, e8).Wire())  # ?
        n2 = gp_Vec(self.bend5_length * cos(self.bend5_angle), -self.bend5_length * sin(self.bend5_angle), 0.)
        flange2 = BRepPrimAPI_MakePrism(edge_flange_f2.Face(), n2)  # 
        bend_flange = BRepAlgoAPI_Fuse(flange1.Shape(), flange2.Shape())  # ?

        return bend_flange.Shape()

    def feature_local(self):
        bend = BRepAlgoAPI_Fuse(self.bend_part(), self.flange_part())

        return bend.Shape()


class Roll (object):  # 
    def __init__(self, flange_length, flange_width, flange_thickness, bend1_radius,
                 bend1_height, bend2_radius,bend2_length, bend3_radius, bend3_height,
                 bend3_width, roll_angle, roll_radius, groove_length, groove_width):

        self.flange_length = float(flange_length)  # 
        self.flange_width = float(flange_width)  # 
        self.flange_thickness = float(flange_thickness)  # ?
        self.bend1_radius = float(bend1_radius)  # 
        self.bend1_height = float(bend1_height)  # 
        self.bend2_radius = float(bend2_radius)  # ?
        self.bend2_length = float(bend2_length)  # ?
        self.bend3_radius = float(bend3_radius)  # ?
        self.bend3_height = float(bend3_height)  # ?
        self.bend3_width = float(bend3_width)  # ?
        self.roll_angle = float(radians(roll_angle))  # 
        self.roll_radius = float(roll_radius)  # ?
        self.groove_length = float(groove_length)  # ?
        self.groove_width = float(groove_width)  # ?

    def roll_part(self):  # 
        x = self.flange_length + self.bend1_radius + self.bend2_radius - 2 * self.flange_thickness + self.bend2_length
        y = self.flange_width / 2 - self.bend3_width / 2
        z = self.bend1_radius + self.bend1_height + self.bend2_radius - self.flange_thickness + self.bend3_radius
        inter_radius = self.roll_radius - self.flange_thickness
        circle1 = gp_Circ(gp_Ax2(gp_Pnt(x + self.roll_radius, y, z), gp_Dir(0., 0., 1.)), self.roll_radius)  # 
        circle2 = gp_Circ(gp_Ax2(gp_Pnt(x + self.roll_radius, y, z), gp_Dir(0., 0., 1.)), inter_radius)  # 
        circle_arc1 = GC_MakeArcOfCircle(circle1, radians(180), radians(180) + self.roll_angle, True)
        circle_arc2 = GC_MakeArcOfCircle(circle2, radians(180), radians(180) + self.roll_angle, True)
        circle_arc_e1 = BRepBuilderAPI_MakeEdge(circle_arc1.Value())  # 
        circle_arc_e2 = BRepBuilderAPI_MakeEdge(circle_arc2.Value())  # 
        x1 = x + self.roll_radius - self.roll_radius * cos(self.roll_angle)
        x2 = x + self.roll_radius - inter_radius * cos(self.roll_angle)  # x
        y1 = y - self.roll_radius * sin(self.roll_angle)
        y2 = y - inter_radius * sin(self.roll_angle)  # z?
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(x1, y1, z), gp_Pnt(x2, y2, z)).Value())
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(x, y, z), gp_Pnt(x + self.flange_thickness, y, z)).Value())
        circle_arc_w1 = BRepBuilderAPI_MakeWire(circle_arc_e1.Edge(), e1.Edge(), circle_arc_e2.Edge(), e2.Edge())
        circle_arc_f1 = BRepBuilderAPI_MakeFace(circle_arc_w1.Wire())  # 
        roll1 = BRepPrimAPI_MakePrism(circle_arc_f1.Face(), gp_Vec(0., 0., self.bend3_height))  # 

        p = y + self.bend3_width
        circle3 = gp_Circ(gp_Ax2(gp_Pnt(x + self.roll_radius, p, z), gp_Dir(0., 0., 1.)), self.roll_radius)  # 
        circle4 = gp_Circ(gp_Ax2(gp_Pnt(x + self.roll_radius, p, z), gp_Dir(0., 0., 1.)), inter_radius)  # 
        circle_arc3 = GC_MakeArcOfCircle(circle3, radians(180) - self.roll_angle, radians(180), True)
        circle_arc4 = GC_MakeArcOfCircle(circle4, radians(180) - self.roll_angle, radians(180), True)
        circle_arc_e3 = BRepBuilderAPI_MakeEdge(circle_arc3.Value())  # 
        circle_arc_e4 = BRepBuilderAPI_MakeEdge(circle_arc4.Value())  # 
        x3 = x + self.roll_radius - self.roll_radius * cos(self.roll_angle)
        x4 = x + self.roll_radius - inter_radius * cos(self.roll_angle)  # x
        y3 = p + self.roll_radius * sin(self.roll_angle)
        y4 = p + inter_radius * sin(self.roll_angle)  # z?
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(x3, y3, z), gp_Pnt(x4, y4, z)).Value())
        e4 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(x, p, z), gp_Pnt(x + self.flange_thickness, p, z)).Value())
        circle_arc_w2 = BRepBuilderAPI_MakeWire(circle_arc_e3.Edge(), e3.Edge(), circle_arc_e4.Edge(), e4.Edge())
        circle_arc_f2 = BRepBuilderAPI_MakeFace(circle_arc_w2.Wire())  # 
        roll2 = BRepPrimAPI_MakePrism(circle_arc_f2.Face(), gp_Vec(0., 0., self.bend3_height))  # 
        roll = BRepAlgoAPI_Fuse(roll1.Shape(), roll2.Shape())

        return roll.Shape()

    def groove_part(self):  # ?
        x = self.flange_length + self.bend1_radius + self.bend2_radius - 2 * self.flange_thickness + self.bend2_length
        x = x + self.roll_radius
        y = self.flange_width / 2 - self.bend3_width / 2
        z = self.bend1_radius + self.bend1_height + self.bend2_radius - self.flange_thickness + self.bend3_radius
        z = z + self.bend3_height / 2
        p1 = gp_Pnt(x, y, z - self.groove_length / 2)
        p2 = gp_Pnt(x, y - self.roll_radius - 1.0, z - self.groove_length / 2)
        p3 = gp_Pnt(x - self.groove_width / 2, y - self.roll_radius - 1.0, z - self.groove_length / 2)
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value()).Edge()
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p2, p3).Value()).Edge()
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p1).Value()).Edge()
        f1 = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(e1, e2, e3).Wire())
        cone1 = BRepPrimAPI_MakeRevol(f1.Face(), gp_Ax1(p2, gp_Dir(0., 1., 0.)))
        p4 = gp_Pnt(x, y, z + self.groove_length / 2)
        p5 = gp_Pnt(x, y - self.roll_radius - 1.0, z + self.groove_length / 2)
        p6 = gp_Pnt(x - self.groove_width / 2, y - self.roll_radius - 1.0, z + self.groove_length / 2)
        e4 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p4, p5).Value()).Edge()
        e5 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p5, p6).Value()).Edge()
        e6 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p6, p4).Value()).Edge()
        f2 = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(e4, e5, e6).Wire())
        cone2 = BRepPrimAPI_MakeRevol(f2.Face(), gp_Ax1(p5, gp_Dir(0., 1., 0.)))
        p7 = gp_Pnt(x + self.groove_width / 2, y - self.roll_radius - 1.0, z - self.groove_length / 2)
        e7 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p3).Value()).Edge()
        e8 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p7).Value()).Edge()
        e9 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p7, p1).Value()).Edge()
        f3 = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(e7, e8, e9).Wire())
        column1 = BRepPrimAPI_MakePrism(f3.Face(), gp_Vec(0., 0., self.groove_length))

        p = y + self.bend3_width
        p8 = gp_Pnt(x, p, z - self.groove_length / 2)
        p9 = gp_Pnt(x, p + self.roll_radius + 1.0, z - self.groove_length / 2)
        p10 = gp_Pnt(x - self.groove_width / 2, p + self.roll_radius + 1.0, z - self.groove_length / 2)
        e10 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p8, p9).Value()).Edge()
        e11 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p9, p10).Value()).Edge()
        e12 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p10, p8).Value()).Edge()
        f4 = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(e10, e11, e12).Wire())
        cone3 = BRepPrimAPI_MakeRevol(f4.Face(), gp_Ax1(p9, gp_Dir(0., -1., 0.)))
        p11 = gp_Pnt(x, p, z + self.groove_length / 2)
        p12 = gp_Pnt(x, p + self.roll_radius + 1.0, z + self.groove_length / 2)
        p13 = gp_Pnt(x - self.groove_width / 2, p + self.roll_radius + 1.0, z + self.groove_length / 2)
        e13 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p11, p12).Value()).Edge()
        e14 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p12, p13).Value()).Edge()
        e15 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p13, p11).Value()).Edge()
        f5 = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(e13, e14, e15).Wire())
        cone4 = BRepPrimAPI_MakeRevol(f5.Face(), gp_Ax1(p5, gp_Dir(0., -1., 0.)))
        p14 = gp_Pnt(x + self.groove_width / 2, p + self.roll_radius + 1.0, z - self.groove_length / 2)
        e16 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p8, p10).Value()).Edge()
        e17 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p10, p14).Value()).Edge()
        e18 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p14, p8).Value()).Edge()
        f6 = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(e16, e17, e18).Wire())
        column2 = BRepPrimAPI_MakePrism(f6.Face(), gp_Vec(0., 0., self.groove_length))
        cut1 = BRepAlgoAPI_Fuse(BRepAlgoAPI_Fuse(cone1.Shape(), cone2.Shape()).Shape(), column1.Shape())
        cut2 = BRepAlgoAPI_Fuse(BRepAlgoAPI_Fuse(cone3.Shape(), cone4.Shape()).Shape(), column2.Shape())
        groove = BRepAlgoAPI_Common(BRepAlgoAPI_Fuse(cut1.Shape(), cut2.Shape()).Shape(), self.roll_part())

        return groove.Shape()

    def feature_local(self):  # ?
        feature_local = BRepAlgoAPI_Cut(self.roll_part(), self.groove_part())

        return feature_local.Shape()


class EarPlate(object):  # ?
    def __init__(self, flange_length, flange_width, flange_thickness, ear_length, ear_width, ear_position, ear_radius):

        self.flange_length = float(flange_length)  # 
        self.flange_width = float(flange_width)  # 
        self.flange_thickness = float(flange_thickness)  # ?
        self.ear_length = float(ear_length)  # ?
        self.ear_width = float(ear_width)  # ?
        self.ear_position = float(ear_position)  # 
        self.ear_radius = float(ear_radius)  # 

    def hole_part(self):
        external_radius = self.ear_width / 2  # 
        c1 = gp_Pnt(self.ear_position + external_radius, self.flange_width + self.ear_length, 0.)  # 
        circle_arc1 = GC_MakeCircle(gp_Circ(gp_Ax2(c1, gp_Dir(0., 0., 1.)), self.ear_radius))
        circle_arc1_e = BRepBuilderAPI_MakeEdge(circle_arc1.Value())
        circle_arc1_w = BRepBuilderAPI_MakeWire(circle_arc1_e.Edge())
        circle_arc1_f = BRepBuilderAPI_MakeFace(circle_arc1_w.Wire())
        hole1 = BRepPrimAPI_MakePrism(circle_arc1_f.Face(), gp_Vec(0., 0., self.flange_thickness))  # 

        c2 = gp_Pnt(self.flange_length - self.ear_position - external_radius, self.flange_width + self.ear_length, 0.)
        circle_arc2 = GC_MakeCircle(gp_Circ(gp_Ax2(c2, gp_Dir(0., 0., 1.)), self.ear_radius))
        circle_arc2_e = BRepBuilderAPI_MakeEdge(circle_arc2.Value())
        circle_arc2_w = BRepBuilderAPI_MakeWire(circle_arc2_e.Edge())
        circle_arc2_f = BRepBuilderAPI_MakeFace(circle_arc2_w.Wire())
        hole2 = BRepPrimAPI_MakePrism(circle_arc2_f.Face(), gp_Vec(0., 0., self.flange_thickness))  # 
        ear_hole = BRepAlgoAPI_Fuse(hole1.Shape(), hole2.Shape())

        return ear_hole.Shape()

    def feature_local(self):  # 
        external_radius = self.ear_width / 2  # 
        p1 = gp_Pnt(self.ear_position, self.flange_width, 0.)
        p2 = gp_Pnt(self.ear_position + self.ear_width, self.flange_width, 0.)
        p3 = gp_Pnt(self.ear_position + self.ear_width, self.flange_width + self.ear_length, 0.)
        p4 = gp_Pnt(self.ear_position, self.flange_width + self.ear_length, 0.)  # ?
        c1 = gp_Pnt(self.ear_position + external_radius, self.flange_width + self.ear_length, 0.)  # 
        circle1 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 0., 1.)), external_radius)  # 
        circle_arc1 = GC_MakeArcOfCircle(circle1, radians(0), radians(180), True)  # ?
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value()).Edge()
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p2, p3).Value()).Edge()
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p4).Value()).Edge()
        circle_arc1_e = BRepBuilderAPI_MakeEdge(circle_arc1.Value()).Edge()  # 
        w1 = BRepBuilderAPI_MakeWire(e1, e2, e3, circle_arc1_e)  # 
        f1 = BRepBuilderAPI_MakeFace(w1.Wire())  # 
        ear_flange1 = BRepPrimAPI_MakePrism(f1.Face(), gp_Vec(0., 0., self.flange_thickness))  # 

        p5 = gp_Pnt(self.flange_length - self.ear_position, self.flange_width, 0.)
        p6 = gp_Pnt(self.flange_length - self.ear_position - self.ear_width, self.flange_width, 0.)
        p7 = gp_Pnt(self.flange_length - self.ear_position - self.ear_width, self.flange_width + self.ear_length, 0.)
        p8 = gp_Pnt(self.flange_length - self.ear_position, self.flange_width + self.ear_length, 0.)  # ?
        c2 = gp_Pnt(self.flange_length - self.ear_position - external_radius, self.flange_width + self.ear_length, 0.)
        circle2 = gp_Circ(gp_Ax2(c2, gp_Dir(0., 0., 1.)), external_radius)  # 
        circle_arc2 = GC_MakeArcOfCircle(circle2, radians(0), radians(180), True)  # ?
        e4 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p5, p6).Value()).Edge()
        e5 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p6, p7).Value()).Edge()
        e6 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p5, p8).Value()).Edge()
        circle_arc2_e = BRepBuilderAPI_MakeEdge(circle_arc2.Value()).Edge()  # 
        w2 = BRepBuilderAPI_MakeWire(e4, e5, e6, circle_arc2_e)  # 
        f2 = BRepBuilderAPI_MakeFace(w2.Wire())  # 
        ear_flange2 = BRepPrimAPI_MakePrism(f2.Face(), gp_Vec(0., 0., self.flange_thickness))  # 
        ear_flange = BRepAlgoAPI_Fuse(ear_flange1.Shape(), ear_flange2.Shape())
        ear_plate = BRepAlgoAPI_Cut(ear_flange.Shape(), self.hole_part())  # ?

        return ear_plate.Shape()


class VariableEarPlate(EarPlate):
    def __init__(self, flange_length, flange_width, flange_thickness, ear_length, ear_width, ear_position, ear_radius,
                 per_side_hole_count=None):
        super().__init__(flange_length, flange_width, flange_thickness, ear_length, ear_width, ear_position, ear_radius)
        self.per_side_hole_count = int(per_side_hole_count if per_side_hole_count is not None else random.randint(1, 3))
        self.ear_hole_specs = self._sample_ear_hole_specs()
        self.ear_hole_count = sum(len(values) for values in self.ear_hole_specs.values())
        self.variant_id = f"ear_plate_holes_{self.ear_hole_count}"

    def _sample_side_holes(self, side):
        external_radius = self.ear_width / 2.0
        if side == "left":
            x_center = self.ear_position + external_radius
        else:
            x_center = self.flange_length - self.ear_position - external_radius
        specs = []
        attempts = 0
        while len(specs) < self.per_side_hole_count and attempts < self.per_side_hole_count * 80:
            attempts += 1
            radius = self.ear_radius * random.uniform(0.38, 0.92)
            x = x_center + random.uniform(-external_radius * 0.34, external_radius * 0.34)
            y_low = self.flange_width + max(radius * 1.8, self.ear_length * 0.22)
            y_high = self.flange_width + self.ear_length + external_radius - radius * 1.6
            if y_low >= y_high:
                y = self.flange_width + self.ear_length
            else:
                y = random.uniform(y_low, y_high)
            if abs(x - x_center) + radius > external_radius * 0.92:
                continue
            if all(((x - ox) ** 2 + (y - oy) ** 2) ** 0.5 >= (radius + old_radius) * 2.25
                   for ox, oy, old_radius in specs):
                specs.append((x, y, radius))
        return specs or [(x_center, self.flange_width + self.ear_length, self.ear_radius)]

    def _sample_ear_hole_specs(self):
        return {
            "left": self._sample_side_holes("left"),
            "right": self._sample_side_holes("right"),
        }

    def hole_part(self):
        tools = []
        for side_specs in self.ear_hole_specs.values():
            for cx, cy, radius in side_specs:
                tools.append(_circle_prism(gp_Pnt(cx, cy, 0.0), gp_Dir(0.0, 0.0, 1.0), radius,
                                           gp_Vec(0.0, 0.0, self.flange_thickness)))
        return _fuse_shape_list(tools)

class feature_grouper(object):
    def __init__(self, flange_length, flange_width, flange_thickness, bend_radius, bend_height, bend1_radius,
                 bend1_height, bend2_radius, bend2_length, bend3_radius, bend3_height, bend3_width, bend4_radius,
                 bend4_height, bend4_width, bend5_radius, bend5_length, bend5_width, difficulty="standard"):

        self.flange_length = float(flange_length)  # 
        self.flange_width = float(flange_width)  # 
        self.flange_thickness = float(flange_thickness)  # ?
        self.bend_radius = float(bend_radius)  # ?
        self.bend_height = float(bend_height)  # ?
        self.bend1_radius = float(bend1_radius)  # 
        self.bend1_height = float(bend1_height)  # 
        self.bend2_radius = float(bend2_radius)  # ?
        self.bend2_length = float(bend2_length)  # ?
        self.bend3_radius = float(bend3_radius)  # ?
        self.bend3_height = float(bend3_height)  # ?
        self.bend3_width = float(bend3_width)  # ?
        self.bend4_radius = float(bend4_radius)  # ?
        self.bend4_height = float(bend4_height)  # ?
        self.bend4_width = float(bend4_width)  # ?
        self.bend5_radius = float(bend5_radius)  # ?
        self.bend5_length = float(bend5_length)  # ?
        self.bend5_width = float(bend5_width)  # ?
        self.difficulty = str(difficulty or "standard").lower()

    def group_features(self):
        if self.difficulty == "hard":
            return self._group_features_randomized_legacy()

        def scaled(value, factor):
            return float(value) * factor

        base_sheet = BaseSheet(
            self.flange_length, self.flange_width, self.flange_thickness, self.bend_radius,
            self.bend_height, self.bend1_radius, self.bend1_height, self.bend2_radius,
            self.bend2_length, self.bend3_radius, self.bend3_height, self.bend3_width, 7, 1.8,
            self.bend4_radius, self.bend4_height, self.bend4_width, 6.3, 2, self.bend5_radius,
            self.bend5_length, self.bend5_width, 5.2, 1.5,
        )
        flang_hole1 = FlangHole(self.flange_length, self.flange_width, self.flange_thickness,
                                self.bend4_radius, self.bend4_height, 4, 5.5, 1)
        flang_hole2 = FlangHole(self.flange_length, self.flange_width, self.flange_thickness,
                                self.bend4_radius, self.bend4_height, 5, 4.5, 1.1)
        swelling1 = Swelling(self.flange_length, self.flange_width, self.flange_thickness, self.bend1_radius,
                             self.bend1_height, self.bend2_radius, self.bend2_length, self.bend3_radius,
                             self.bend3_height, self.bend3_width, 5, 6, 1.5)
        swelling2 = Swelling(self.flange_length, self.flange_width, self.flange_thickness, self.bend1_radius,
                             self.bend1_height, self.bend2_radius, self.bend2_length, self.bend3_radius,
                             self.bend3_height, self.bend3_width, 4, 5, 1.4)
        bend_groove1 = BendGroove(self.flange_length, self.flange_width, self.flange_thickness, self.bend_radius,
                                  self.bend_height, 90, 3, 20, 28, 6, 1.5)
        bend_groove2 = BendGroove(self.flange_length, self.flange_width, self.flange_thickness, self.bend_radius,
                                  self.bend_height, 60, 4, 17, 30.5, 7, 1.4)
        rib1 = Rib(self.flange_length, self.flange_width, self.flange_thickness, self.bend1_radius,
                   self.bend1_height, self.bend2_radius, self.bend2_length, self.bend3_radius,
                   self.bend3_height, self.bend3_width, 7, 3)
        rib2 = Rib(self.flange_length, self.flange_width, self.flange_thickness, self.bend1_radius,
                   self.bend1_height, self.bend2_radius, self.bend2_length, self.bend3_radius,
                   self.bend3_height, self.bend3_width, 6, 4)
        rip1 = VariableRip(
            self.flange_length,
            self.flange_width,
            self.flange_thickness,
            11.7,
            8.4,
            profile_kind=random.choice(["rect", "trapezoid", "profiled"]),
        )
        rip2 = VariableRip(
            self.flange_length,
            self.flange_width,
            self.flange_thickness,
            14.3,
            6.2,
            profile_kind=random.choice(["rect", "trapezoid", "profiled"]),
        )
        common_hole1 = CommonHole(self.flange_length, self.flange_width, self.flange_thickness,
                                  self.bend4_radius, self.bend4_height, self.bend4_width, 4, 2)
        common_hole2 = CommonHole(self.flange_length, self.flange_width, self.flange_thickness,
                                  self.bend4_radius, self.bend4_height, self.bend4_width, 6, 2.5)

        groove1_scale = sample_safe_shrink_factor()
        groove2_scale = sample_safe_shrink_factor()
        common_groove1 = CommonGroove(self.flange_length, self.flange_width, self.flange_thickness, 27, 45,
                                      scaled(9, groove1_scale), scaled(6, groove1_scale))
        common_groove2 = CommonGroove(self.flange_length, self.flange_width, self.flange_thickness, 25, 60,
                                      scaled(8, groove2_scale), scaled(5, groove2_scale))

        vent1_scale = sample_safe_shrink_factor()
        vent2_scale = sample_safe_shrink_factor()
        vent1 = VariableVent(
            self.flange_length,
            self.flange_width,
            self.flange_thickness,
            25,
            45,
            scaled(1.1, vent1_scale),
            scaled(2, vent1_scale),
            tuple(scaled(value, vent1_scale) for value in (1, 1.5, 2)),
            sector_count=random.choice([3, 4, 5, 6, 7, 8]),
            ring_count=random.randint(3, 5),
            cluster_count=1,
        )
        vent2 = VariableVent(
            self.flange_length,
            self.flange_width,
            self.flange_thickness,
            20,
            38,
            scaled(0.8, vent2_scale),
            scaled(2.3, vent2_scale),
            tuple(scaled(value, vent2_scale) for value in (0.8, 1, 1, 1.2)),
            sector_count=random.choice([3, 4, 5, 6, 7, 8]),
            ring_count=random.randint(3, 5),
            cluster_count=1,
        )

        array1_scale = sample_safe_shrink_factor()
        array2_scale = sample_safe_shrink_factor()
        array1 = ProfiledHoleArray(
            self.flange_length,
            self.flange_width,
            self.flange_thickness,
            scaled(7.6, array1_scale),
            scaled(1.5, array1_scale),
            38,
            30,
            scaled(1.2, array1_scale),
            (1, 10),
            profile_kind=random.choice(["mixed", "arc_mixed", "spline_mixed", "curved_irregular"]),
        )
        array2 = ProfiledHoleArray(
            self.flange_length,
            self.flange_width,
            self.flange_thickness,
            scaled(7, array2_scale),
            scaled(1, array2_scale),
            9.5,
            60,
            scaled(1, array2_scale),
            (4, 2),
            profile_kind=random.choice(["mixed", "concave_star", "arc_mixed", "spline_mixed"]),
        )
        profiled_groove1 = ProfiledGroove(self.flange_length, self.flange_width, self.flange_thickness,
                                          self.bend_radius, self.bend_height, self.bend5_radius, self.bend5_width,
                                          33, 4, 5, 4, 4)
        profiled_groove2 = ProfiledGroove(self.flange_length, self.flange_width, self.flange_thickness,
                                          self.bend_radius, self.bend_height, self.bend5_radius, self.bend5_width,
                                          39, 3, 6, 6, 3)
        profiled_array1 = ProfiledArray(self.flange_length, self.flange_width, self.flange_thickness,
                                        self.bend_radius, self.bend_height, 32, 2, 2.8, 2.5, 5)
        profiled_array2 = ProfiledArray(self.flange_length, self.flange_width, self.flange_thickness,
                                        self.bend_radius, self.bend_height, 27, 5.2, 1.6, 2.3, 4)
        bend1 = Bend(self.flange_length, self.flange_width, self.flange_thickness, self.bend4_radius,
                     self.bend4_height, self.bend4_width, 2, 60, 10)
        bend2 = Bend(self.flange_length, self.flange_width, self.flange_thickness, self.bend4_radius,
                     self.bend4_height, self.bend4_width, 1.5, 180, 11)
        roll1 = Roll(self.flange_length, self.flange_width, self.flange_thickness, self.bend1_radius,
                     self.bend1_height, self.bend2_radius, self.bend2_length, self.bend3_radius,
                     self.bend3_height, self.bend3_width, 300, 7.5, 6, 4)
        roll2 = Roll(self.flange_length, self.flange_width, self.flange_thickness, self.bend1_radius,
                     self.bend1_height, self.bend2_radius, self.bend2_length, self.bend3_radius,
                     self.bend3_height, self.bend3_width, 270, 9, 6.5, 5)
        ear_plate1 = EarPlate(self.flange_length, self.flange_width, self.flange_thickness, 8, 6, 5, 2)
        ear_plate2 = EarPlate(self.flange_length, self.flange_width, self.flange_thickness, 10, 8, 4, 3)

        return (
            base_sheet, flang_hole1, flang_hole2, swelling1, swelling2, bend_groove1,
            bend_groove2, rib1, rib2, rip1, rip2, common_hole1, common_hole2, common_groove1,
            common_groove2, vent1, vent2, array1, array2, profiled_groove1, profiled_groove2,
            profiled_array1, profiled_array2, bend1, bend2, roll1, roll2, ear_plate1, ear_plate2,
        )

    def _group_features_randomized_legacy(self):  # Deprecated broad dimensional randomization.
        # 
        groove1_length = sample_design_range(6.0, 7.0)  #7
        groove1_width = sample_design_range(1.6, 1.8)  # 1.8
        groove2_length = sample_design_range(5.0, 6.3)  # 6.3
        groove2_width = sample_design_range(1.9, 2.0)  # 2
        groove3_length = sample_design_range(4.0, 5.2)  # 5.2
        groove3_width = sample_design_range(1.3, 1.5)  # 1.5
        base_sheet = BaseSheet(self.flange_length, self.flange_width, self.flange_thickness, self.bend_radius,
                               self.bend_height, self.bend1_radius, self.bend1_height, self.bend2_radius,
                               self.bend2_length, self.bend3_radius, self.bend3_height, self.bend3_width, groove1_length, groove1_width,
                               self.bend4_radius, self.bend4_height, self.bend4_width, groove2_length, groove2_width, self.bend5_radius,
                               self.bend5_length, self.bend5_width, groove3_length, groove3_width)

        # ?
        hole_radius = sample_design_range(3.8, 4.0)  # 4    # ?
        hole_depth  = sample_design_range(5.2, 5.5)  # 5.5  #
        round_radius= sample_design_range(0.9, 1.0)  # 1    #
        flang_hole1 = OffsetFlangHole(
            self.flange_length, self.flange_width, self.flange_thickness,
            self.bend4_radius, self.bend4_height, hole_radius, hole_depth, round_radius,
            hole_x_offset=random.uniform(-self.bend4_width * 0.16, self.bend4_width * 0.16),
            hole_z_offset=random.uniform(-self.bend4_height * 0.12, self.bend4_height * 0.12),
        )

        # ?
        hole_radius = sample_design_range(4.0, 5.0)  # 5    # ?
        hole_depth  = sample_design_range(4.0, 4.5)  # 4.5  #
        round_radius= sample_design_range(1.0, 1.1)  # 1.1  #
        flang_hole2 = OffsetFlangHole(
            self.flange_length, self.flange_width, self.flange_thickness,
            self.bend4_radius, self.bend4_height, hole_radius, hole_depth, round_radius,
            hole_x_offset=random.uniform(-self.bend4_width * 0.22, self.bend4_width * 0.22),
            hole_z_offset=random.uniform(-self.bend4_height * 0.16, self.bend4_height * 0.16),
        )

        # 1
        swelling_radius = sample_design_range(4.6, 5.0)  # 5    #
        swelling_height = sample_design_range(5.8, 6.0)  # 6    #
        round_radius    = sample_design_range(1.4, 1.5)  # 1.5  #
        swelling1 = Swelling(self.flange_length, self.flange_width, self.flange_thickness, self.bend1_radius,
                             self.bend1_height, self.bend2_radius, self.bend2_length, self.bend3_radius,
                             self.bend3_height, self.bend3_width, swelling_radius, swelling_height, round_radius)

        # 2
        swelling_radius = sample_design_range(3.6, 4.0)  # 4    #
        swelling_height = sample_design_range(4.8, 5.0)  # 5    #
        round_radius    = sample_design_range(1.3, 1.4)  # 1.4  #
        swelling2 = Swelling(self.flange_length, self.flange_width, self.flange_thickness, self.bend1_radius,
                             self.bend1_height, self.bend2_radius, self.bend2_length, self.bend3_radius,
                             self.bend3_height, self.bend3_width, swelling_radius, swelling_height, round_radius)

        # ?
        bend1_angle = 90                           # 90    #
        bend1_radius = sample_design_range(2.6, 3.0)    # 3     # ?
        bend1_height = sample_design_range(19.0, 20.0)  # 20    # ?
        bend1_width = sample_design_range(26.0, 28.0)   # 28    #
        groove_length = sample_design_range(5.0, 6.0)   # 6     #
        groove_width = sample_design_range(1.3, 1.5)    # 1.5   #
        bend_groove1 = BendGroove(self.flange_length, self.flange_width, self.flange_thickness, self.bend_radius,
                                  self.bend_height, bend1_angle, bend1_radius, bend1_height, bend1_width, groove_length, groove_width)
        # ?
        bend1_angle = 60                           # 60    #
        bend1_radius = sample_design_range(3.5, 4.0)    # 4     # ?
        bend1_height = sample_design_range(16.0, 17.0)  # 17    # ?
        bend1_width = sample_design_range(30.0, 30.5)   # 30.5    #
        groove_length = sample_design_range(6.0, 7.0)   # 7     #
        groove_width = sample_design_range(1.3, 1.4)    # 1.4   #
        bend_groove2 = BendGroove(self.flange_length, self.flange_width, self.flange_thickness, self.bend_radius,
                                  self.bend_height, bend1_angle, bend1_radius, bend1_height, bend1_width, groove_length, groove_width)

        # 1
        rib_length = sample_design_range(6.6, 7.0)  # 7  # ?
        rib_width  = sample_design_range(2.6, 3.0)  # 3  #
        rib1 = VariableRib(
            self.flange_length, self.flange_width, self.flange_thickness, self.bend1_radius, self.bend1_height,
            self.bend2_radius, self.bend2_length, self.bend3_radius, self.bend3_height, self.bend3_width,
            rib_length, rib_width, rib_count=random.randint(1, 4),
        )

        # 2
        rib_length = sample_design_range(5.2, 6.0)  # 6  # ?
        rib_width  = sample_design_range(3.5, 4.0)  # 4  #
        rib2 = VariableRib(
            self.flange_length, self.flange_width, self.flange_thickness, self.bend1_radius, self.bend1_height,
            self.bend2_radius, self.bend2_length, self.bend3_radius, self.bend3_height, self.bend3_width,
            rib_length, rib_width, rib_count=random.randint(1, 5),
        )

        # 1
        rip_width = sample_design_range(11.0, 11.7)   # 11.7 # ?
        rip_depth  = sample_design_range(8.0, 8.4)  # 8.4  # ?
        rip1 = VariableRip(self.flange_length, self.flange_width, self.flange_thickness, rip_width, rip_depth)

        # 2
        rip_width = sample_design_range(14.0, 14.3)   # 14.3 # ?
        rip_depth  = sample_design_range(6.0, 6.2)  # 6.2  # ?
        rip2 = VariableRip(self.flange_length, self.flange_width, self.flange_thickness, rip_width, rip_depth)

        # 1
        hole_spacing = sample_design_range(3.0, 4.0)        # 4 #
        small_hole_radius  = sample_design_range(1.6, 2.0)  # 2  #
        common_hole1 = MultiPlateCommonHole(
            self.flange_length,
            self.flange_width,
            self.flange_thickness,
            self.bend4_radius,
            self.bend4_height,
            self.bend4_width,
            hole_spacing,
            small_hole_radius,
            hole_count=random.randint(2, 6),
            plate_modes=random.choice([["base"], ["side_y"], ["base", "side_y"]]),
        )
        # 2
        hole_spacing = sample_design_range(5.2, 6.0)        # 6 #
        small_hole_radius  = sample_design_range(2.2, 2.5)  # 2.5  #
        common_hole2 = MultiPlateCommonHole(
            self.flange_length,
            self.flange_width,
            self.flange_thickness,
            self.bend4_radius,
            self.bend4_height,
            self.bend4_width,
            hole_spacing,
            small_hole_radius,
            hole_count=random.randint(1, 5),
            plate_modes=random.choice([["base"], ["side_y"], ["base", "side_y"]]),
        )

        # 1
        groove_spacing = sample_design_range(26.0, 27.0)  # 27  ?
        groove_angle = 45                            # 45
        groove_length = sample_design_range(8.0, 9.0)     # 9   ?
        groove_width = sample_design_range(5.0, 6.0)      # 6   ?
        common_groove1 = VariableSlotGroove(
            self.flange_length, self.flange_width, self.flange_thickness,
            groove_spacing, groove_angle, groove_length, groove_width,
            slot_count=random.randint(1, 7),
        )

        # 2
        groove_spacing = sample_design_range(24.0, 25.0)  # 25  ?
        groove_angle = 60                            # 60
        groove_length = sample_design_range(7.2, 8.0)     # 8   ?
        groove_width = sample_design_range(4.3, 5.0)      # 5   ?
        common_groove2 = VariableSlotGroove(
            self.flange_length, self.flange_width, self.flange_thickness,
            groove_spacing, groove_angle, groove_length, groove_width,
            slot_count=random.randint(1, 7),
        )

        # ?
        vent_x_position = sample_design_range(24.5, 25.0)  # 25  x
        vent_y_position = sample_design_range(44.2, 45.0)  # 45  y
        vent_spacing = sample_design_range(1.0, 1.1)       # 1.1
        first_radius = sample_design_range(1.0, 2.0)       # 2   ?
        hole_width1  = sample_design_range(0.8, 1.0)       # 1   1
        hole_width2 = sample_design_range(1.0, 1.5)        # 1.5 2
        hole_width3 = sample_design_range(1.6, 2.0)        # 2   3
        vent1 = VariableVent(
            self.flange_length, self.flange_width, self.flange_thickness,
            vent_x_position, vent_y_position, vent_spacing, first_radius, (hole_width1, hole_width2, hole_width3),
            sector_count=random.choice([3, 4, 5, 6, 7, 8]),
            ring_count=random.randint(3, 5),
            cluster_count=1,
        )

        # ?
        vent_x_position = sample_design_range(19.8, 20.0)  # 20   x
        vent_y_position = sample_design_range(36.0, 38.0)  # 38   y
        vent_spacing = sample_design_range(0.6, 0.8)       # 0.8
        first_radius = sample_design_range(2.2, 2.3)       # 2.3  ?
        hole_width1  = sample_design_range(0.6, 0.8)       # 0.8  1
        hole_width2 = sample_design_range(0.8, 1.0)        # 1    2
        hole_width3 = sample_design_range(0.8, 1.0)        # 1    3
        hole_width4 = sample_design_range(1.0, 1.2)        # 1.2  4
        vent2 = VariableVent(
            self.flange_length, self.flange_width, self.flange_thickness,
            vent_x_position, vent_y_position, vent_spacing, first_radius,
            (hole_width1, hole_width2, hole_width3, hole_width4),
            sector_count=random.choice([3, 4, 5, 6, 7, 8]),
            ring_count=random.randint(3, 5),
            cluster_count=1,
        )

        # Profiled hole 1: freeform single profile instead of a regular array.
        array_length = sample_design_range(5.5, 9.5)
        array_width = sample_design_range(3.5, 8.0)
        array1 = ProfiledFreeformHole(
            self.flange_length,
            self.flange_width,
            self.flange_thickness,
            array_length,
            array_width,
            profile_kind=random.choice([
                "mixed",
                "concave_star",
                "irregular_polygon",
                "asymmetric_star",
                "arc_mixed",
                "spline_mixed",
                "curved_irregular",
            ]),
            profile_count=1,
        )

        # Profiled hole 2: another independent profile with different size bias.
        array_length = sample_design_range(7.0, 12.0)
        array_width = sample_design_range(2.5, 6.5)
        array2 = ProfiledFreeformHole(
            self.flange_length,
            self.flange_width,
            self.flange_thickness,
            array_length,
            array_width,
            profile_kind=random.choice([
                "mixed",
                "pentagon",
                "hex",
                "octagon",
                "concave_star",
                "arc_mixed",
                "spline_mixed",
                "curved_irregular",
            ]),
            profile_count=1,
        )

        # ?
        groove_position = sample_design_range(32.0, 33.0)     # 33
        groove_w_in_bend = sample_design_range(3.0, 4.0)      # 4  ?
        groove_l_in_bend = sample_design_range(4.0, 5.0)      # 5  ?
        groove_l_in_flange = sample_design_range(3.0, 4.0)    # 4  ?
        groove_num = sample_design_range(3.0, 4.0)            # 4
        profiled_groove1 = ProfiledGroove(self.flange_length, self.flange_width, self.flange_thickness,
                                          self.bend_radius, self.bend_height, self.bend5_radius, self.bend5_width,
                                          groove_position, groove_w_in_bend, groove_l_in_bend, groove_l_in_flange, groove_num)

        # ?
        groove_position = sample_design_range(32.0, 33.0)     # 33
        groove_w_in_bend = sample_design_range(3.0, 4.0)      # 4  ?
        groove_l_in_bend = sample_design_range(4.0, 5.0)      # 5  ?
        groove_l_in_flange = sample_design_range(3.0, 4.0)    # 4  ?
        groove_num = random.randint(2, 4)                # 4
        profiled_groove2 = ProfiledGroove(self.flange_length, self.flange_width, self.flange_thickness,
                                          self.bend_radius, self.bend_height, self.bend5_radius, self.bend5_width,
                                          groove_position, groove_w_in_bend, groove_l_in_bend, groove_l_in_flange, groove_num)

        # ?
        array_position = sample_design_range(32.0, 33.0)    # 33   ?
        array_w_in_bend = sample_design_range(1.6, 2.0)     # 2
        array_l_in_bend = sample_design_range(2.6, 2.8)     # 2.8
        array_l_in_flange = sample_design_range(2.0, 2.5)   # 2.5  ?
        array_num = random.randint(2, 5)               # 5    ?
        profiled_array1 = ProfiledArray(self.flange_length, self.flange_width, self.flange_thickness,
                                        self.bend_radius, self.bend_height,
                                        array_position, array_w_in_bend, array_l_in_bend, array_l_in_flange, array_num)
        # ?
        array_position = sample_design_range(26.0, 27.0)   # 27   ?
        array_w_in_bend = sample_design_range(5.0, 5.2)    # 5.2
        array_l_in_bend = sample_design_range(1.2, 1.6)    # 1.6
        array_l_in_flange = sample_design_range(2.0, 2.3)  # 2.3  ?
        array_num = random.randint(3, 4)              # 4    ?
        profiled_array2 = ProfiledArray(self.flange_length, self.flange_width, self.flange_thickness,
                                        self.bend_radius, self.bend_height,
                                        array_position, array_w_in_bend, array_l_in_bend, array_l_in_flange, array_num)

        # 1
        bend5_radius = sample_design_range(1.8, 2.0)       # 2
        bend5_angle = _angle_with_jitter([42, 55, 68], jitter_deg=8.0, low=32.0, high=82.0)         # ?
        bend5_length = sample_design_range(9.0, 10.0)      # 10  ?
        segment_count = random.randint(2, 4)
        bend1 = Bend(self.flange_length, self.flange_width, self.flange_thickness, self.bend4_radius, self.bend4_height,
                     self.bend4_width, bend5_radius, bend5_angle, bend5_length, segment_count=segment_count)
        # 2
        bend5_radius = sample_design_range(1.3, 1.5)       # 1.5
        bend5_angle = _angle_with_jitter([112, 130, 148], jitter_deg=9.0, low=95.0, high=158.0)       # ?
        bend5_length = sample_design_range(10.0, 11.0)     # 11  ?
        segment_count = random.randint(3, 5)
        bend2 = Bend(self.flange_length, self.flange_width, self.flange_thickness, self.bend4_radius, self.bend4_height,
                     self.bend4_width, bend5_radius, bend5_angle, bend5_length, segment_count=segment_count)

        # 1
        roll_angle = random.choice([260, 300])      # 300
        roll_radius = sample_design_range(7.0, 7.5)      # 7.5   ?
        groove_length = sample_design_range(5.8, 6.0)    # 6     ?
        groove_width = sample_design_range(3.6, 4.0)     # 4     ?
        roll1 = Roll(self.flange_length, self.flange_width, self.flange_thickness, self.bend1_radius,
                     self.bend1_height, self.bend2_radius, self.bend2_length, self.bend3_radius, self.bend3_height,
                     self.bend3_width, roll_angle, roll_radius, groove_length, groove_width)
        # 2
        roll_angle = random.choice([250, 270])      # 270
        roll_radius = sample_design_range(8.8, 9.0)      # 9     ?
        groove_length = sample_design_range(6.2, 6.5)    # 6.5    ?
        groove_width = sample_design_range(4.9, 5.0)     # 5     ?
        roll2 = Roll(self.flange_length, self.flange_width, self.flange_thickness, self.bend1_radius,
                     self.bend1_height, self.bend2_radius, self.bend2_length, self.bend3_radius, self.bend3_height,
                     self.bend3_width, roll_angle, roll_radius, groove_length, groove_width)

        # 1
        ear_length = sample_design_range(7.8, 8.0)      # 8     ?
        ear_width = sample_design_range(5.8, 6.0)       # 6     ?
        ear_position = sample_design_range(4.8, 5.0)    # 5
        ear_radius = sample_design_range(1.8, 2.0)      # 2
        ear_plate1 = VariableEarPlate(
            self.flange_length, self.flange_width, self.flange_thickness,
            ear_length, ear_width, ear_position, ear_radius,
            per_side_hole_count=random.randint(1, 3),
        )

        # 2
        ear_length = sample_design_range(9.8, 10.0)     # 10     ?
        ear_width = sample_design_range(7.8, 8.0)       # 8     ?
        ear_position = sample_design_range(3.8, 4.0)    # 4
        ear_radius = sample_design_range(2.8, 3.0)      # 3
        ear_plate2 = VariableEarPlate(
            self.flange_length, self.flange_width, self.flange_thickness,
            ear_length, ear_width, ear_position, ear_radius,
            per_side_hole_count=random.randint(1, 3),
        )


        return\
            base_sheet, flang_hole1, flang_hole2, swelling1, swelling2, bend_groove1,\
            bend_groove2, rib1, rib2, rip1, rip2, common_hole1, common_hole2, common_groove1, common_groove2,\
            vent1, vent2, array1, array2, profiled_groove1, profiled_groove2, profiled_array1, profiled_array2,\


