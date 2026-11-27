import OCC.Core.BRepLProp
import numpy as np
from math import pi
from OCC.Extend.TopologyUtils import TopologyExplorer
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.gp import gp_Pnt

#from OCC.Core.ShapeAnalysis import ShapeAnalysis_Surface, shapeanalysis_GetFaceUVBounds
from OCC.Core.ShapeAnalysis import ShapeAnalysis_Surface
from OCC.Core.ShapeAnalysis import shapeanalysis
from OCC.Core.TopAbs import TopAbs_FACE,TopAbs_WIRE,TopAbs_EDGE

from OCC.Core.TopoDS import TopoDS_Face,topods


from OCC.Core.BRep import BRep_Tool
from OCC.Core.GeomAbs import GeomAbs_Plane, GeomAbs_Cylinder, GeomAbs_Torus, GeomAbs_Cone, GeomAbs_Sphere,\
    GeomAbs_BezierSurface, GeomAbs_BSplineSurface, GeomAbs_SurfaceOfRevolution, GeomAbs_SurfaceOfExtrusion,\
    GeomAbs_OffsetSurface, GeomAbs_OtherSurface, GeomAbs_Line, GeomAbs_Circle, GeomAbs_Ellipse, GeomAbs_Hyperbola,\
    GeomAbs_Parabola, GeomAbs_BezierCurve, GeomAbs_BSplineCurve, GeomAbs_OffsetCurve, GeomAbs_OtherCurve
from OCC.Core.GeomLProp import GeomLProp_SLProps
from OCC.Core.TopAbs import TopAbs_FORWARD, TopAbs_REVERSED
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface, BRepAdaptor_Curve
from OCC.Core.BRepExtrema import BRepExtrema_DistShapeShape

from OCC.Core.BRepGProp import brepgprop
from OCC.Core.GProp import GProp_GProps

#from OCC.Core.TopoDS import topods_Face
from OCC.Core.TopoDS import topods

from OCC.Core.gp import gp_Vec
from OCC.Core.BRepGProp import brepgprop
#from OCC.Core.BRepGProp import brepgprop_SurfaceProperties, brepgprop_LinearProperties
from OCC.Core.BRepLProp import BRepLProp_SLProps
from OCC.Core.BRepTools import breptools

from occwl.edge_data_extractor import EdgeDataExtractor, EdgeConvexity
from occwl.edge import Edge
from occwl.face import Face
from occwl.solid import Solid
from occwl.uvgrid import uvgrid
from occwl.graph import face_adjacency


EPSILON = 1e-6

degree2rad = 0.0175
rad2degree = 57.2958


def get_shape_normalization(shape):
    volume_properties = GProp_GProps()
    brepgprop.VolumeProperties(shape, volume_properties)
    center = np.array(volume_properties.CentreOfMass().Coord(), dtype=np.float64)

    surface_properties = GProp_GProps()
    brepgprop.SurfaceProperties(shape, surface_properties)
    scale = float(np.sqrt(surface_properties.Mass()))
    if scale <= EPSILON:
        raise ValueError("Cannot normalize a shape with zero surface area.")
    return {"center": center, "scale": scale}


def normalize_point_array(points, center, scale):
    points = np.asarray(points, dtype=np.float64)
    center = np.asarray(center, dtype=np.float64)
    return (points - center) / float(scale)


class Face_node:
    def __init__(self, index, face):
        # part 1:
        self.index = index
        self.hash = hash(face)  # 
        self.face = face
        self.surface_area = None
        self.centroid = None
        self.centroid_normal = None
        self.curvature1 = None
        self.curvature2 = None
        self.face_type = None
        self.label = None      # 
        # 
        self.outer_wire  = None  # 
        self.inner_wires = None  # 
        self.delta_u = None # u
        self.delta_v = None # v

        # part 2:
        self.uv_matrix = None   # 
        #
        #

class Edge_node:
    def __init__(self, index, edge):
        # part 1:
        self.index = index
        self.hash = hash(edge)
        self.edge = edge
        self.hash_faces = []
        self.curve_length = None
        self.edge_type = None
        # 
        self.convexity = None    # 
        self.dihedral = None     # 
        self.delta_u = None      # u

        self.faces = []          # topods_face
        self.faces_index = []    # 2
        self.wire_index = []     # 2face_index -1   12...
        self.itself = []         # 2face_index 1  -1

        # part 2: ,
        self.u_list = None

def ask_point_uv2(xyz, face):
    # xyzuvuv
    gp_pnt = gp_Pnt(float(xyz[0]), float(xyz[1]), float(xyz[2]))
    surface = BRep_Tool().Surface(face)

    sas = ShapeAnalysis_Surface(surface)
    gp_pnt2d = sas.ValueOfUV(gp_pnt, 0.01)
    uv = list(gp_pnt2d.Coord())

    return uv


def ask_point_normal_face(uv, face):
    # uv
    #face_ds = topods_Face(face)
    face_ds = topods.Face(face)
    surface = BRep_Tool().Surface(face_ds)
    props = GeomLProp_SLProps(surface, uv[0], uv[1], 1, 1e-6)

    gp_dir = props.Normal()
    if face.Orientation() == TopAbs_REVERSED:
        gp_dir.Reverse()

    return gp_dir.Coord()


def ask_edge_mid_pnt_tangent(edge):
    # 
    result = BRep_Tool.Curve(edge)  # result[0] is the handle of curve;result[1] is the u_min; result[2] is u_max
    t_mid = (result[1] + result[2]) / 2
    p = gp_Pnt(0, 0, 0)
    v1 = gp_Vec(0, 0, 0)
    result[0].D1(t_mid, p, v1)  # handle.GetObject() gives Geom_Curve type, p:gp_Pnt, v1:gp_Vec

    return [p.Coord(), v1.Coord()]


def edge_concavity(edge, faces):
    # 
    [mid_pnt, tangent] = ask_edge_mid_pnt_tangent(edge)
    uv0 = ask_point_uv2(mid_pnt, faces[0])
    uv1 = ask_point_uv2(mid_pnt, faces[1])
    n0 = ask_point_normal_face(uv0, faces[0])
    n1 = ask_point_normal_face(uv1, faces[1])

    # 
    n0_norm = n0 / np.linalg.norm(n0)
    n1_norm = n1 / np.linalg.norm(n1)

    # 
    cos_theta = np.dot(n0_norm, n1_norm)

    # 1-1
    if abs(abs(cos_theta) - 1) < 0.01:
        s = 0
        return s

    if edge.Orientation() == TopAbs_FORWARD:
        cp = np.cross(n0, n1)
        r = np.dot(cp, tangent)
        s = np.sign(r)

    else:
        cp = np.cross(n1, n0)
        r = np.dot(cp, tangent)
        s = np.sign(r)

    return s

def edge_dihedral(edge, faces):
    # 
    [mid_pnt, _] = ask_edge_mid_pnt_tangent(edge)
    uv0 = ask_point_uv2(mid_pnt, faces[0])
    uv1 = ask_point_uv2(mid_pnt, faces[1])
    n0 = ask_point_normal_face(uv0, faces[0])
    n1 = ask_point_normal_face(uv1, faces[1])
    n0_norm = np.linalg.norm(n0)
    n1_norm = np.linalg.norm(n1)
    x = n0_norm * n1_norm + EPSILON
    y = np.dot(n0, n1) / x
    z = pi - np.arccos(y)

    return z*rad2degree  # 

def get_edge_parameters_bounds(edge):
    curve, u_min, u_max = BRep_Tool.Curve(edge)
    delta_u = abs(u_max-u_min)
    return delta_u

def get_edge_wire_index(edge,face_node):
    # 1.
    outer_wire = face_node.outer_wire

    exp = TopExp_Explorer(outer_wire, TopAbs_EDGE)
    while exp.More():
        cur_edge = topods.Edge(exp.Current())
        if  edge.IsSame(cur_edge): # Shape
            if edge.IsEqual(cur_edge): # Shape Locations Orientations
                return -1, 1 # -11
            else:
                return -1, -1  # 0
        exp.Next()

    # 2.
    inner_wires = face_node.inner_wires
    for index,wire in enumerate(inner_wires):
        exp = TopExp_Explorer(wire, TopAbs_EDGE)
        while exp.More():
            cur_edge = topods.Edge(exp.Current())
            if edge.IsSame(cur_edge):  # Shape
                if edge.IsEqual(cur_edge):  # Shape Locations Orientations
                    return index+1, 1  # index+111
                else:
                    return index+1, -1 # -1
            exp.Next()

def ask_curve_length(edge):
    props = GProp_GProps()

    #brepgprop_LinearProperties(edge, props)
    brepgprop.LinearProperties(edge, props)

    length = props.Mass()
    return length


def recognise_edge_type(edge):
    # B-rep
    # BRepAdaptor to get the edge curve, GetType() to get the type of geometrical curve type
    cur = BRepAdaptor_Curve(edge)
    cur_type = cur.GetType()
    e = 0
    if cur_type == GeomAbs_Line:
        e = 1
    elif cur_type == GeomAbs_Circle:
        e = 2
    elif cur_type == GeomAbs_Ellipse:
        e = 3
    elif cur_type == GeomAbs_Hyperbola:
        e = 4
    elif cur_type == GeomAbs_Parabola:
        e = 5
    elif cur_type == GeomAbs_BezierCurve:
        e = 6
    elif cur_type == GeomAbs_BSplineCurve:
        e = 7
    elif cur_type == GeomAbs_OffsetCurve:
        e = 8
    elif cur_type == GeomAbs_OtherCurve:
        e = 9

    return e


def get_edges_feature(topo, occ_faces,faces_dic,sampling_u_number=10, normalization=None):
    edges_dic = {}
    # 
    edge_u_num = sampling_u_number

    edges = topo.edges()
    for edge in edges:
        faces = list(topo.faces_from_edge(edge))

        if len(faces) != 2: # 
            continue

        en = Edge_node(len(edges_dic), edge)

        # 
        if len(faces) > 1:
            s = edge_concavity(edge, faces)
            en.dihedral = edge_dihedral(edge, faces)
        else:
            s = 0
            en.dihedral = pi

        if s == 1:
            # Convex
            edge_convexity = 1
        elif s == -1:
            # Concave
            edge_convexity = 2
        else:
            # Smooth (s==0) or other
            edge_convexity = 3
        en.convexity = edge_convexity
        en.delta_u = get_edge_parameters_bounds(edge)

        en.faces = faces

        # 
        for face in faces:
            face_hash = hash(face)
            face_node = faces_dic[face_hash]
            face_index = face_node.index
            wire_index,it_self = get_edge_wire_index(edge,face_node)

            #face_index = occ_faces.index(face)
            en.faces_index.append(face_index)
            en.hash_faces.append(face_hash)
            en.wire_index.append(wire_index)
            en.itself.append(it_self)

        en.curve_length = ask_curve_length(edge)
        en.edge_type = recognise_edge_type(edge)
        en.u_list = ask_edge_u_feature(topo, edge, edge_u_num, normalization)

        edges_dic[en.hash] = en

    return edges_dic

def get_brep_AAG_and_Edge_index(edges, faces):
    # brep_AAG = np.zeros((len(faces), len(faces)))  # Brep_AAG
    AAG = np.zeros((len(faces), len(faces)))  # AAG,
    edge_index = 0
    edge_index_list =[]

    for edge_node in edges.values():
        face1_index = edge_node.faces_index[0]
        face2_index = edge_node.faces_index[1]

        # brep_AAG[face1_index][face2_index] += 1  # +1AAG
        #brep_AAG[face2_index][face1_index] += 1

        AAG[face1_index][face2_index] = edge_node.convexity
        AAG[face2_index][face1_index] = edge_node.convexity

        edge_index_list.append([face1_index,face2_index, edge_index])  # 12
        edge_index_list.append([face2_index,face1_index, edge_index])  # 21
        edge_index += 1

    return  AAG,edge_index_list

def get_edge_index(edges):
    edge_index = 0
    edge_index_list =[]

    for edge_node in edges.values():
        face1_index = edge_node.faces_index[0]
        face2_index = edge_node.faces_index[1]

        edge_index_list.append([face1_index,face2_index,edge_index])
        edge_index += 1

    return  edge_index_list

def _legacy_is_thickness_pair_face(face_node1,face_node2,dis_threshold): # 
    # ,
    if not face_node1.face_type == face_node2.face_type:
        return False

    # ,
    if not len(face_node1.inner_wires) == len(face_node2.inner_wires):
        return False

    # 
    dis = face_node1.centroid.Distance(face_node2.centroid)
    if dis > dis_threshold:  # 10
        return False

    # ,
    normal1 = gp_Vec(face_node1.centroid_normal[0],face_node1.centroid_normal[1],face_node1.centroid_normal[2])
    normal2 = gp_Vec(face_node2.centroid_normal[0],face_node2.centroid_normal[1],face_node2.centroid_normal[2])
    if not normal1.IsParallel(normal2,5*degree2rad):
        return False

    normal3 = gp_Vec(face_node1.centroid,face_node2.centroid)
    angle = normal3.Angle(normal2) * rad2degree
    if not normal1.IsParallel(normal3,10*degree2rad):  # 
        return False
    elif angle>90:  # 
        return False

    return True

def _legacy_is_thickness_pair_face2(face_node1,face_node2,dis_threshold): # 
    # ,
    if not face_node1.face_type == face_node2.face_type:
        return False

    # 
    dis = face_node1.centroid.Distance(face_node2.centroid)
    if dis > dis_threshold:  # 10
        return False

    # ,
    normal1 = gp_Vec(face_node1.centroid_normal[0],face_node1.centroid_normal[1],face_node1.centroid_normal[2])
    normal2 = gp_Vec(face_node2.centroid_normal[0],face_node2.centroid_normal[1],face_node2.centroid_normal[2])
    if not normal1.IsParallel(normal2,10*degree2rad):
        return False

    return True

def face_min_distance(face_node1, face_node2):
    calculator = BRepExtrema_DistShapeShape(face_node1.face, face_node2.face)
    calculator.Perform()
    if not calculator.IsDone():
        return float("inf")
    return float(calculator.Value())


def _parallel_face_normals(face_node1, face_node2, angular_tolerance=10 * degree2rad):
    normal1 = gp_Vec(*face_node1.centroid_normal)
    normal2 = gp_Vec(*face_node2.centroid_normal)
    return normal1.IsParallel(normal2, angular_tolerance)


def _opposing_face_normals(face_node1, face_node2, angular_tolerance=10 * degree2rad):
    normal1 = np.asarray(face_node1.centroid_normal, dtype=np.float64)
    normal2 = np.asarray(face_node2.centroid_normal, dtype=np.float64)
    magnitude = np.linalg.norm(normal1) * np.linalg.norm(normal2)
    if magnitude <= EPSILON:
        return False
    cosine = float(np.dot(normal1, normal2) / magnitude)
    return cosine <= -float(np.cos(angular_tolerance))


def estimate_sheet_thickness(faces_dic, AAG):
    face_nodes = list(faces_dic.values())
    base_face = max(face_nodes, key=lambda face_node: face_node.surface_area)
    maximum_plausible_thickness = max(0.1, np.sqrt(base_face.surface_area) * 0.1)
    candidates = []
    for face_node in face_nodes:
        if face_node.index == base_face.index:
            continue
        if AAG[base_face.index][face_node.index] > 0:
            continue
        if face_node.face_type != base_face.face_type:
            continue
        if len(face_node.inner_wires) != len(base_face.inner_wires):
            continue
        if not _opposing_face_normals(base_face, face_node):
            continue
        distance = face_min_distance(base_face, face_node)
        if distance <= 1.0e-4 or distance > maximum_plausible_thickness or not np.isfinite(distance):
            continue
        relative_area_error = abs(face_node.surface_area - base_face.surface_area) / base_face.surface_area
        candidates.append((relative_area_error, distance))

    if not candidates:
        raise ValueError("Unable to estimate sheet thickness from the largest base face.")

    relative_area_error, sheet_thickness = min(candidates)
    if relative_area_error > 0.25:
        raise ValueError(
            "The closest base-face counterpart differs too much in area "
            f"(relative error={relative_area_error:.6f})."
        )
    return float(sheet_thickness)


def is_thickness_pair_face(face_node1, face_node2, sheet_thickness):
    if face_node1.face_type != face_node2.face_type:
        return False
    if len(face_node1.inner_wires) != len(face_node2.inner_wires):
        return False
    if not _opposing_face_normals(face_node1, face_node2):
        return False
    distance = face_min_distance(face_node1, face_node2)
    tolerance = max(0.01, float(sheet_thickness) * 0.03)
    return np.isfinite(distance) and abs(distance - float(sheet_thickness)) <= tolerance


def is_thickness_pair_face2(face_node1, face_node2, sheet_thickness):
    return is_thickness_pair_face(face_node1, face_node2, sheet_thickness)


def find_base_face_pair(faces_dic, base_face_node, sheet_thickness):
    candidates = [
        face_node
        for face_node in faces_dic.values()
        if face_node.index != base_face_node.index
        and is_thickness_pair_face(face_node, base_face_node, sheet_thickness)
    ]
    if not candidates:
        raise ValueError("Unable to find the opposite face of the largest base face.")
    return min(
        candidates,
        key=lambda face_node: (
            abs(face_node.surface_area - base_face_node.surface_area) / base_face_node.surface_area,
            face_node.index,
        ),
    )


def get_thickness_face_pair(faces_dic,AAG,Edge_index):
    sheet_thickness = estimate_sheet_thickness(faces_dic, AAG)
    face_size = len(faces_dic) # 

    # 1.
    max_area = 0
    base_face_index = -1
    base_face_node = None
    for key in faces_dic:
        face_node = faces_dic[key]
        if face_node.surface_area>max_area:
            max_area = face_node.surface_area
            base_face_index = face_node.index
            base_face_node = face_node

    # 2.
    base_face_node2 = find_base_face_pair(faces_dic, base_face_node, sheet_thickness)
    base_face_index2 = base_face_node2.index

    # 3.2
    thickness_face_index = [base_face_index,base_face_index2]
    # 1  0   1  2  3
    for index in range(face_size):
         value = AAG[base_face_index][index]
         if value>1: # 
             thickness_face_index.append(index)

    # 2
    for index in range(face_size):
         value = AAG[base_face_index2][index]
         if value>1: # 
             thickness_face_index.append(index)

    # 
    while True:
        n = 0
        for index in range(face_size):
            if index not in thickness_face_index:   # 
                for index2 in thickness_face_index:
                    value = AAG[index2][index]
                    if value > 1:  # 0   1  2  3
                      thickness_face_index.append(index)
                      n = n + 1
        if n == 0:
           break

    # 4.
    thickness_face_pair = []
    pair_face_index = []
    checkd_face_index = []
    # 
    for key1 in faces_dic:
        face_node1 = faces_dic[key1]
        face_index1 = face_node1.index

        # 
        if face_index1 in checkd_face_index:
            continue

        # 
        if face_index1 not in thickness_face_index:
            continue

        checkd_face_index.append(face_index1)
        # 
        for key2 in faces_dic:
            face_node2 = faces_dic[key2]
            face_index2 = face_node2.index

            # if face_index1==44 and face_index2==47:
            #     a = 1
            #     a += 1

            if AAG[face_index1][face_index2]>0:  # 
                continue

            # 
            if face_index2 in checkd_face_index:
                continue

            # 
            if face_index2 not in thickness_face_index:
                continue

            pair_flag = is_thickness_pair_face(face_node1,face_node2,sheet_thickness)

            if pair_flag: # 
                # AAG-1
                AAG[face_index1][face_index2] = -1  # -1
                AAG[face_index2][face_index1] = -1
                pair = [face_index1,face_index2,-1] # 12-1
                reverse_pair = [face_index2,face_index1,-1]
                pair_face_index.append(face_index1)
                pair_face_index.append(face_index2)
                Edge_index.append(pair)
                Edge_index.append(reverse_pair)
                thickness_face_pair.append([face_index1,face_index2])
                checkd_face_index.append(face_index2)
                break # 

    # 5.
    for key1 in faces_dic:
        face_node1 = faces_dic[key1]
        face_index1 = face_node1.index

        if face_index1 not in thickness_face_index: # 
            continue
        elif face_index1 in pair_face_index:  # 
            continue
        else:
            for key2 in faces_dic:
                face_node2 = faces_dic[key2]
                face_index2 = face_node2.index

                if face_index1 == face_index2:
                    continue

                if AAG[face_index1][face_index2] > 0:  # 
                    continue

                # 
                if face_index2 in pair_face_index:
                    continue

                # 
                if face_index2 not in thickness_face_index:
                    continue

                pair_flag = is_thickness_pair_face2(face_node1, face_node2, sheet_thickness)

                if pair_flag:  # 
                    # AAG-1
                    AAG[face_index1][face_index2] = -1  # -1
                    AAG[face_index2][face_index1] = -1
                    pair = [face_index1, face_index2, -1]  # 12-1
                    reverse_pair = [face_index2, face_index1, -1]
                    pair_face_index.append(face_index1)
                    pair_face_index.append(face_index2)
                    Edge_index.append(pair)
                    Edge_index.append(reverse_pair)
                    thickness_face_pair.append([face_index1, face_index2])
                    break  # 

    return AAG,Edge_index,thickness_face_pair

def ask_surface_area(f):
    props = GProp_GProps()

    #brepgprop_SurfaceProperties(f, props)
    brepgprop.SurfaceProperties(f, props)

    area = props.Mass()
    return area


def sample_point_curvature(face):
    # 
    # get face uv bounds
    #u_min, u_max, v_min, v_max = shapeanalysis_GetFaceUVBounds(face)
    u_min, u_max, v_min, v_max = shapeanalysis.GetFaceUVBounds(face)

    # points = []
    # sas = ShapeAnalysis_Surface(face)
    point_num = 0
    g_cur_sum = 0
    m_cur_sum = 0
    u = u_min
    while u < u_max:
        v = v_min
        while v < v_max:
            # p = sas.Value(u, v)
            # print("u=", u, " v=", v, "->X=", p.X(), " Y=", p.Y(), " Z=", p.Z())
            # points.append(p)
            face1 = BRepAdaptor_Surface(face, True)
            sl_props = BRepLProp_SLProps(face1, u, v, 2, 0.001)
            gaussian = sl_props.GaussianCurvature()
            mean = sl_props.MeanCurvature()
            point_num += 1
            g_cur_sum = g_cur_sum + gaussian
            m_cur_sum = m_cur_sum + mean
            v += 0.1
        u += 0.1

    g_curvature = g_cur_sum / point_num
    m_curvature = m_cur_sum / point_num

    return g_curvature, m_curvature


def single_point_curvature(face):
    # 
    # get face uv bounds
    #u_min, u_max, v_min, v_max = shapeanalysis_GetFaceUVBounds(face)
    u_min, u_max, v_min, v_max = shapeanalysis.GetFaceUVBounds(face)

    # points = []
    # sas = ShapeAnalysis_Surface(face)
    u = (u_min + u_max) / 2
    v = (v_min + v_max) / 2
    face1 = BRepAdaptor_Surface(face, True)
    sl_props = BRepLProp_SLProps(face1, u, v, 2, 0.001)
    gaussian = sl_props.GaussianCurvature()
    mean = sl_props.MeanCurvature()

    return gaussian, mean


def ask_centroid_normal(face):
    """Get centroid normal vector of B-Rep face."""
    mass_props = GProp_GProps()
    brepgprop.SurfaceProperties(face, mass_props)
    g_pt = mass_props.CentreOfMass()
    uv = ask_point_uv2(g_pt.Coord(), face)
    n = ask_point_normal_face(uv, face)

    return g_pt ,n

def recognise_face_type(face):
    # abc
    # BRepAdaptor to get the face surface, GetType() to get the type of geometrical surface type
    surf = BRepAdaptor_Surface(face, True)
    surf_type = surf.GetType()
    a = 0
    b = 0
    c = 0
    if surf_type == GeomAbs_Plane:
        a = 1
        b = float(0)
        c = float(0)
    elif surf_type == GeomAbs_Cylinder:
        a = 2
        b, c = sample_point_curvature(face)
    elif surf_type == GeomAbs_Torus:
        a = 3
        b, c = sample_point_curvature(face)
    elif surf_type == GeomAbs_Sphere:
        a = 4
        b, c = single_point_curvature(face)
    elif surf_type == GeomAbs_Cone:
        a = 5
        b, c = sample_point_curvature(face)
    elif surf_type == GeomAbs_BezierSurface:
        a = 6
        b, c = sample_point_curvature(face)
    elif surf_type == GeomAbs_BSplineSurface:
        a = 7
        b, c = sample_point_curvature(face)
    elif surf_type == GeomAbs_SurfaceOfRevolution:
        a = 8
        b, c = sample_point_curvature(face)
    elif surf_type == GeomAbs_OffsetSurface:
        a = 9
        b, c = sample_point_curvature(face)
    elif surf_type == GeomAbs_SurfaceOfExtrusion:
        a = 10
        b, c = sample_point_curvature(face)
    elif surf_type == GeomAbs_OtherSurface:
        a = 11
        b, c = sample_point_curvature(face)

    return b, c, a,


def get_faces_feature(topo, face_class,sampling_uv_number = 10, normalization=None):
    faces_dic = {}
    face_index = 0
    # 
    face_u_num = sampling_uv_number
    face_v_num = sampling_uv_number
    faces = list(topo.faces())

    for face in faces:
        # 
        fn = Face_node(face_index, face)
        fn.surface_area = ask_surface_area(face)
        fn.centroid, fn.centroid_normal = ask_centroid_normal(face)
        fn.curvature1, fn.curvature2, fn.face_type = recognise_face_type(face)

        occwl_face = Face(face) # from OCC.TopoDS_Face to occwl.Face
        fn.uv_matrix = ask_face_uv_feature(occwl_face, face_u_num, face_v_num, normalization)

        # 
        fn.outer_wire,fn.inner_wires = get_face_wires(face)
        fn.delta_u,fn.delta_v = get_face_parameters_bounds(face)

        fn.label = face_class[face_index]
        faces_dic[fn.hash] = fn
        face_index += 1

    return faces_dic, faces

def get_brep_information(shape, face_class):
    # B-rep
    topo = TopologyExplorer(shape)
    normalization = get_shape_normalization(shape)
    faces_dic, faces = get_faces_feature(topo, face_class, 10, normalization)
    edges_dic = get_edges_feature(topo, faces, faces_dic, 10, normalization)
    AAG,Edge_index = get_brep_AAG_and_Edge_index(edges_dic,faces_dic)
    #Edge_index = get_edge_index(edges_dic)

    # 
    AAG,Edge_index,thickness_face_pair = get_thickness_face_pair(faces_dic,AAG,Edge_index)

    return faces_dic, edges_dic,AAG, Edge_index,thickness_face_pair

def get_brep_information_no_pair(shape, face_class):
    # B-rep
    topo = TopologyExplorer(shape)
    normalization = get_shape_normalization(shape)
    faces_dic, faces = get_faces_feature(topo, face_class, 10, normalization)
    edges_dic = get_edges_feature(topo, faces, faces_dic, 10, normalization)
    AAG,Edge_index = get_brep_AAG_and_Edge_index(edges_dic,faces_dic)
    #Edge_index = get_edge_index(edges_dic)


    return faces_dic, edges_dic,AAG, Edge_index

def ask_face_uv_feature(face, srf_u_num, srf_num_v, normalization=None):
    points = uvgrid(face, srf_u_num, srf_num_v, method="point")  # shape: srf_u_num×srf_num_v×3
    if normalization is not None:
        points = normalize_point_array(points, normalization["center"], normalization["scale"])
    normals = uvgrid(face, srf_u_num, srf_num_v, method="normal")
    mask = uvgrid(face, srf_u_num, srf_num_v, method="inside")  # uv

    # This has shape [ num_pts_u x num_pts_v x 7 ]
    uv_feature = np.concatenate([points, normals, mask], axis=2)
    uv_feature = np.moveaxis(uv_feature, -1, 0)  # -1 0 [ 7 x num_pts_u x num_pts_v]

    return uv_feature

# 
def get_face_wires(face):
    # 
    outer_wire = breptools.OuterWire(face)

    # 
    wires = []
    exp = TopExp_Explorer(face, TopAbs_WIRE)
    while exp.More():
        wire = topods.Wire(exp.Current())
        if not wire.IsSame(outer_wire):
            wires.append(wire)
        exp.Next()

    return outer_wire, wires

def get_face_parameters_bounds(face):
    surface = BRep_Tool.Surface(face)

    #u_min, u_max, v_min, v_max = surface.Bounds()

    u_min, u_max, v_min, v_max = 0.0, 0.0, 0.0, 0.0
    u_min, u_max, v_min, v_max = breptools.UVBounds(face)

    delta_u = abs(u_max-u_min)
    delta_v = abs(v_max-v_min)
    return delta_u, delta_v

def ask_edge_u_feature(topo, edge, edge_u_num, normalization=None):
    """
    Extract a edge grid (aligned with the coedge direction).

    The edge grids will be of size

        [ 12 x num_u ]

    The values are

        - x, y, z    (coordinates of the points)
        - tx, ty, tz (tangent of the curve, oriented to match the coedge)
        - Lx, Ly, Lz (Normal for the left face)
        - Rx, Ry, Rz (Normal for the right face)
    """

    # get the faces from an edge
    #top_exp = TopologyUtils.TopologyExplorer(self.body, ignore_orientation=True)
    faces_of_edge = [Face(f) for f in topo.faces_from_edge(edge)]

    edge_data = EdgeDataExtractor(Edge(edge), faces_of_edge, num_samples=edge_u_num, use_arclength_params=True)
    if not edge_data.good:
        # We hit a problem evaluating the edge data.  This may happen if we have
        # an edge with not geometry (like the pole of a sphere).
        # In this case we return zeros
        return np.zeros((12, edge_u_num))

    points = edge_data.points
    if normalization is not None:
        points = normalize_point_array(points, normalization["center"], normalization["scale"])

    single_grid = np.concatenate(
        [
            points,
            edge_data.tangents,
            edge_data.left_normals,
            edge_data.right_normals
        ],
        axis=1
    )

    return np.transpose(single_grid, (1, 0))


