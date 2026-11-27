import h5py
import numpy as np

def get_face_features(faces):
    faces_list = []
    faces_uv_matirx = []
    label_list = []

    # 
    for face_tag, face_node in faces.items():

        # 
        normal = face_node.centroid_normal
        face_list = [face_node.surface_area, normal[0], normal[1], normal[2],
                     face_node.curvature1, face_node.curvature2, face_node.face_type,
                     len(face_node.inner_wires),face_node.delta_u,face_node.delta_v]  # 
        faces_list.append(face_list)   # 
        faces_uv_matirx.append(face_node.uv_matrix)
        # 
        label_list.append(face_node.label) #1

    #return faces_list, faces_uv_matirx, label_list
    return np.array(faces_list,dtype=np.float32), np.array(faces_uv_matirx,dtype=np.float32),np.array(label_list,dtype=np.int32)

def get_edge_features(edges, faces):
    edges_vector = []
    edges_u_list = []

    for edge_node in edges.values():
        edge_list = [edge_node.convexity, edge_node.dihedral, edge_node.curve_length, edge_node.edge_type,
                     edge_node.faces_index, edge_node.wire_index, edge_node.itself]
        edges_vector.append(edge_list)
        edges_u_list.append(edge_node.u_list)

    return edges_vector, np.array(edges_u_list, dtype=np.float32)
    #return np.array(edges_vector, dtype=np.float32),np.array(edges_u_list, dtype=np.float32), brep_AAG

def write_h5_file(h5_path, graph_name, faces_dic, edges_dic, AAG, Edge_index, save_sparse=True):
    faces_vector, faces_uv_matrix, face_labels = get_face_features(faces_dic)
    edges_attr, edges_u_list = get_edge_features(edges_dic, faces_dic)
    edge_pairs = [row[:2] for row in Edge_index]
    edges_vector, u_list = edge_feature_treatment(
        edges_attr,
        edges_u_list,
        Edge_index,
    )

    with h5py.File(h5_path, "a") as hf:
        group = hf.create_group(str(graph_name))
        has_symmetry_prior = any(row[2] == -1 for row in Edge_index)
        group.attrs["coordinate_normalization"] = "center_of_mass_and_sqrt_surface_area"
        group.attrs["has_symmetry_prior"] = has_symmetry_prior
        group.attrs["symmetry_pair_method"] = (
            "adaptive_sheet_thickness_and_minimum_face_distance" if has_symmetry_prior else "none"
        )
        group.attrs["symmetry_pair_distance_tolerance"] = (
            "max(0.01_mm, 0.03 * estimated_sheet_thickness)" if has_symmetry_prior else "not_applicable"
        )
        group.attrs["symmetry_virtual_edges"] = "bidirectional" if has_symmetry_prior else "none"
        group.attrs["edge_feature_mapping"] = "explicit_brep_edge_index"
        group.attrs["format_version"] = 3
        group.create_dataset("Face_labels", data=face_labels, compression="gzip")
        group.create_dataset("Faces_vector", data=faces_vector, compression="gzip")
        group.create_dataset("Faces_uv_matrix", data=faces_uv_matrix, compression="gzip")
        group.create_dataset("Edges_vector", data=edges_vector, compression="gzip")
        group.create_dataset("Edges_u_list", data=u_list, compression="gzip")
        if save_sparse:
            edge_index = np.array(edge_pairs, dtype=np.int32).T
            group.create_dataset("edge_index", data=edge_index, compression="gzip")
        else:
            group.create_dataset("AAG", data=AAG, compression="gzip")


def edge_feature_treatment(edges_vector, edges_u_list, edge_index):
    """Align every directed graph link with its explicit B-Rep edge index."""
    if len(edges_u_list) == 0:
        raise ValueError("Cannot create graph edge features without real B-Rep edges.")

    sample_shape = edges_u_list[0].shape
    vectors = []
    samples = []

    for face1_index, face2_index, brep_edge_index in edge_index:
        if brep_edge_index == -1:
            vectors.append([0, 0, 0, 0, 0, 0, 0, -1])
            samples.append(np.zeros(sample_shape, dtype=np.float32))
            continue

        if brep_edge_index < 0 or brep_edge_index >= len(edges_vector):
            raise IndexError(f"Invalid B-Rep edge index: {brep_edge_index}")

        edge = list(edges_vector[brep_edge_index])
        connected_faces = [int(edge[4][0]), int(edge[4][1])]
        if {int(face1_index), int(face2_index)} != set(connected_faces):
            raise ValueError(
                "Edge index does not match its connected faces: "
                f"link=({face1_index}, {face2_index}), edge_faces={connected_faces}"
            )

        wire_index = edge[5]
        itself = edge[6]
        if int(face1_index) == connected_faces[0]:
            oriented_wire_index = [wire_index[0], wire_index[1]]
            oriented_itself = itself[0]
        else:
            oriented_wire_index = [wire_index[1], wire_index[0]]
            oriented_itself = itself[1]

        vectors.append(edge[0:4] + oriented_wire_index + [oriented_itself, 1])
        samples.append(edges_u_list[brep_edge_index])

    return np.asarray(vectors, dtype=np.float32), np.asarray(samples, dtype=np.float32)


