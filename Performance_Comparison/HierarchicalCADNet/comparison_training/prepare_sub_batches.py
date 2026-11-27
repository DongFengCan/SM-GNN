"""Prepare Hierarchical CADNet Sub inputs from merged hierarchical graph files."""

import argparse
import os
from pathlib import Path

import h5py
import numpy as np

from comparison_training.common import save_json


EPSILON = 1e-6
SPLITS = ("train", "val", "test")


def partition_face_indices(face_count, concave_edge_indices):
    adjacency = {index: set() for index in range(face_count)}
    for src, dst in np.asarray(concave_edge_indices, dtype=np.int64):
        if src == dst:
            continue
        adjacency[int(src)].add(int(dst))
        adjacency[int(dst)].add(int(src))

    visited = set()
    partitions = []
    for start in range(face_count):
        if start in visited or not adjacency[start]:
            continue
        stack = [start]
        component = []
        visited.add(start)
        while stack:
            node = stack.pop()
            component.append(node)
            for neighbour in adjacency[node]:
                if neighbour not in visited:
                    visited.add(neighbour)
                    stack.append(neighbour)
        partitions.append(sorted(component))

    remainder = [index for index in range(face_count) if index not in visited]
    if remainder:
        partitions.append(remainder)
    return partitions


def sparse_to_dense(group, prefix):
    indices = np.asarray(group[prefix + "_idx"], dtype=np.int64)
    values = np.asarray(group[prefix + "_values"], dtype=np.float32)
    shape = tuple(np.asarray(group[prefix + "_shape"], dtype=np.int64).tolist())
    dense = np.zeros(shape, dtype=np.float32)
    if indices.size:
        dense[indices[:, 0], indices[:, 1]] = values
    return dense


def dense_to_sparse(matrix):
    indices = np.transpose(np.nonzero(matrix)).astype(np.int32)
    values = matrix[tuple(indices.T)].astype(np.float32) if indices.size else np.zeros((0,), dtype=np.float32)
    return indices, values, np.asarray(matrix.shape, dtype=np.int32)


def normalize_data(data):
    data = np.asarray(data, dtype=np.float32)
    return (data - data.min(axis=0)) / (data.max(axis=0) - data.min(axis=0) + EPSILON)


def sparse_data(matrix):
    indices, values, shape = dense_to_sparse(matrix)
    return {"indices": indices, "values": values, "shape": shape}


def write_sparse(group, prefix, data):
    indices = data["indices"]
    values = data["values"]
    shape = data["shape"]
    group.create_dataset(prefix + "_idx", data=indices)
    group.create_dataset(prefix + "_values", data=values)
    group.create_dataset(prefix + "_shape", data=shape)


def build_partition(source_group, face_indices):
    face_indices = np.asarray(face_indices, dtype=np.int64)
    v1 = np.asarray(source_group["V_1"], dtype=np.float32)[face_indices]
    labels = np.asarray(source_group["labels"], dtype=np.int16)[face_indices]
    a1 = sparse_to_dense(source_group, "A_1")[np.ix_(face_indices, face_indices)]
    a2_full = sparse_to_dense(source_group, "A_2")
    a3_columns = sparse_to_dense(source_group, "A_3")[:, face_indices]
    facet_indices = np.flatnonzero(np.any(a3_columns != 0, axis=1))
    v2 = np.asarray(source_group["V_2"], dtype=np.float32)[facet_indices]
    a2 = a2_full[np.ix_(facet_indices, facet_indices)]
    a3 = a3_columns[facet_indices, :]

    surface_type = v1[:, -1:].copy() / (11.0 + EPSILON)
    v1 = np.concatenate([normalize_data(v1[:, :-1]), surface_type], axis=1)
    v2 = normalize_data(v2)

    return {
        "V_1": v1,
        "V_2": v2,
        "labels": labels,
        "A_1": sparse_data(a1),
        "A_2": sparse_data(a2),
        "A_3": sparse_data(a3),
    }


def append_sparse(parts, row_offset, column_offset):
    indices = parts["indices"].copy()
    if indices.size:
        indices[:, 0] += row_offset
        indices[:, 1] += column_offset
    return indices


def write_batch(destination, batch_index, partitions):
    face_offset = 0
    facet_offset = 0
    a1_indices = []
    a2_indices = []
    a3_indices = []
    for partition in partitions:
        a1_indices.append(append_sparse(partition["A_1"], face_offset, face_offset))
        a2_indices.append(append_sparse(partition["A_2"], facet_offset, facet_offset))
        a3_indices.append(append_sparse(partition["A_3"], facet_offset, face_offset))
        face_offset += partition["V_1"].shape[0]
        facet_offset += partition["V_2"].shape[0]

    group = destination.create_group(str(batch_index))
    group.create_dataset("V_1", data=np.concatenate([item["V_1"] for item in partitions], axis=0))
    group.create_dataset("V_2", data=np.concatenate([item["V_2"] for item in partitions], axis=0))
    group.create_dataset("labels", data=np.concatenate([item["labels"] for item in partitions], axis=0))
    group.create_dataset("names", data=np.asarray([[item["model_name"]] for item in partitions], dtype="S"))
    group.create_dataset(
        "partition_face_counts",
        data=np.asarray([item["V_1"].shape[0] for item in partitions], dtype=np.int32),
    )
    sparse_parts = {
        "A_1": (
            a1_indices,
            [item["A_1"]["values"] for item in partitions],
            np.asarray([face_offset, face_offset], dtype=np.int32),
        ),
        "A_2": (
            a2_indices,
            [item["A_2"]["values"] for item in partitions],
            np.asarray([facet_offset, facet_offset], dtype=np.int32),
        ),
        "A_3": (
            a3_indices,
            [item["A_3"]["values"] for item in partitions],
            np.asarray([facet_offset, face_offset], dtype=np.int32),
        ),
    }
    for prefix, (indices, values, shape) in sparse_parts.items():
        write_sparse(
            group,
            prefix,
            {
                "indices": np.concatenate(indices, axis=0),
                "values": np.concatenate(values, axis=0),
                "shape": shape,
            },
        )


def prepare_split(source_path, output_path, vertices_per_batch=10000):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    if temp_path.exists():
        temp_path.unlink()

    subgraph_count = 0
    batch_count = 0
    face_count = 0
    pending = []
    pending_vertices = 0
    with h5py.File(str(source_path), "r") as source, h5py.File(str(temp_path), "w") as destination:
        for part_index, part_id in enumerate(source.keys()):
            group = source[part_id]
            partitions = partition_face_indices(
                int(group["V_1"].shape[0]),
                np.asarray(group["E_2_idx"], dtype=np.int64),
            )
            model_partitions = []
            model_vertices = 0
            for indices in partitions:
                partition = build_partition(group, indices)
                partition["model_name"] = part_id
                vertices = partition["V_1"].shape[0] + partition["V_2"].shape[0]
                model_partitions.append(partition)
                model_vertices += vertices
                subgraph_count += 1
                face_count += len(indices)
            if pending and pending_vertices + model_vertices > vertices_per_batch:
                write_batch(destination, batch_count, pending)
                batch_count += 1
                pending = []
                pending_vertices = 0
            pending.extend(model_partitions)
            pending_vertices += model_vertices
            if pending_vertices >= vertices_per_batch:
                write_batch(destination, batch_count, pending)
                batch_count += 1
                pending = []
                pending_vertices = 0
            if (part_index + 1) % 100 == 0:
                print("Prepared Sub graphs for %d models." % (part_index + 1), flush=True)
        if pending:
            write_batch(destination, batch_count, pending)
            batch_count += 1
    os.replace(str(temp_path), str(output_path))
    return {"subgraph_count": subgraph_count, "batch_count": batch_count, "face_count": face_count}


def prepare_all(data_root, overwrite=False, vertices_per_batch=10000):
    data_root = Path(data_root)
    graph_root = data_root / "merged_graphs"
    output_root = data_root / "sub_batches"
    summary = {}
    for split in SPLITS:
        source = graph_root / ("%s_graphs.h5" % split)
        output = output_root / ("%s_sub_batches.h5" % split)
        if output.exists() and not overwrite and output.stat().st_mtime_ns >= source.stat().st_mtime_ns:
            summary[split] = {"path": str(output), "status": "skipped_existing"}
            continue
        if not source.exists():
            raise FileNotFoundError("Missing merged graph file: %s" % source)
        stats = prepare_split(source, output, vertices_per_batch=vertices_per_batch)
        summary[split] = dict(stats, path=str(output), status="ok")
    save_json(output_root / "sub_preprocess_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_root",
        default=str(Path(__file__).resolve().parents[3] / 'data' / 'hierarchical_cadnet_step_native'),
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--vertices_per_batch", type=int, default=10000)
    args = parser.parse_args()
    print(prepare_all(args.data_root, overwrite=args.overwrite, vertices_per_batch=args.vertices_per_batch))


if __name__ == "__main__":
    main()


