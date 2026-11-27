from __future__ import division
from __future__ import print_function

import argparse
import csv
import gc
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torch_geometric.data import Batch, Data

from models import Classifier, My_Rep_Encoder


BASE_FACE_MADE_FEA_DIM = 10
STRUCTURAL_FACE_FEATURE_NAMES = (
    "num_convex_edges",
    "num_concave_edges",
    "num_smooth_edges",
)
ENHANCED_FACE_MADE_FEA_DIM = BASE_FACE_MADE_FEA_DIM + len(STRUCTURAL_FACE_FEATURE_NAMES)


def seed_everything(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def print_device_info(device):
    print(f"Training device: {device}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"PyTorch CUDA version: {torch.version.cuda}")
    if torch.cuda.is_available():
        current_id = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(current_id)
        total_gb = props.total_memory / 1024 ** 3
        print(f"GPU name: {torch.cuda.get_device_name(current_id)}")
        print(f"GPU total memory: {total_gb:.2f} GB")
        print(f"cuDNN enabled: {torch.backends.cudnn.enabled}")


SHEETMETALNET_DEFAULT_PARAM_COUNT = 1692020


def count_trainable_parameters(*modules):
    return sum(
        parameter.numel()
        for module in modules
        for parameter in module.parameters()
        if parameter.requires_grad
    )


def print_model_size_report(encoder, classifier):
    parameter_count = count_trainable_parameters(encoder, classifier)
    half_sheetmetalnet = SHEETMETALNET_DEFAULT_PARAM_COUNT / 2.0
    ratio = parameter_count / SHEETMETALNET_DEFAULT_PARAM_COUNT
    print(f"Full Model trainable parameters: {parameter_count:,}")
    print(f"SheetMetalNet default parameters: {SHEETMETALNET_DEFAULT_PARAM_COUNT:,}")
    print(f"Full/SheetMetalNet parameter ratio: {ratio:.3f}")
    if parameter_count > half_sheetmetalnet:
        raise RuntimeError(
            "Full Model parameter budget exceeded: "
            f"{parameter_count:,} > half of SheetMetalNet ({int(half_sheetmetalnet):,})."
        )
    return {
        "full_model_trainable_parameters": int(parameter_count),
        "sheetmetalnet_default_parameters": int(SHEETMETALNET_DEFAULT_PARAM_COUNT),
        "parameter_ratio_to_sheetmetalnet": float(ratio),
        "parameter_budget": "full_model <= 0.5 * sheetmetalnet",
    }


def read_pair_edge_index_from_group(group):
    edge_index = np.array(group.get("edge_index"))
    edges_vector = np.array(group.get("Edges_vector"))
    if edge_index.size == 0 or edges_vector.size == 0:
        return np.empty((2, 0), dtype=np.int64)
    pair_mask = edges_vector[:, -1] == -1
    pair_edges = edge_index[:, pair_mask]
    if pair_edges.size == 0:
        return np.empty((2, 0), dtype=np.int64)
    return pair_edges.astype(np.int64)


def _edge_signature_for_count(edge_vector):
    """Build a direction-invariant signature for one real B-Rep edge link."""
    edge = np.asarray(edge_vector, dtype=np.float64)
    core = tuple(np.round(edge[:4], 6).tolist())
    wire_pair = tuple(sorted(np.round(edge[4:6], 6).tolist()))
    return core + wire_pair


def compute_face_edge_count_features(edge_index, edges_vector, num_faces):
    counts = np.zeros((num_faces, len(STRUCTURAL_FACE_FEATURE_NAMES)), dtype=np.float32)
    edge_index = np.asarray(edge_index)
    edges_vector = np.asarray(edges_vector)
    if edge_index.size == 0 or edges_vector.size == 0:
        return counts

    pairs = edge_index.T if edge_index.ndim == 2 and edge_index.shape[0] == 2 else edge_index
    if pairs.ndim != 2 or pairs.shape[1] < 2:
        raise ValueError(f"Unexpected edge_index shape: {edge_index.shape}")

    seen_edges = set()
    for edge_pos, (src, dst) in enumerate(pairs[:, :2].astype(np.int64)):
        if edge_pos >= edges_vector.shape[0]:
            break
        edge_vector = edges_vector[edge_pos]
        if edge_vector.shape[0] == 0 or int(round(float(edge_vector[-1]))) == -1:
            continue
        if src < 0 or dst < 0 or src >= num_faces or dst >= num_faces:
            continue
        edge_key = (min(int(src), int(dst)), max(int(src), int(dst)), _edge_signature_for_count(edge_vector))
        if edge_key in seen_edges:
            continue
        seen_edges.add(edge_key)

        convexity = int(round(float(edge_vector[0])))
        if convexity not in (1, 2, 3):
            continue
        counts[int(src), convexity - 1] += 1.0
        counts[int(dst), convexity - 1] += 1.0
    return counts


def prepare_faces_vector(faces_vector, edge_index, edges_vector, target_dim):
    faces_vector = np.asarray(faces_vector, dtype=np.float32)
    target_dim = int(target_dim)
    if faces_vector.ndim != 2:
        raise ValueError(f"Unexpected Faces_vector shape: {faces_vector.shape}")
    if faces_vector.shape[1] == target_dim:
        return faces_vector
    if faces_vector.shape[1] == BASE_FACE_MADE_FEA_DIM and target_dim == ENHANCED_FACE_MADE_FEA_DIM:
        edge_count_features = compute_face_edge_count_features(
            edge_index=edge_index,
            edges_vector=edges_vector,
            num_faces=faces_vector.shape[0],
        )
        return np.concatenate([faces_vector, edge_count_features], axis=1).astype(np.float32)
    raise ValueError(
        f"Cannot prepare Faces_vector with stored dim {faces_vector.shape[1]} "
        f"for requested face_made_fea_dim={target_dim}."
    )


class H5Dataset(torch.utils.data.Dataset):
    def __init__(self, file_path, face_made_fea_dim=ENHANCED_FACE_MADE_FEA_DIM):
        self.file_path = file_path
        self.face_made_fea_dim = int(face_made_fea_dim)
        self.hf = None
        with h5py.File(file_path, "r") as hf:
            self.keys = sorted(hf.keys())

    def __len__(self):
        return len(self.keys)

    def _get_h5_file(self):
        if self.hf is None:
            self.hf = h5py.File(self.file_path, "r")
        return self.hf

    def __getitem__(self, idx):
        key = self.keys[idx]
        group = self._get_h5_file().get(key)

        try:
            edges_vector = np.array(group.get("Edges_vector"))
            edges_u_list = np.array(group.get("Edges_u_list"))
            faces_vector = np.array(group.get("Faces_vector"))
            faces_uv_matrix = np.array(group.get("Faces_uv_matrix"))
            edge_index = np.array(group.get("edge_index"))
            face_labels = np.array(group.get("Face_labels"))
            symmetry_edge_index = read_pair_edge_index_from_group(group)
        except (MemoryError, np.core._exceptions._ArrayMemoryError) as exc:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            try:
                edges_vector = np.array(group.get("Edges_vector"))
                edges_u_list = np.array(group.get("Edges_u_list"))
                faces_vector = np.array(group.get("Faces_vector"))
                faces_uv_matrix = np.array(group.get("Faces_uv_matrix"))
                edge_index = np.array(group.get("edge_index"))
                face_labels = np.array(group.get("Face_labels"))
                symmetry_edge_index = read_pair_edge_index_from_group(group)
            except (MemoryError, np.core._exceptions._ArrayMemoryError) as retry_exc:
                raise RuntimeError(
                    f"Unable to load H5 sample {key!r} from {self.file_path} after memory cleanup. "
                    "The training process is out of CPU memory/pagefile; reduce --batch_size "
                    "or close other Python training/preprocessing processes."
                ) from retry_exc
        faces_vector = prepare_faces_vector(
            faces_vector=faces_vector,
            edge_index=edge_index,
            edges_vector=edges_vector,
            target_dim=self.face_made_fea_dim,
        )

        return Data(
            x1=torch.tensor(faces_vector, dtype=torch.float),
            x2=torch.tensor(faces_uv_matrix, dtype=torch.float),
            edge_index=torch.tensor(edge_index, dtype=torch.long),
            edge_attr1=torch.tensor(edges_vector, dtype=torch.float),
            edge_attr2=torch.tensor(edges_u_list, dtype=torch.float),
            y=torch.tensor(face_labels, dtype=torch.long),
            symmetry_edge_index=torch.tensor(symmetry_edge_index, dtype=torch.long),
            num_nodes=faces_vector.shape[0],
        )

    def close(self):
        if hasattr(self, "hf") and self.hf:
            self.hf.close()
            self.hf = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["hf"] = None
        return state

    def __del__(self):
        self.close()


def extract_paired_nodes(batch_data):
    last_features = batch_data.edge_attr1[:, -1]
    pair_mask = last_features == -1
    pair_edge_index = batch_data.edge_index[:, pair_mask]

    paired_indices = []
    for i in range(pair_edge_index.shape[1]):
        src = pair_edge_index[0, i].item()
        dst = pair_edge_index[1, i].item()
        paired_indices.append((src, dst))
    return paired_indices


def compute_embedding_consistency_loss(embeddings, batch_data):
    paired_indices = extract_paired_nodes(batch_data)
    if len(paired_indices) == 0:
        return torch.tensor(0.0, device=embeddings.device)

    source_indices = torch.tensor([i for i, _ in paired_indices], device=embeddings.device)
    target_indices = torch.tensor([j for _, j in paired_indices], device=embeddings.device)
    source_embeddings = F.normalize(embeddings[source_indices], p=2, dim=1)
    target_embeddings = F.normalize(embeddings[target_indices], p=2, dim=1)
    return (1.0 - F.cosine_similarity(source_embeddings, target_embeddings, dim=1)).mean()


def compute_logit_consistency_loss(logits, batch_data):
    paired_indices = extract_paired_nodes(batch_data)
    if len(paired_indices) == 0:
        return torch.tensor(0.0, device=logits.device)
    source_indices = torch.tensor([i for i, _ in paired_indices], device=logits.device)
    target_indices = torch.tensor([j for _, j in paired_indices], device=logits.device)
    source_log_probs = F.log_softmax(logits[source_indices], dim=1)
    target_log_probs = F.log_softmax(logits[target_indices], dim=1)
    source_probs = source_log_probs.exp()
    target_probs = target_log_probs.exp()
    source_to_target = F.kl_div(source_log_probs, target_probs.detach(), reduction="batchmean")
    target_to_source = F.kl_div(target_log_probs, source_probs.detach(), reduction="batchmean")
    return 0.5 * (source_to_target + target_to_source)


def compute_loss_components(
    logits,
    embeddings,
    batch_data,
    use_consistency_loss,
    symmetry_loss_weight,
    class_weights=None,
    label_smoothing=0.0,
    consistency_target="logits",
):
    loss_predict = F.cross_entropy(
        logits,
        batch_data.y,
        weight=class_weights,
        label_smoothing=label_smoothing,
    )
    if use_consistency_loss:
        if consistency_target == "embedding":
            loss_consistency = compute_embedding_consistency_loss(embeddings, batch_data)
        elif consistency_target == "logits":
            loss_consistency = compute_logit_consistency_loss(logits, batch_data)
        else:
            raise ValueError(f"Unsupported consistency_target={consistency_target!r}")
    else:
        loss_consistency = torch.tensor(0.0, device=logits.device)
    loss_consistency_weighted = loss_consistency * symmetry_loss_weight
    loss_total = loss_predict + loss_consistency_weighted
    return {
        "total_loss": loss_total,
        "predict_loss": loss_predict,
        "consistency_loss": loss_consistency,
        "consistency_loss_weighted": loss_consistency_weighted,
    }


def apply_symmetry_prediction_postprocess(logits, batch_data):
    paired_indices = extract_symmetry_metric_pairs(batch_data)
    probs = F.softmax(logits, dim=1)
    preds = probs.argmax(dim=1).clone()
    confidences = probs.max(dim=1).values

    if len(paired_indices) == 0:
        return preds

    parent = list(range(logits.shape[0]))

    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(a, b):
        root_a = find(a)
        root_b = find(b)
        if root_a != root_b:
            parent[root_b] = root_a

    for src, dst in paired_indices:
        union(src, dst)

    components = {}
    for node in range(logits.shape[0]):
        components.setdefault(find(node), []).append(node)

    for nodes in components.values():
        if len(nodes) <= 1:
            continue
        best_node = max(nodes, key=lambda node: float(confidences[node].item()))
        component_pred = preds[best_node].clone()
        preds[nodes] = component_pred

    return preds


def extract_symmetry_metric_pairs(batch_data):
    if hasattr(batch_data, "symmetry_edge_index"):
        pair_edge_index = batch_data.symmetry_edge_index
        if pair_edge_index is not None and pair_edge_index.numel() > 0:
            pairs = []
            seen = set()
            for i in range(pair_edge_index.shape[1]):
                src = int(pair_edge_index[0, i].item())
                dst = int(pair_edge_index[1, i].item())
                if src == dst:
                    continue
                key = (min(src, dst), max(src, dst))
                if key in seen:
                    continue
                seen.add(key)
                pairs.append((src, dst))
            return pairs
    return extract_paired_nodes(batch_data)


def compute_symmetry_pair_metrics(labels, raw_preds, post_preds, pair_edge_index):
    if pair_edge_index is None or pair_edge_index.numel() == 0:
        return {
            "symmetry_pair_count": 0,
            "symmetry_face_count": 0,
            "symmetry_pair_agreement_count": 0,
            "symmetry_pair_correct_count": 0,
            "symmetry_pair_one_side_error_count": 0,
            "symmetry_pair_both_wrong_count": 0,
            "symmetry_postprocess_corrected_faces": 0,
            "symmetry_postprocess_harmed_faces": 0,
            "symmetry_postprocess_changed_faces": 0,
            "symmetry_face_correct_count": 0,
            "symmetry_pair_agreement_rate": 0.0,
            "symmetry_pair_correct_rate": 0.0,
            "symmetry_pair_one_side_error_rate": 0.0,
            "symmetry_pair_both_wrong_rate": 0.0,
            "symmetry_face_accuracy": 0.0,
            "symmetry_postprocess_net_gain": 0,
        }

    labels = labels.detach().cpu()
    raw_preds = raw_preds.detach().cpu()
    post_preds = post_preds.detach().cpu()
    seen = set()
    pairs = []
    for i in range(pair_edge_index.shape[1]):
        src = int(pair_edge_index[0, i].item())
        dst = int(pair_edge_index[1, i].item())
        if src == dst:
            continue
        key = (min(src, dst), max(src, dst))
        if key in seen:
            continue
        seen.add(key)
        pairs.append((src, dst))

    symmetry_nodes = sorted({node for pair in pairs for node in pair})
    pair_count = len(pairs)
    face_count = len(symmetry_nodes)
    agreement_count = 0
    pair_correct_count = 0
    one_side_error_count = 0
    both_wrong_count = 0

    for src, dst in pairs:
        src_correct = bool(raw_preds[src].item() == labels[src].item())
        dst_correct = bool(raw_preds[dst].item() == labels[dst].item())
        if raw_preds[src].item() == raw_preds[dst].item():
            agreement_count += 1
        if src_correct and dst_correct:
            pair_correct_count += 1
        elif src_correct != dst_correct:
            one_side_error_count += 1
        else:
            both_wrong_count += 1

    face_correct_count = sum(int(raw_preds[node].item() == labels[node].item()) for node in symmetry_nodes)
    raw_correct = raw_preds == labels
    post_correct = post_preds == labels
    corrected_faces = int((~raw_correct & post_correct).sum().item())
    harmed_faces = int((raw_correct & ~post_correct).sum().item())
    changed_faces = int((raw_preds != post_preds).sum().item())

    return {
        "symmetry_pair_count": pair_count,
        "symmetry_face_count": face_count,
        "symmetry_pair_agreement_count": agreement_count,
        "symmetry_pair_correct_count": pair_correct_count,
        "symmetry_pair_one_side_error_count": one_side_error_count,
        "symmetry_pair_both_wrong_count": both_wrong_count,
        "symmetry_postprocess_corrected_faces": corrected_faces,
        "symmetry_postprocess_harmed_faces": harmed_faces,
        "symmetry_postprocess_changed_faces": changed_faces,
        "symmetry_face_correct_count": face_correct_count,
        "symmetry_pair_agreement_rate": agreement_count / pair_count if pair_count else 0.0,
        "symmetry_pair_correct_rate": pair_correct_count / pair_count if pair_count else 0.0,
        "symmetry_pair_one_side_error_rate": one_side_error_count / pair_count if pair_count else 0.0,
        "symmetry_pair_both_wrong_rate": both_wrong_count / pair_count if pair_count else 0.0,
        "symmetry_face_accuracy": face_correct_count / face_count if face_count else 0.0,
        "symmetry_postprocess_net_gain": corrected_faces - harmed_faces,
    }


def empty_symmetry_metric_totals():
    return {
        "symmetry_pair_count": 0,
        "symmetry_face_count": 0,
        "symmetry_pair_agreement_count": 0,
        "symmetry_pair_correct_count": 0,
        "symmetry_pair_one_side_error_count": 0,
        "symmetry_pair_both_wrong_count": 0,
        "symmetry_postprocess_corrected_faces": 0,
        "symmetry_postprocess_harmed_faces": 0,
        "symmetry_postprocess_changed_faces": 0,
        "symmetry_face_correct_count": 0,
    }


def add_symmetry_metric_counts(total, metrics):
    for key in total:
        total[key] += int(metrics.get(key, 0))


def finalize_symmetry_metric_totals(total):
    pair_count = total["symmetry_pair_count"]
    face_count = total["symmetry_face_count"]
    return {
        **total,
        "symmetry_pair_agreement_rate": total["symmetry_pair_agreement_count"] / pair_count if pair_count else 0.0,
        "symmetry_pair_correct_rate": total["symmetry_pair_correct_count"] / pair_count if pair_count else 0.0,
        "symmetry_pair_one_side_error_rate": total["symmetry_pair_one_side_error_count"] / pair_count if pair_count else 0.0,
        "symmetry_pair_both_wrong_rate": total["symmetry_pair_both_wrong_count"] / pair_count if pair_count else 0.0,
        "symmetry_face_accuracy": total["symmetry_face_correct_count"] / face_count if face_count else 0.0,
        "symmetry_postprocess_net_gain": total["symmetry_postprocess_corrected_faces"]
        - total["symmetry_postprocess_harmed_faces"],
    }


def update_confusion_matrix(cm, labels, preds, class_num):
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    preds = np.asarray(preds, dtype=np.int64).reshape(-1)
    if labels.size == 0:
        return cm
    valid_mask = (
        (labels >= 0)
        & (labels < class_num)
        & (preds >= 0)
        & (preds < class_num)
    )
    labels = labels[valid_mask]
    preds = preds[valid_mask]
    if labels.size == 0:
        return cm
    flat_indices = labels * class_num + preds
    cm += np.bincount(flat_indices, minlength=class_num * class_num).reshape(class_num, class_num)
    return cm


def collect_metrics_from_confusion(cm, loss, class_num):
    total = cm.sum()
    overall_acc = float(np.trace(cm) / total) if total > 0 else 0.0

    class_totals = cm.sum(axis=1)
    valid_classes = class_totals > 0
    class_acc = np.zeros(class_num, dtype=np.float64)
    class_acc[valid_classes] = np.diag(cm)[valid_classes] / class_totals[valid_classes]
    mean_class_acc = float(class_acc[valid_classes].mean()) if valid_classes.any() else 0.0
    true_positive = np.diag(cm).astype(np.float64)
    false_positive = cm.sum(axis=0).astype(np.float64) - true_positive
    false_negative = cm.sum(axis=1).astype(np.float64) - true_positive
    f1_denominator = 2.0 * true_positive + false_positive + false_negative
    f1_per_class = np.zeros(class_num, dtype=np.float64)
    f1_valid = f1_denominator > 0
    f1_per_class[f1_valid] = (2.0 * true_positive[f1_valid]) / f1_denominator[f1_valid]
    macro_f1 = float(f1_per_class[f1_valid].mean()) if f1_valid.any() else 0.0

    return {
        "loss": float(loss),
        "overall_accuracy": overall_acc,
        "mean_class_accuracy": mean_class_acc,
        "f1_score": macro_f1,
        "confusion_matrix": cm.tolist(),
        "per_class_accuracy": class_acc.tolist(),
    }


def run_forward(encoder, classifier, batch_data):
    embeddings = encoder(
        batch_data.x1,
        batch_data.x2,
        batch_data.edge_attr1,
        batch_data.edge_attr2,
        batch_data.edge_index,
    )
    return embeddings, classifier(embeddings)


def train_one_epoch(
    encoder,
    classifier,
    optimizer_encoder,
    optimizer_classifier,
    loader,
    device,
    class_num,
    symmetry_loss_weight,
    class_weights=None,
    label_smoothing=0.0,
    consistency_target="logits",
    max_grad_norm=1.0,
    max_batches=0,
):
    encoder.train()
    classifier.train()

    confusion = np.zeros((class_num, class_num), dtype=np.int64)
    total_loss = 0.0
    total_predict_loss = 0.0
    total_consistency_loss = 0.0
    total_nodes = 0
    optimizer_steps = 0

    for batch_index, batch_data in enumerate(loader):
        if max_batches and batch_index >= max_batches:
            break
        batch_data = batch_data.to(device)
        optimizer_encoder.zero_grad()
        optimizer_classifier.zero_grad()

        embeddings, logits = run_forward(encoder, classifier, batch_data)
        loss_components = compute_loss_components(
            logits,
            embeddings,
            batch_data,
            use_consistency_loss=True,
            symmetry_loss_weight=symmetry_loss_weight,
            class_weights=class_weights,
            label_smoothing=label_smoothing,
            consistency_target=consistency_target,
        )
        loss = loss_components["total_loss"]
        loss.backward()
        if max_grad_norm and max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), max_grad_norm)
            torch.nn.utils.clip_grad_norm_(classifier.parameters(), max_grad_norm)

        optimizer_encoder.step()
        optimizer_classifier.step()
        optimizer_steps += 1

        node_count = int(batch_data.y.numel())
        total_loss += float(loss.item()) * node_count
        total_predict_loss += float(loss_components["predict_loss"].item()) * node_count
        total_consistency_loss += float(loss_components["consistency_loss"].item()) * node_count
        total_nodes += node_count

        preds = logits.argmax(dim=1).detach().cpu().numpy()
        labels = batch_data.y.detach().cpu().numpy()
        update_confusion_matrix(confusion, labels, preds, class_num)

    avg_loss = total_loss / total_nodes if total_nodes > 0 else 0.0
    metrics = collect_metrics_from_confusion(confusion, avg_loss, class_num)
    metrics["predict_loss"] = total_predict_loss / total_nodes if total_nodes > 0 else 0.0
    metrics["consistency_loss"] = total_consistency_loss / total_nodes if total_nodes > 0 else 0.0
    metrics["consistency_loss_weighted"] = metrics["consistency_loss"] * symmetry_loss_weight
    metrics["total_loss"] = metrics["loss"]
    metrics["optimizer_steps"] = optimizer_steps
    return metrics


@torch.no_grad()
def evaluate(
    encoder,
    classifier,
    loader,
    device,
    class_num,
    use_consistency_loss=False,
    symmetry_loss_weight=1.0,
    class_weights=None,
    label_smoothing=0.0,
    consistency_target="logits",
    use_symmetry_postprocess=False,
    max_batches=0,
):
    encoder.eval()
    classifier.eval()

    confusion = np.zeros((class_num, class_num), dtype=np.int64)
    total_loss = 0.0
    total_predict_loss = 0.0
    total_consistency_loss = 0.0
    total_nodes = 0
    symmetry_metric_totals = empty_symmetry_metric_totals()

    for batch_index, batch_data in enumerate(loader):
        if max_batches and batch_index >= max_batches:
            break
        batch_data = batch_data.to(device)
        embeddings, logits = run_forward(encoder, classifier, batch_data)
        loss_components = compute_loss_components(
            logits,
            embeddings,
            batch_data,
            use_consistency_loss=use_consistency_loss,
            symmetry_loss_weight=symmetry_loss_weight,
            class_weights=class_weights,
            label_smoothing=label_smoothing,
            consistency_target=consistency_target,
        )
        loss = loss_components["total_loss"]

        node_count = int(batch_data.y.numel())
        total_loss += float(loss.item()) * node_count
        total_predict_loss += float(loss_components["predict_loss"].item()) * node_count
        total_consistency_loss += float(loss_components["consistency_loss"].item()) * node_count
        total_nodes += node_count

        raw_preds_tensor = logits.argmax(dim=1)
        if use_symmetry_postprocess:
            preds_tensor = apply_symmetry_prediction_postprocess(logits, batch_data)
        else:
            preds_tensor = raw_preds_tensor

        if hasattr(batch_data, "symmetry_edge_index"):
            symmetry_metrics = compute_symmetry_pair_metrics(
                batch_data.y,
                raw_preds_tensor,
                preds_tensor,
                batch_data.symmetry_edge_index,
            )
            add_symmetry_metric_counts(symmetry_metric_totals, symmetry_metrics)

        preds = preds_tensor.detach().cpu().numpy()
        labels = batch_data.y.detach().cpu().numpy()
        update_confusion_matrix(confusion, labels, preds, class_num)

    avg_loss = total_loss / total_nodes if total_nodes > 0 else 0.0
    metrics = collect_metrics_from_confusion(confusion, avg_loss, class_num)
    metrics["predict_loss"] = total_predict_loss / total_nodes if total_nodes > 0 else 0.0
    metrics["consistency_loss"] = total_consistency_loss / total_nodes if total_nodes > 0 else 0.0
    metrics["consistency_loss_weighted"] = metrics["consistency_loss"] * symmetry_loss_weight
    metrics["total_loss"] = metrics["loss"]
    metrics.update(finalize_symmetry_metric_totals(symmetry_metric_totals))
    metrics["symmetry_postprocess"] = bool(use_symmetry_postprocess)
    return metrics


def save_epoch_metrics_csv(path, history):
    fieldnames = [
        "epoch",
        "train_loss",
        "train_predict_loss",
        "train_consistency_loss",
        "train_consistency_loss_weighted",
        "train_overall_accuracy",
        "train_mean_class_accuracy",
        "train_f1_score",
        "train_online_loss",
        "train_online_predict_loss",
        "train_online_consistency_loss",
        "train_online_consistency_loss_weighted",
        "train_online_overall_accuracy",
        "train_online_mean_class_accuracy",
        "train_online_f1_score",
        "train_eval_loss",
        "train_eval_predict_loss",
        "train_eval_consistency_loss",
        "train_eval_consistency_loss_weighted",
        "train_eval_overall_accuracy",
        "train_eval_mean_class_accuracy",
        "train_eval_f1_score",
        "train_eval_symmetry_face_accuracy",
        "train_eval_symmetry_pair_agreement_rate",
        "train_eval_symmetry_pair_correct_rate",
        "train_eval_symmetry_pair_one_side_error_rate",
        "val_loss",
        "val_predict_loss",
        "val_consistency_loss",
        "val_consistency_loss_weighted",
        "val_overall_accuracy",
        "val_mean_class_accuracy",
        "val_f1_score",
        "val_symmetry_face_accuracy",
        "val_symmetry_pair_agreement_rate",
        "val_symmetry_pair_correct_rate",
        "val_symmetry_pair_one_side_error_rate",
        "effective_symmetry_loss_weight",
        "learning_rate",
        "train_optimizer_steps",
        "train_time_sec",
        "train_eval_time_sec",
        "val_time_sec",
        "epoch_time_sec",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in history:
            writer.writerow({name: row.get(name) for name in fieldnames})


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_history(path):
    if not path.exists():
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as error:
        print(
            f"Warning: failed to read {path}: {error}. "
            "Resume will recover history from latest_checkpoint.pth when available.",
            flush=True,
        )
        return []


def compute_time_min_sec(start_time):
    elapsed_time = time.time() - start_time
    elapsed_minutes = int(elapsed_time // 60)
    elapsed_seconds = int(elapsed_time % 60)
    return elapsed_minutes, elapsed_seconds


def format_duration(seconds):
    seconds = max(0, int(round(float(seconds))))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours} h {minutes} min {seconds} sec"
    return f"{minutes} min {seconds} sec"


def build_loader(file_path, batch_size, shuffle, num_workers, pin_memory, face_made_fea_dim, safe_dataloader=True):
    dataset = H5Dataset(file_path, face_made_fea_dim=face_made_fea_dim)
    actual_num_workers = int(num_workers)
    if safe_dataloader and os.name == "nt" and actual_num_workers > 0:
        print(
            "Windows safe DataLoader mode: forcing num_workers=0 to avoid shared file mapping error 1455.",
            flush=True,
        )
        actual_num_workers = 0
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=Batch.from_data_list,
        num_workers=actual_num_workers,
        pin_memory=pin_memory,
        persistent_workers=actual_num_workers > 0,
    )
    return dataset, loader


def resolve_h5_paths(data_root):
    data_root = Path(data_root)
    train_path = data_root / "train.h5"
    val_path = data_root / "validate.h5"
    if not val_path.exists():
        val_path = data_root / "val.h5"
    test_path = data_root / "test.h5"

    missing = [str(path) for path in [train_path, val_path, test_path] if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing H5 files: {missing}")

    return str(train_path), str(val_path), str(test_path)


def validate_h5_splits(paths, label_class_num):
    split_keys = {}
    split_stats = {}
    total_virtual_edges = 0
    for split, file_path in zip(("train", "val", "test"), paths):
        with h5py.File(file_path, "r") as hf:
            keys = set(hf.keys())
            if not keys:
                raise RuntimeError(f"Full Model {split} split is empty: {file_path}")
            face_count = 0
            virtual_edge_count = 0
            for key in keys:
                group = hf[key]
                labels = np.asarray(group["Face_labels"])
                edges = np.asarray(group["Edges_vector"])
                if labels.size == 0 or labels.min() < 0 or labels.max() >= label_class_num:
                    raise RuntimeError(f"Invalid face labels in {file_path}, group {key}")
                face_count += int(labels.size)
                if edges.size and edges.ndim == 2:
                    virtual_edge_count += int(np.count_nonzero(edges[:, -1] == -1))
            split_keys[split] = keys
            split_stats[split] = {
                "models": len(keys),
                "faces": face_count,
                "symmetry_virtual_edges": virtual_edge_count,
            }
            total_virtual_edges += virtual_edge_count
    overlaps = {
        "train_val": sorted(split_keys["train"] & split_keys["val"]),
        "train_test": sorted(split_keys["train"] & split_keys["test"]),
        "val_test": sorted(split_keys["val"] & split_keys["test"]),
    }
    if any(overlaps.values()):
        raise RuntimeError(f"Full Model data leakage detected between splits: {overlaps}")
    if total_virtual_edges == 0:
        raise RuntimeError("Full Model dataset contains no symmetry virtual edges.")
    return split_stats


def compute_label_counts(h5_path, label_class_num):
    counts = np.zeros(label_class_num, dtype=np.int64)
    with h5py.File(h5_path, "r") as h5_file:
        for key in h5_file.keys():
            labels = np.asarray(h5_file[key].get("Face_labels"), dtype=np.int64)
            counts += np.bincount(labels, minlength=label_class_num)[:label_class_num]
    return counts


def make_class_weight_tensor(counts, power, max_weight, device):
    counts = np.asarray(counts, dtype=np.float64)
    nonzero = counts > 0
    weights = np.ones_like(counts, dtype=np.float64)
    mean_count = counts[nonzero].mean() if nonzero.any() else 1.0
    weights[nonzero] = np.power(mean_count / counts[nonzero], float(power))
    if max_weight and max_weight > 0:
        weights = np.clip(weights, 1.0 / float(max_weight), float(max_weight))
    weights = weights / weights[nonzero].mean() if nonzero.any() else weights
    return torch.tensor(weights, dtype=torch.float32, device=device)


def effective_symmetry_loss_weight(base_weight, epoch, warmup_epochs):
    if base_weight <= 0:
        return 0.0
    if warmup_epochs <= 0:
        return float(base_weight)
    progress = min(1.0, max(0.0, float(epoch + 1) / float(warmup_epochs)))
    return float(base_weight) * progress


def compute_dataset_signature(paths):
    records = []
    for file_path in paths:
        path = Path(file_path)
        stat = path.stat()
        records.append((str(path.resolve()), stat.st_size, stat.st_mtime_ns))
    payload = json.dumps(records, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def validate_resume_protocol(checkpoint, args, dataset_signature):
    saved_args = checkpoint.get("args", {})
    for name in (
        "lr",
        "weight_decay",
        "batch_size",
        "symmetry_loss_weight",
        "face_made_fea_dim",
        "face_grid_dim",
        "face_auto_fea_dim",
        "edge_made_fea_dim",
        "edge_grid_dim",
        "edge_auto_fea_dim",
        "GAT_hidden_dim",
        "num_layers",
        "GAT_heads",
        "graph_dropout",
        "attention_dropout",
        "jk_residual_alpha",
        "use_grad_checkpoint",
        "classifier_hidden_dim",
        "classifier_dropout",
        "max_grad_norm",
        "consistency_target",
        "label_smoothing",
        "use_class_balanced_loss",
        "class_weight_power",
        "class_weight_max",
        "label_class_num",
    ):
        if saved_args.get(name) != getattr(args, name):
            raise RuntimeError(
                f"Cannot resume with a different {name}: checkpoint={saved_args.get(name)}, "
                f"current={getattr(args, name)}."
            )
    if checkpoint.get("dataset_signature") != dataset_signature:
        raise RuntimeError(
            "Cannot resume because the Full Model dataset has changed. "
            "Use --overwrite_output to start a fresh run on the new dataset."
        )


def read_saved_dataset_signature(run_dir):
    dataset_paths_path = Path(run_dir) / "dataset_paths.json"
    if not dataset_paths_path.exists():
        return None
    try:
        with dataset_paths_path.open("r", encoding="utf-8") as handle:
            return json.load(handle).get("dataset_signature")
    except (OSError, ValueError, TypeError):
        return None


def archive_stale_run(run_dir):
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    archived_run_dir = run_dir.with_name(f"{run_dir.name}_stale_dataset_{timestamp}")
    suffix = 1
    while archived_run_dir.exists():
        archived_run_dir = run_dir.with_name(
            f"{run_dir.name}_stale_dataset_{timestamp}_{suffix}"
        )
        suffix += 1
    run_dir.rename(archived_run_dir)
    print(f"Dataset changed; archived the previous run at {archived_run_dir}.")
    return archived_run_dir


def resolve_run_mode(run_dir, args, dataset_signature):
    latest_checkpoint_path = run_dir / "latest_checkpoint.pth"
    if args.resume and args.overwrite_output:
        raise ValueError("--resume and --overwrite_output cannot be used together.")
    if args.resume:
        if not latest_checkpoint_path.exists():
            raise FileNotFoundError(f"Resume requested, but checkpoint not found: {latest_checkpoint_path}")
    elif run_dir.exists() and args.overwrite_output:
        shutil.rmtree(run_dir)
    elif run_dir.exists() and latest_checkpoint_path.exists():
        saved_signature = read_saved_dataset_signature(run_dir)
        if saved_signature != dataset_signature:
            archive_stale_run(run_dir)
        else:
            args.resume = True
            print(f"Existing interrupted run detected; automatically resuming from {latest_checkpoint_path}.")
    elif run_dir.exists():
        raise FileExistsError(
            f"Run directory exists but has no latest checkpoint: {run_dir}. "
            "Use --overwrite_output to start a fresh run, or choose another experiment name."
        )
    run_dir.mkdir(parents=True, exist_ok=True)


def format_train_ratio_tag(train_ratio):
    return f"train{int(round(train_ratio * 100))}"


def parse_train_ratios(ratios_text):
    ratios = []
    for raw in ratios_text.split(","):
        value = raw.strip()
        if not value:
            continue
        ratio = float(value)
        if ratio <= 0.0 or ratio > 1.0:
            raise ValueError(f"Train ratio must be in (0, 1], got {ratio}")
        ratios.append(ratio)
    if not ratios:
        raise ValueError("No valid train ratios were provided.")
    return ratios


def ensure_not_low_data_subset_source(source_root):
    source_root = Path(source_root)
    manifest_path = source_root / "low_data_split.json"
    if manifest_path.exists():
        raise RuntimeError(
            "Refusing to build a low-data subset from an existing low-data subset: "
            f"{source_root}. Use the original with_symmetry_prior H5 dataset as the source root."
        )


def copy_h5_subset(source_path, target_path, train_ratio, seed, overwrite):
    source_path = Path(source_path)
    target_path = Path(target_path)
    if target_path.exists() and not overwrite:
        source_stat = source_path.stat()
        with h5py.File(target_path, "r") as existing:
            current = (
                str(existing.attrs.get("source_h5", "")) == str(source_path)
                and float(existing.attrs.get("train_ratio", -1.0)) == float(train_ratio)
                and int(existing.attrs.get("seed", -1)) == int(seed)
                and int(existing.attrs.get("source_size", -1)) == int(source_stat.st_size)
                and int(existing.attrs.get("source_mtime_ns", -1)) == int(source_stat.st_mtime_ns)
            )
        if current:
            return
    if target_path.exists():
        target_path.unlink()

    source_stat = source_path.stat()
    with h5py.File(source_path, "r") as src:
        keys = sorted(src.keys())
        rng = random.Random(seed)
        rng.shuffle(keys)
        subset_count = max(1, int(len(keys) * train_ratio))
        selected_keys = sorted(keys[:subset_count])

        target_path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(target_path, "w") as dst:
            for key in selected_keys:
                src.copy(key, dst)
            dst.attrs["source_h5"] = str(source_path)
            dst.attrs["train_ratio"] = train_ratio
            dst.attrs["seed"] = seed
            dst.attrs["selected_count"] = subset_count
            dst.attrs["source_count"] = len(keys)
            dst.attrs["source_size"] = source_stat.st_size
            dst.attrs["source_mtime_ns"] = source_stat.st_mtime_ns


def copy_h5_file_if_needed(source_path, target_path, overwrite):
    source_path = Path(source_path)
    target_path = Path(target_path)
    should_copy = overwrite or not target_path.exists()
    if target_path.exists() and not should_copy:
        source_stat = source_path.stat()
        target_stat = target_path.stat()
        should_copy = (
            target_stat.st_size != source_stat.st_size
            or int(target_stat.st_mtime_ns) != int(source_stat.st_mtime_ns)
        )
    if should_copy:
        if target_path.exists():
            target_path.unlink()
        shutil.copy2(source_path, target_path)


def prepare_low_data_root(source_root, output_root, train_ratio, seed, overwrite):
    source_root = Path(source_root)
    ensure_not_low_data_subset_source(source_root)
    output_root = Path(output_root)
    train_path, val_path, test_path = resolve_h5_paths(source_root)
    ratio_tag = format_train_ratio_tag(train_ratio)
    target_root = output_root / f"{source_root.name}_{ratio_tag}_seed{seed}"
    target_root.mkdir(parents=True, exist_ok=True)

    copy_h5_subset(train_path, target_root / "train.h5", train_ratio, seed, overwrite)
    for source_file, target_name in ((val_path, "validate.h5"), (test_path, "test.h5")):
        target_path = target_root / target_name
        copy_h5_file_if_needed(source_file, target_path, overwrite)

    save_json(
        target_root / "low_data_split.json",
        {
            "source_root": str(source_root),
            "target_root": str(target_root),
            "train_ratio": train_ratio,
            "seed": seed,
            "train_h5": str(target_root / "train.h5"),
            "val_h5": str(target_root / "validate.h5"),
            "test_h5": str(target_root / "test.h5"),
        },
    )
    return target_root


def resolve_low_data_run_state(run_dir, expected_dataset_signature=None):
    run_dir = Path(run_dir)
    if expected_dataset_signature is not None and run_dir.exists():
        dataset_paths_path = run_dir / "dataset_paths.json"
        if not dataset_paths_path.exists():
            return "fresh"
        with dataset_paths_path.open("r", encoding="utf-8") as handle:
            saved_dataset = json.load(handle)
        if saved_dataset.get("dataset_signature") != expected_dataset_signature:
            return "fresh"
    summary_path = run_dir / "summary.json"
    if summary_path.exists():
        return "complete"
    if (run_dir / "latest_checkpoint.pth").exists():
        return "resume"
    return "fresh"


def run_low_data_command(base_cmd, run_dir, expected_dataset_signature):
    run_dir = Path(run_dir)
    state = resolve_low_data_run_state(
        run_dir,
        expected_dataset_signature,
    )
    if state == "complete":
        print(f"Skipping completed low-data experiment: {run_dir.name}", flush=True)
        return
    cmd = list(base_cmd)
    if state == "resume":
        cmd.append("--resume")
    else:
        cmd.append("--overwrite_output")
    print(f"Launching {run_dir.name}: state={state}", flush=True)
    result = subprocess.run(cmd, cwd=str(Path(__file__).resolve().parent))
    if result.returncode != 0:
        raise RuntimeError(f"Low-data Full Model experiment failed: {run_dir.name}, exit code={result.returncode}")


def run_low_data_full_model_experiments(args):
    source_root = Path(args.small_data_root if args.test_dataset else args.full_data_root)
    train_ratios = parse_train_ratios(args.low_data_train_ratios)
    low_data_root = Path(args.low_data_dataset_root)
    script_path = Path(__file__).resolve()

    print("Running low-data Full Model experiments sequentially.", flush=True)
    print(f"Train ratios: {', '.join(format_train_ratio_tag(ratio) for ratio in train_ratios)}", flush=True)
    print(f"Epochs: {args.low_data_epochs}; batch size: {args.low_data_batch_size}", flush=True)

    for train_ratio in train_ratios:
        ratio_tag = format_train_ratio_tag(train_ratio)
        data_root = prepare_low_data_root(
            source_root,
            low_data_root,
            train_ratio,
            args.seed,
            args.overwrite_low_data_h5,
        )
        h5_paths = resolve_h5_paths(data_root)
        expected_dataset_signature = compute_dataset_signature(h5_paths)
        experiment_name = f"{args.low_data_experiment_prefix}_{ratio_tag}"
        run_dir = Path(args.output_root) / args.dataset / f"{experiment_name}_seed{args.seed}"
        base_cmd = [
            sys.executable,
            str(script_path),
            "--test_dataset",
            "--small_data_root", str(data_root),
            "--seed", str(args.seed),
            "--epochs", str(args.low_data_epochs),
            "--lr", str(args.lr),
            "--weight_decay", str(args.weight_decay),
            "--batch_size", str(args.low_data_batch_size),
            "--num_workers", str(args.num_workers),
            "--max_train_batches", str(args.max_train_batches),
            "--max_eval_batches", str(args.max_eval_batches),
            "--face_made_fea_dim", str(args.face_made_fea_dim),
            "--face_grid_dim", str(args.face_grid_dim),
            "--face_auto_fea_dim", str(args.face_auto_fea_dim),
            "--edge_made_fea_dim", str(args.edge_made_fea_dim),
            "--edge_grid_dim", str(args.edge_grid_dim),
            "--edge_auto_fea_dim", str(args.edge_auto_fea_dim),
            "--GAT_hidden_dim", str(args.GAT_hidden_dim),
            "--num_layers", str(args.num_layers),
            "--GAT_heads", str(args.GAT_heads),
            "--graph_dropout", str(args.graph_dropout),
            "--attention_dropout", str(args.attention_dropout),
            "--jk_residual_alpha", str(args.jk_residual_alpha),
            "--classifier_hidden_dim", str(args.classifier_hidden_dim),
            "--classifier_dropout", str(args.classifier_dropout),
            "--max_grad_norm", str(args.max_grad_norm),
            "--dataset", args.dataset,
            "--experiment_name", experiment_name,
            "--label_class_num", str(args.label_class_num),
            "--selection_metric", args.selection_metric,
            "--output_root", args.output_root,
            "--symmetry_loss_weight", str(args.symmetry_loss_weight),
            "--symmetry_loss_warmup_epochs", str(args.symmetry_loss_warmup_epochs),
            "--consistency_target", args.consistency_target,
            "--label_smoothing", str(args.label_smoothing),
            "--class_weight_power", str(args.class_weight_power),
            "--class_weight_max", str(args.class_weight_max),
            "--use_symmetry_test_postprocess",
        ]
        if args.use_class_balanced_loss:
            base_cmd.append("--use_class_balanced_loss")
        else:
            base_cmd.append("--disable_class_balanced_loss")
        if not args.safe_dataloader:
            base_cmd.append("--use_multiprocess_dataloader")
        if args.use_grad_checkpoint:
            base_cmd.append("--use_grad_checkpoint")
        if args.pin_memory:
            base_cmd.append("--pin_memory")
        if args.skip_train_eval_metrics:
            base_cmd.append("--skip_train_eval_metrics")
        else:
            base_cmd.append("--run_train_eval_metrics")
        print(f"\n===== Full Model low-data {ratio_tag} =====", flush=True)
        run_low_data_command(base_cmd, run_dir, expected_dataset_signature)

    print("\nAll low-data Full Model experiments finished.", flush=True)


def parse_five_seed_values(seed_text, base_seed):
    if seed_text:
        seeds = [int(item.strip()) for item in seed_text.split(",") if item.strip()]
    else:
        seeds = [int(base_seed) + offset for offset in range(5)]
    if len(seeds) != 5:
        raise ValueError(f"--run_five_seeds requires exactly 5 seeds, got {len(seeds)}: {seeds}")
    if len(set(seeds)) != 5:
        raise ValueError(f"--run_five_seeds requires 5 different seeds, got {seeds}")
    return seeds


def build_five_seed_single_run_command(args, seed):
    script_path = Path(__file__).resolve()
    command = [
        sys.executable,
        str(script_path),
        "--seed", str(seed),
        "--epochs", str(args.epochs),
        "--lr", str(args.lr),
        "--weight_decay", str(args.weight_decay),
        "--symmetry_loss_weight", str(args.symmetry_loss_weight),
        "--symmetry_loss_warmup_epochs", str(args.symmetry_loss_warmup_epochs),
        "--consistency_target", args.consistency_target,
        "--label_smoothing", str(args.label_smoothing),
        "--class_weight_power", str(args.class_weight_power),
        "--class_weight_max", str(args.class_weight_max),
        "--batch_size", str(args.batch_size),
        "--num_workers", str(args.num_workers),
        "--max_train_batches", str(args.max_train_batches),
        "--max_eval_batches", str(args.max_eval_batches),
        "--face_made_fea_dim", str(args.face_made_fea_dim),
        "--face_grid_dim", str(args.face_grid_dim),
        "--face_auto_fea_dim", str(args.face_auto_fea_dim),
        "--edge_made_fea_dim", str(args.edge_made_fea_dim),
        "--edge_grid_dim", str(args.edge_grid_dim),
        "--edge_auto_fea_dim", str(args.edge_auto_fea_dim),
        "--GAT_hidden_dim", str(args.GAT_hidden_dim),
        "--num_layers", str(args.num_layers),
        "--GAT_heads", str(args.GAT_heads),
        "--graph_dropout", str(args.graph_dropout),
        "--attention_dropout", str(args.attention_dropout),
        "--jk_residual_alpha", str(args.jk_residual_alpha),
        "--classifier_hidden_dim", str(args.classifier_hidden_dim),
        "--classifier_dropout", str(args.classifier_dropout),
        "--max_grad_norm", str(args.max_grad_norm),
        "--dataset", args.dataset,
        "--experiment_name", args.experiment_name,
        "--label_class_num", str(args.label_class_num),
        "--selection_metric", args.selection_metric,
        "--output_root", args.output_root,
        "--small_data_root", args.small_data_root,
        "--full_data_root", args.full_data_root,
    ]
    if args.use_class_balanced_loss:
        command.append("--use_class_balanced_loss")
    else:
        command.append("--disable_class_balanced_loss")
    if not args.safe_dataloader:
        command.append("--use_multiprocess_dataloader")
    if args.use_grad_checkpoint:
        command.append("--use_grad_checkpoint")
    command.append("--test_dataset" if args.test_dataset else "--full_dataset")
    if args.pin_memory:
        command.append("--pin_memory")
    if args.skip_train_eval_metrics:
        command.append("--skip_train_eval_metrics")
    else:
        command.append("--run_train_eval_metrics")
    if args.use_symmetry_test_postprocess:
        command.append("--use_symmetry_test_postprocess")
    return command


def write_five_seed_summary(args, seeds):
    summary_dir = Path(args.output_root) / args.dataset / f"{args.experiment_name}_five_seed_summary"
    summary_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for seed in seeds:
        run_dir = Path(args.output_root) / args.dataset / f"{args.experiment_name}_seed{seed}"
        summary_path = run_dir / "summary.json"
        if not summary_path.exists():
            raise FileNotFoundError(f"Missing seed summary after training: {summary_path}")
        with summary_path.open("r", encoding="utf-8") as handle:
            summary = json.load(handle)
        test_metrics = summary["test_metrics"]
        model_size = summary.get("model_size", {})
        rows.append(
            {
                "seed": seed,
                "run_dir": str(run_dir),
                "best_epoch": summary.get("best_epoch"),
                "best_val_score": summary.get("best_val_score"),
                "full_model_trainable_parameters": model_size.get("full_model_trainable_parameters"),
                "parameter_ratio_to_sheetmetalnet": model_size.get("parameter_ratio_to_sheetmetalnet"),
                "test_loss": test_metrics.get("loss"),
                "test_predict_loss": test_metrics.get("predict_loss"),
                "test_consistency_loss": test_metrics.get("consistency_loss"),
                "test_consistency_loss_weighted": test_metrics.get("consistency_loss_weighted"),
                "test_overall_accuracy": test_metrics.get("overall_accuracy"),
                "test_mean_class_accuracy": test_metrics.get("mean_class_accuracy"),
                "test_f1_score": test_metrics.get("f1_score"),
                "test_symmetry_face_accuracy": test_metrics.get("symmetry_face_accuracy"),
                "test_symmetry_pair_agreement_rate": test_metrics.get("symmetry_pair_agreement_rate"),
                "test_symmetry_pair_correct_rate": test_metrics.get("symmetry_pair_correct_rate"),
                "test_symmetry_pair_one_side_error_rate": test_metrics.get("symmetry_pair_one_side_error_rate"),
            }
        )

    metric_names = [
        "test_loss",
        "test_predict_loss",
        "test_consistency_loss",
        "test_consistency_loss_weighted",
        "test_overall_accuracy",
        "test_mean_class_accuracy",
        "test_f1_score",
        "test_symmetry_face_accuracy",
        "test_symmetry_pair_agreement_rate",
        "test_symmetry_pair_correct_rate",
        "test_symmetry_pair_one_side_error_rate",
        "best_val_score",
    ]
    aggregate = {}
    for metric_name in metric_names:
        values = [row.get(metric_name) for row in rows]
        values = [float(value) for value in values if value is not None]
        if not values:
            continue
        values_array = np.asarray(values, dtype=np.float64)
        std_value = float(values_array.std(ddof=1)) if values_array.size > 1 else 0.0
        aggregate[metric_name] = {
            "mean": float(values_array.mean()),
            "std": std_value,
            "mean_pm_std": "{:.6f} +/- {:.6f}".format(float(values_array.mean()), std_value),
            "values": values_array.tolist(),
        }

    fieldnames = [
        "seed",
        "run_dir",
        "best_epoch",
        "best_val_score",
        "full_model_trainable_parameters",
        "parameter_ratio_to_sheetmetalnet",
        "test_loss",
        "test_predict_loss",
        "test_consistency_loss",
        "test_consistency_loss_weighted",
        "test_overall_accuracy",
        "test_mean_class_accuracy",
        "test_f1_score",
        "test_symmetry_face_accuracy",
        "test_symmetry_pair_agreement_rate",
        "test_symmetry_pair_correct_rate",
        "test_symmetry_pair_one_side_error_rate",
    ]
    csv_path = summary_dir / "five_seed_test_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary_payload = {
        "experiment_name": args.experiment_name,
        "dataset": args.dataset,
        "data_root": args.small_data_root if args.test_dataset else args.full_data_root,
        "output_root": args.output_root,
        "seeds": seeds,
        "runs": rows,
        "aggregate": aggregate,
        "report_metrics": {
            "OA": aggregate["test_overall_accuracy"]["mean_pm_std"],
            "MCA": aggregate["test_mean_class_accuracy"]["mean_pm_std"],
            "F1": aggregate["test_f1_score"]["mean_pm_std"],
            "loss": aggregate["test_loss"]["mean_pm_std"],
        },
    }
    json_path = summary_dir / "five_seed_test_metrics_summary.json"
    save_json(json_path, summary_payload)
    print(f"\nFive-seed summary saved to {json_path}", flush=True)
    print(f"Five-seed CSV saved to {csv_path}", flush=True)
    print(
        "Five-seed Test OA: {OA}; MCA: {MCA}; F1: {F1}; loss: {loss}".format(
            **summary_payload["report_metrics"]
        ),
        flush=True,
    )
    return summary_payload


def run_five_seed_experiments(args):
    seeds = parse_five_seed_values(args.five_seed_values, args.seed)
    data_root = args.small_data_root if args.test_dataset else args.full_data_root
    h5_paths = resolve_h5_paths(data_root)
    expected_dataset_signature = compute_dataset_signature(h5_paths)

    print("Running Full Model five-seed comparison.", flush=True)
    print(f"Seeds: {seeds}", flush=True)
    print(f"Data root: {data_root}", flush=True)
    for index, seed in enumerate(seeds, start=1):
        run_dir = Path(args.output_root) / args.dataset / f"{args.experiment_name}_seed{seed}"
        state = resolve_low_data_run_state(
            run_dir,
            expected_dataset_signature,
        )
        if state == "complete":
            print(f"\n===== Full Model seed {seed} ({index}/5): complete, skipping training =====", flush=True)
            continue
        command = build_five_seed_single_run_command(args, seed)
        if state == "resume":
            command.append("--resume")
        elif args.overwrite_output:
            command.append("--overwrite_output")

        print(f"\n===== Full Model seed {seed} ({index}/5): state={state} =====", flush=True)
        result = subprocess.run(command, cwd=str(Path(__file__).resolve().parent))
        if result.returncode != 0:
            raise RuntimeError(f"Full Model seed {seed} failed with exit code {result.returncode}")
    return write_five_seed_summary(args, seeds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1234, help="Random seed.")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs to train.")
    parser.add_argument("--lr", type=float, default=5e-4, help="Initial learning rate.")
    parser.add_argument("--weight_decay", type=float, default=5e-4, help="Weight decay.")
    parser.add_argument(
        "--symmetry_loss_weight",
        type=float,
        default=0.2,
        help="Weight for the symmetry consistency loss.",
    )
    parser.add_argument("--symmetry_loss_warmup_epochs", type=int, default=10)
    parser.add_argument(
        "--consistency_target",
        choices=["logits", "embedding"],
        default="logits",
        help="Use a softer logits-level symmetry consistency by default.",
    )
    parser.add_argument("--label_smoothing", type=float, default=0.02)
    parser.add_argument("--use_class_balanced_loss", action="store_true", default=True)
    parser.add_argument(
        "--disable_class_balanced_loss",
        action="store_false",
        dest="use_class_balanced_loss",
    )
    parser.add_argument("--class_weight_power", type=float, default=0.5)
    parser.add_argument("--class_weight_max", type=float, default=3.0)
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size.")
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader worker processes.")
    parser.add_argument(
        "--safe_dataloader",
        action="store_true",
        default=True,
        help="On Windows, force num_workers=0 to avoid PyTorch shared file mapping error 1455.",
    )
    parser.add_argument(
        "--use_multiprocess_dataloader",
        action="store_false",
        dest="safe_dataloader",
        help="Allow DataLoader workers on Windows. Faster sometimes, but may hit error 1455.",
    )
    parser.add_argument("--pin_memory", action="store_true", help="Use pinned host memory for CUDA transfer.")
    parser.add_argument("--max_train_batches", type=int, default=0, help="Debug only. 0 means no limit.")
    parser.add_argument("--max_eval_batches", type=int, default=0, help="Debug only. 0 means no limit.")
    parser.add_argument(
        "--skip_train_eval_metrics",
        action="store_true",
        default=True,
        help="Skip the extra eval-mode pass on the training set after each epoch.",
    )
    parser.add_argument(
        "--run_train_eval_metrics",
        action="store_false",
        dest="skip_train_eval_metrics",
        help="Run the extra eval-mode pass on the training set after each epoch.",
    )

    parser.add_argument("--face_made_fea_dim", type=int, default=ENHANCED_FACE_MADE_FEA_DIM)
    parser.add_argument("--face_grid_dim", type=int, default=7)
    parser.add_argument("--face_auto_fea_dim", type=int, default=16)
    parser.add_argument("--edge_made_fea_dim", type=int, default=8)
    parser.add_argument("--edge_grid_dim", type=int, default=12)
    parser.add_argument("--edge_auto_fea_dim", type=int, default=16)
    parser.add_argument("--GAT_hidden_dim", type=int, default=64)
    parser.add_argument("--num_layers", type=int, default=6)
    parser.add_argument("--GAT_heads", type=int, default=2)
    parser.add_argument("--graph_dropout", type=float, default=0.15)
    parser.add_argument("--attention_dropout", type=float, default=0.05)
    parser.add_argument(
        "--jk_residual_alpha",
        type=float,
        default=0.25,
        help="No-parameter residual Jumping-Knowledge mean blend for EdgeEnhancedGAT layers.",
    )
    parser.add_argument(
        "--use_grad_checkpoint",
        action="store_true",
        default=False,
        help="Use DeepGCNLayer gradient checkpointing. Disabled by default for RTX 50-series stability.",
    )
    parser.add_argument("--classifier_hidden_dim", type=int, default=64)
    parser.add_argument("--classifier_dropout", type=float, default=0.2)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)

    parser.add_argument("--dataset", default="sheet_metal")
    parser.add_argument("--experiment_name", default="full_model_edgegat_jk025_bisym_10k_edgecount")
    parser.add_argument("--label_class_num", type=int, default=13)
    parser.add_argument(
        "--selection_metric",
        default="val_overall_accuracy",
        choices=["val_overall_accuracy", "val_mean_class_accuracy", "val_f1_score"],
        help="Validation metric used to select the best epoch.",
    )
    parser.set_defaults(test_dataset=True)
    parser.add_argument("--test_dataset", action="store_true", help="Use the small debug dataset.")
    parser.add_argument("--full_dataset", action="store_false", dest="test_dataset", help="Use the full dataset.")
    parser.add_argument("--overwrite_output", action="store_true")
    parser.add_argument(
        "--keep_existing_output",
        action="store_false",
        dest="overwrite_output",
        help="Keep an existing run directory instead of deleting it before training.",
    )
    parser.set_defaults(overwrite_output=False)
    parser.add_argument("--resume", action="store_true", help="Resume from latest_checkpoint.pth in run_dir.")
    parser.add_argument(
        "--use_symmetry_test_postprocess",
        action="store_true",
        help="Apply hard symmetry post-processing during test. Disabled by default.",
    )
    parser.add_argument(
        "--output_root",
        default=str(Path(__file__).resolve().parents[1] / 'data' / 'training_results'),
        help="Root directory for checkpoints and experiment metrics.",
    )
    parser.add_argument(
        "--small_data_root",
        default=str(Path(__file__).resolve().parents[1] / 'data' / 'with_symmetry_prior'),
    )
    parser.add_argument(
        "--full_data_root",
        default=str(Path(__file__).resolve().parents[1] / 'data' / 'with_symmetry_prior'),
    )
    parser.add_argument(
        "--low_data_full",
        default=False,
        action="store_true",
        help="Run Full Model low-data experiments for all configured train ratios.",
    )
    parser.add_argument(
        "--low_data_train_ratios",
        default="0.10,0.20,0.30",
        help="Comma-separated train ratios for low-data experiments.",
    )
    parser.add_argument("--low_data_epochs", type=int, default=100)
    parser.add_argument("--low_data_batch_size", type=int, default=64)
    parser.add_argument(
        "--low_data_experiment_prefix",
        default="low_data_full_model",
    )
    parser.add_argument(
        "--low_data_dataset_root",
        default=str(Path(__file__).resolve().parents[1] / 'data' / 'low_data_subsets'),
    )
    parser.add_argument("--overwrite_low_data_h5", action="store_true", default=False)
    parser.add_argument(
        "--keep_existing_low_data_h5",
        action="store_false",
        dest="overwrite_low_data_h5",
        help="Reuse existing low-data H5 subsets if present.",
    )
    parser.add_argument(
        "--run_five_seeds",
        action="store_true",
        help="Run five complete Full Model trainings with different seeds and report test mean +/- std.",
    )
    parser.add_argument(
        "--five_seed_values",
        default="",
        help="Optional comma-separated five seeds. Default: seed, seed+1, ..., seed+4.",
    )

    args = parser.parse_args()
    if args.low_data_full:
        run_low_data_full_model_experiments(args)
        sys.exit(0)
    if args.run_five_seeds:
        run_five_seed_experiments(args)
        sys.exit(0)

    seed_everything(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print_device_info(device)

    run_dir = Path(args.output_root) / args.dataset / f"{args.experiment_name}_seed{args.seed}"
    if args.test_dataset:
        train_h5_file_path, val_h5_file_path, test_h5_file_path = resolve_h5_paths(args.small_data_root)
    else:
        train_h5_file_path, val_h5_file_path, test_h5_file_path = resolve_h5_paths(args.full_data_root)
    h5_paths = (train_h5_file_path, val_h5_file_path, test_h5_file_path)
    split_stats = validate_h5_splits(h5_paths, args.label_class_num)
    dataset_signature = compute_dataset_signature(h5_paths)
    resolve_run_mode(run_dir, args, dataset_signature)
    train_label_counts = compute_label_counts(train_h5_file_path, args.label_class_num)
    class_weights = (
        make_class_weight_tensor(
            train_label_counts,
            args.class_weight_power,
            args.class_weight_max,
            device,
        )
        if args.use_class_balanced_loss
        else None
    )
    class_weight_payload = {
        "use_class_balanced_loss": bool(args.use_class_balanced_loss),
        "class_weight_power": args.class_weight_power,
        "class_weight_max": args.class_weight_max,
        "train_label_counts": train_label_counts.tolist(),
        "class_weights": class_weights.detach().cpu().tolist() if class_weights is not None else None,
    }
    save_json(run_dir / "class_weights.json", class_weight_payload)

    if not args.resume:
        save_json(run_dir / "config.json", vars(args))
        save_json(
            run_dir / "dataset_paths.json",
            {
                "train_h5_file_path": train_h5_file_path,
                "val_h5_file_path": val_h5_file_path,
                "test_h5_file_path": test_h5_file_path,
                "uses_symmetry_prior": True,
                "uses_symmetry_consistency_loss": True,
                "symmetry_consistency_target": "embedding_cosine",
                "uses_separate_gated_symmetry_branch": True,
                "structural_face_features": (
                    list(STRUCTURAL_FACE_FEATURE_NAMES)
                    if args.face_made_fea_dim == ENHANCED_FACE_MADE_FEA_DIM
                    else []
                ),
                "base_face_made_fea_dim": BASE_FACE_MADE_FEA_DIM,
                "symmetry_loss_weight": args.symmetry_loss_weight,
                "symmetry_loss_warmup_epochs": args.symmetry_loss_warmup_epochs,
                "symmetry_consistency_target": args.consistency_target,
                "class_balanced_loss": class_weight_payload,
                "uses_symmetry_test_postprocess": args.use_symmetry_test_postprocess,
                "dataset_signature": dataset_signature,
                "split_stats": split_stats,
            },
        )

    train_dataset, train_loader = build_loader(
        train_h5_file_path,
        args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        face_made_fea_dim=args.face_made_fea_dim,
        safe_dataloader=args.safe_dataloader,
    )
    val_dataset, val_loader = build_loader(
        val_h5_file_path,
        args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        face_made_fea_dim=args.face_made_fea_dim,
        safe_dataloader=args.safe_dataloader,
    )
    test_dataset, test_loader = build_loader(
        test_h5_file_path,
        args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        face_made_fea_dim=args.face_made_fea_dim,
        safe_dataloader=args.safe_dataloader,
    )

    encoder = My_Rep_Encoder(
        made_face_fea_dim=args.face_made_fea_dim,
        face_grid_input_fea_dim=args.face_grid_dim,
        auto_face_fea_dim=args.face_auto_fea_dim,
        made_edge_fea_dim=args.edge_made_fea_dim,
        edge_grid_input_fea_dim=args.edge_grid_dim,
        auto_edge_fea_dim=args.edge_auto_fea_dim,
        GAT_hidden_dim=args.GAT_hidden_dim,
        GAT_heads=args.GAT_heads,
        num_layers=args.num_layers,
        graph_dropout=args.graph_dropout,
        attention_dropout=args.attention_dropout,
        use_grad_checkpoint=args.use_grad_checkpoint,
        jk_residual_alpha=args.jk_residual_alpha,
    ).to(device)
    classifier = Classifier(
        hidden_channels=args.GAT_hidden_dim * args.GAT_heads,
        class_num=args.label_class_num,
        mlp_hidden_channels=args.classifier_hidden_dim,
        dropout=args.classifier_dropout,
    ).to(device)
    model_size_report = print_model_size_report(encoder, classifier)
    save_json(run_dir / "model_size.json", model_size_report)

    optimizer_encoder = optim.Adam(encoder.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    optimizer_classifier = optim.Adam(classifier.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler_encoder = optim.lr_scheduler.CosineAnnealingLR(optimizer_encoder, T_max=max(1, args.epochs))
    scheduler_classifier = optim.lr_scheduler.CosineAnnealingLR(optimizer_classifier, T_max=max(1, args.epochs))

    latest_checkpoint_path = run_dir / "latest_checkpoint.pth"
    history = load_history(run_dir / "epoch_metrics.json") if args.resume else []
    best_val_score = -1.0
    best_epoch = 0
    best_checkpoint_path = run_dir / "best_model.pth"
    start_epoch = 0

    if args.resume:
        if not latest_checkpoint_path.exists():
            raise FileNotFoundError(f"Resume requested, but checkpoint not found: {latest_checkpoint_path}")
        checkpoint = torch.load(latest_checkpoint_path, map_location=device)
        validate_resume_protocol(checkpoint, args, dataset_signature)
        encoder.load_state_dict(checkpoint["encoder_state_dict"])
        classifier.load_state_dict(checkpoint["classifier_state_dict"])
        optimizer_encoder.load_state_dict(checkpoint["optimizer_encoder_state_dict"])
        optimizer_classifier.load_state_dict(checkpoint["optimizer_classifier_state_dict"])
        if "scheduler_encoder_state_dict" in checkpoint:
            scheduler_encoder.load_state_dict(checkpoint["scheduler_encoder_state_dict"])
        if "scheduler_classifier_state_dict" in checkpoint:
            scheduler_classifier.load_state_dict(checkpoint["scheduler_classifier_state_dict"])
        best_val_score = checkpoint["best_val_score"]
        best_epoch = checkpoint["best_epoch"]
        start_epoch = checkpoint["epoch"] + 1
        history = checkpoint.get("history", history)
        print(f"Resumed from epoch {checkpoint['epoch']}; next epoch is {start_epoch}.")

    start = time.time()

    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.time()
        print(f"------- Epoch {epoch} -------")

        train_start = time.time()
        epoch_symmetry_loss_weight = effective_symmetry_loss_weight(
            args.symmetry_loss_weight,
            epoch,
            args.symmetry_loss_warmup_epochs,
        )
        train_metrics = train_one_epoch(
            encoder,
            classifier,
            optimizer_encoder,
            optimizer_classifier,
            train_loader,
            device,
            args.label_class_num,
            symmetry_loss_weight=epoch_symmetry_loss_weight,
            class_weights=class_weights,
            label_smoothing=args.label_smoothing,
            consistency_target=args.consistency_target,
            max_grad_norm=args.max_grad_norm,
            max_batches=args.max_train_batches,
        )
        train_time = time.time() - train_start

        if args.skip_train_eval_metrics:
            train_eval_metrics = None
            train_eval_time = 0.0
        else:
            train_eval_start = time.time()
            train_eval_metrics = evaluate(
                encoder,
                classifier,
                train_loader,
                device,
                args.label_class_num,
                use_consistency_loss=True,
                symmetry_loss_weight=epoch_symmetry_loss_weight,
                class_weights=class_weights,
                label_smoothing=args.label_smoothing,
                consistency_target=args.consistency_target,
                use_symmetry_postprocess=False,
                max_batches=args.max_eval_batches,
            )
            train_eval_time = time.time() - train_eval_start

        val_start = time.time()
        val_metrics = evaluate(
            encoder,
            classifier,
            val_loader,
            device,
            args.label_class_num,
            use_consistency_loss=True,
            symmetry_loss_weight=epoch_symmetry_loss_weight,
            class_weights=class_weights,
            label_smoothing=args.label_smoothing,
            consistency_target=args.consistency_target,
            max_batches=args.max_eval_batches,
        )
        val_time = time.time() - val_start

        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_predict_loss": train_metrics["predict_loss"],
            "train_consistency_loss": train_metrics["consistency_loss"],
            "train_consistency_loss_weighted": train_metrics["consistency_loss_weighted"],
            "train_overall_accuracy": train_eval_metrics["overall_accuracy"] if train_eval_metrics else train_metrics["overall_accuracy"],
            "train_mean_class_accuracy": train_eval_metrics["mean_class_accuracy"] if train_eval_metrics else train_metrics["mean_class_accuracy"],
            "train_f1_score": train_eval_metrics["f1_score"] if train_eval_metrics else train_metrics["f1_score"],
            "train_online_loss": train_metrics["loss"],
            "train_online_predict_loss": train_metrics["predict_loss"],
            "train_online_consistency_loss": train_metrics["consistency_loss"],
            "train_online_consistency_loss_weighted": train_metrics["consistency_loss_weighted"],
            "train_online_overall_accuracy": train_metrics["overall_accuracy"],
            "train_online_mean_class_accuracy": train_metrics["mean_class_accuracy"],
            "train_online_f1_score": train_metrics["f1_score"],
            "train_eval_loss": train_eval_metrics["loss"] if train_eval_metrics else None,
            "train_eval_predict_loss": train_eval_metrics["predict_loss"] if train_eval_metrics else None,
            "train_eval_consistency_loss": train_eval_metrics["consistency_loss"] if train_eval_metrics else None,
            "train_eval_consistency_loss_weighted": train_eval_metrics["consistency_loss_weighted"] if train_eval_metrics else None,
            "train_eval_overall_accuracy": train_eval_metrics["overall_accuracy"] if train_eval_metrics else None,
            "train_eval_mean_class_accuracy": train_eval_metrics["mean_class_accuracy"] if train_eval_metrics else None,
            "train_eval_f1_score": train_eval_metrics["f1_score"] if train_eval_metrics else None,
            "train_eval_symmetry_face_accuracy": train_eval_metrics["symmetry_face_accuracy"] if train_eval_metrics else None,
            "train_eval_symmetry_pair_agreement_rate": train_eval_metrics["symmetry_pair_agreement_rate"] if train_eval_metrics else None,
            "train_eval_symmetry_pair_correct_rate": train_eval_metrics["symmetry_pair_correct_rate"] if train_eval_metrics else None,
            "train_eval_symmetry_pair_one_side_error_rate": train_eval_metrics["symmetry_pair_one_side_error_rate"] if train_eval_metrics else None,
            "val_loss": val_metrics["loss"],
            "val_predict_loss": val_metrics["predict_loss"],
            "val_consistency_loss": val_metrics["consistency_loss"],
            "val_consistency_loss_weighted": val_metrics["consistency_loss_weighted"],
            "val_overall_accuracy": val_metrics["overall_accuracy"],
            "val_mean_class_accuracy": val_metrics["mean_class_accuracy"],
            "val_f1_score": val_metrics["f1_score"],
            "val_symmetry_face_accuracy": val_metrics["symmetry_face_accuracy"],
            "val_symmetry_pair_agreement_rate": val_metrics["symmetry_pair_agreement_rate"],
            "val_symmetry_pair_correct_rate": val_metrics["symmetry_pair_correct_rate"],
            "val_symmetry_pair_one_side_error_rate": val_metrics["symmetry_pair_one_side_error_rate"],
            "effective_symmetry_loss_weight": epoch_symmetry_loss_weight,
            "learning_rate": optimizer_encoder.param_groups[0]["lr"],
            "train_optimizer_steps": train_metrics["optimizer_steps"],
            "train_time_sec": train_time,
            "train_eval_time_sec": train_eval_time,
            "val_time_sec": val_time,
            "epoch_time_sec": time.time() - epoch_start,
        }
        history.append(row)

        if train_eval_metrics:
            print(
                "Train eval loss: {:.6f}, OA: {:.6f}, MCA: {:.6f}, F1: {:.6f}".format(
                    row["train_eval_loss"],
                    row["train_eval_overall_accuracy"],
                    row["train_eval_mean_class_accuracy"],
                    row["train_eval_f1_score"],
                )
            )
        print(
            "Train loss: {:.6f}, OA: {:.6f}, MCA: {:.6f}, F1: {:.6f}".format(
                row["train_online_loss"],
                row["train_online_overall_accuracy"],
                row["train_online_mean_class_accuracy"],
                row["train_online_f1_score"],
            )
        )
        print(
            "Valid loss: {:.6f}, OA: {:.6f}, MCA: {:.6f}, F1: {:.6f}".format(
                row["val_loss"],
                row["val_overall_accuracy"],
                row["val_mean_class_accuracy"],
                row["val_f1_score"],
            )
        )
        print(f"Train epoch time: {int(train_time // 60)} min {int(train_time % 60)} sec")
        if train_eval_metrics:
            print(f"Train eval time: {int(train_eval_time // 60)} min {int(train_eval_time % 60)} sec")
        print(f"Valid epoch time: {int(val_time // 60)} min {int(val_time % 60)} sec")
        completed_epoch_times = [
            float(item["epoch_time_sec"])
            for item in history
            if item.get("epoch_time_sec") is not None
        ]
        average_epoch_time = sum(completed_epoch_times) / len(completed_epoch_times)
        remaining_epochs = max(0, args.epochs - (epoch + 1))
        print(
            "Estimated remaining training time: {} ({} epochs left)".format(
                format_duration(average_epoch_time * remaining_epochs),
                remaining_epochs,
            )
        )

        save_epoch_metrics_csv(run_dir / "epoch_metrics.csv", history)
        save_json(run_dir / "epoch_metrics.json", history)

        current_val_score = row[args.selection_metric]
        if current_val_score >= best_val_score:
            best_val_score = current_val_score
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "encoder_state_dict": encoder.state_dict(),
                    "classifier_state_dict": classifier.state_dict(),
                    "optimizer_encoder_state_dict": optimizer_encoder.state_dict(),
                    "optimizer_classifier_state_dict": optimizer_classifier.state_dict(),
                    "scheduler_encoder_state_dict": scheduler_encoder.state_dict(),
                    "scheduler_classifier_state_dict": scheduler_classifier.state_dict(),
                    "val_metrics": val_metrics,
                    "args": vars(args),
                    "dataset_signature": dataset_signature,
                },
                best_checkpoint_path,
            )
            save_json(run_dir / "best_val_metrics.json", {"best_epoch": best_epoch, **val_metrics})
            print(f"Best model saved at {best_checkpoint_path}")

        scheduler_encoder.step()
        scheduler_classifier.step()

        torch.save(
            {
                "epoch": epoch,
                "encoder_state_dict": encoder.state_dict(),
                "classifier_state_dict": classifier.state_dict(),
                "optimizer_encoder_state_dict": optimizer_encoder.state_dict(),
                "optimizer_classifier_state_dict": optimizer_classifier.state_dict(),
                "scheduler_encoder_state_dict": scheduler_encoder.state_dict(),
                "scheduler_classifier_state_dict": scheduler_classifier.state_dict(),
                "best_val_score": best_val_score,
                "best_epoch": best_epoch,
                "history": history,
                "args": vars(args),
                "dataset_signature": dataset_signature,
            },
            latest_checkpoint_path,
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"Best validation epoch: {best_epoch}")
    total_training_time_sec = sum(
        float(row.get("epoch_time_sec") or 0.0) for row in history
    )
    total_min, total_sec = int(total_training_time_sec // 60), int(total_training_time_sec % 60)
    print(f"Total training time: {total_min} min {total_sec} sec")

    final_model = torch.load(best_checkpoint_path, map_location=device)
    encoder.load_state_dict(final_model["encoder_state_dict"])
    classifier.load_state_dict(final_model["classifier_state_dict"])

    if args.skip_train_eval_metrics:
        best_model_train_metrics = {"skipped": True, "reason": "train_eval_metrics_disabled"}
    else:
        best_model_train_metrics = evaluate(
            encoder,
            classifier,
            train_loader,
            device,
            args.label_class_num,
            use_consistency_loss=True,
            symmetry_loss_weight=args.symmetry_loss_weight,
            class_weights=class_weights,
            label_smoothing=args.label_smoothing,
            consistency_target=args.consistency_target,
            use_symmetry_postprocess=False,
            max_batches=args.max_eval_batches,
        )
    test_metrics = evaluate(
        encoder,
        classifier,
        test_loader,
        device,
        args.label_class_num,
        use_consistency_loss=True,
        symmetry_loss_weight=args.symmetry_loss_weight,
        class_weights=class_weights,
        label_smoothing=args.label_smoothing,
        consistency_target=args.consistency_target,
        use_symmetry_postprocess=args.use_symmetry_test_postprocess,
        max_batches=args.max_eval_batches,
    )
    summary = {
        "best_epoch": best_epoch,
        "selection_metric": args.selection_metric,
        "best_val_score": best_val_score,
        "best_model_train_metrics": best_model_train_metrics,
        "test_metrics": test_metrics,
        "total_training_time_sec": total_training_time_sec,
        "model_size": model_size_report,
        "dataset_signature": dataset_signature,
        "training_objective": {
            "predict_loss": "cross_entropy",
            "label_smoothing": args.label_smoothing,
            "use_class_balanced_loss": bool(args.use_class_balanced_loss),
            "class_weight_power": args.class_weight_power,
            "class_weight_max": args.class_weight_max,
            "symmetry_consistency_target": args.consistency_target,
            "symmetry_loss_weight": args.symmetry_loss_weight,
            "symmetry_loss_warmup_epochs": args.symmetry_loss_warmup_epochs,
        },
        "run_dir": str(run_dir),
    }
    save_json(run_dir / "best_model_train_eval_metrics.json", best_model_train_metrics)
    save_json(run_dir / "test_metrics.json", test_metrics)
    save_json(run_dir / "summary.json", summary)
    np.save(run_dir / "test_confusion_matrix.npy", np.array(test_metrics["confusion_matrix"]))
    np.save(
        run_dir / "best_val_confusion_matrix.npy",
        np.array(final_model["val_metrics"]["confusion_matrix"]),
    )

    print(
        "Test OA: {:.6f}, MCA: {:.6f}, F1: {:.6f}".format(
            test_metrics["overall_accuracy"],
            test_metrics["mean_class_accuracy"],
            test_metrics["f1_score"],
        )
    )
    print(f"Experiment metrics saved to {run_dir}")
    train_dataset.close()
    val_dataset.close()
    test_dataset.close()


