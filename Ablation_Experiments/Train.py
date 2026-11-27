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
import statistics
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import confusion_matrix, f1_score
from torch.utils.data import DataLoader
from torch_geometric.data import Batch, Data

from models_no_EdgeEnhancedGAT import NoEdgeEnhancedGCNEncoder
from models_no_domain_knowledge import Classifier, NoDomainKnowledgeEncoder

try:
    from models_no_domain_no_EdgeEnhancedGAT import NoDomainNoEdgeEnhancedGCNEncoder
except ModuleNotFoundError:
    NoDomainNoEdgeEnhancedGCNEncoder = None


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
        print(f"GPU name: {torch.cuda.get_device_name(current_id)}")
        print(f"GPU total memory: {props.total_memory / 1024 ** 3:.2f} GB")
        print(f"cuDNN enabled: {torch.backends.cudnn.enabled}")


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


class H5Dataset(torch.utils.data.Dataset):
    def __init__(self, file_path, symmetry_pair_file_path=None):
        self.file_path = file_path
        self.symmetry_pair_file_path = symmetry_pair_file_path
        self.hf = None
        self.symmetry_hf = None
        with h5py.File(file_path, "r") as hf:
            self.keys = sorted(hf.keys())

    def __len__(self):
        return len(self.keys)

    def _get_h5_file(self):
        if self.hf is None:
            self.hf = h5py.File(self.file_path, "r")
        return self.hf

    def _get_symmetry_h5_file(self):
        if self.symmetry_pair_file_path is None:
            return None
        if self.symmetry_hf is None:
            self.symmetry_hf = h5py.File(self.symmetry_pair_file_path, "r")
        return self.symmetry_hf

    def __getitem__(self, idx):
        key = self.keys[idx]
        group = self._get_h5_file().get(key)

        faces_vector = np.array(group.get("Faces_vector"))
        faces_uv_matrix = np.array(group.get("Faces_uv_matrix"))
        edges_vector = np.array(group.get("Edges_vector"))
        edges_u_list = np.array(group.get("Edges_u_list"))
        edge_index = np.array(group.get("edge_index"))
        face_labels = np.array(group.get("Face_labels"))
        pair_group = group
        symmetry_hf = self._get_symmetry_h5_file()
        if symmetry_hf is not None and key in symmetry_hf:
            pair_group = symmetry_hf.get(key)
        symmetry_edge_index = read_pair_edge_index_from_group(pair_group)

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
        if hasattr(self, "symmetry_hf") and self.symmetry_hf:
            self.symmetry_hf.close()
            self.symmetry_hf = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["hf"] = None
        state["symmetry_hf"] = None
        return state

    def __del__(self):
        self.close()


def collect_metrics(labels, preds, loss, class_num):
    labels = np.asarray(labels)
    preds = np.asarray(preds)
    cm = confusion_matrix(labels, preds, labels=list(range(class_num)))
    total = cm.sum()
    overall_acc = float(np.trace(cm) / total) if total > 0 else 0.0

    class_totals = cm.sum(axis=1)
    valid_classes = class_totals > 0
    class_acc = np.zeros(class_num, dtype=np.float64)
    class_acc[valid_classes] = np.diag(cm)[valid_classes] / class_totals[valid_classes]
    mean_class_acc = float(class_acc[valid_classes].mean()) if valid_classes.any() else 0.0

    return {
        "loss": float(loss),
        "overall_accuracy": overall_acc,
        "mean_class_accuracy": mean_class_acc,
        "f1_score": float(f1_score(labels, preds, average="macro", zero_division=0)),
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
        if consistency_target == "logits":
            loss_consistency = compute_logit_consistency_loss(logits, batch_data)
        elif consistency_target == "embedding":
            loss_consistency = compute_embedding_consistency_loss(embeddings, batch_data)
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


def train_one_epoch(
    encoder,
    classifier,
    optimizer_encoder,
    optimizer_classifier,
    loader,
    device,
    class_num,
    use_consistency_loss,
    symmetry_loss_weight,
    class_weights=None,
    label_smoothing=0.0,
    consistency_target="logits",
    max_grad_norm=1.0,
    max_batches=0,
):
    encoder.train()
    classifier.train()

    all_labels = []
    all_preds = []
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
            use_consistency_loss=use_consistency_loss,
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
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.tolist())

    avg_loss = total_loss / total_nodes if total_nodes > 0 else 0.0
    metrics = collect_metrics(all_labels, all_preds, avg_loss, class_num)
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

    all_labels = []
    all_preds = []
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
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.tolist())

    avg_loss = total_loss / total_nodes if total_nodes > 0 else 0.0
    metrics = collect_metrics(all_labels, all_preds, avg_loss, class_num)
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
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_time_min_sec(start_time):
    elapsed_time = time.time() - start_time
    return int(elapsed_time // 60), int(elapsed_time % 60)


def format_duration(seconds):
    seconds = max(0, int(round(float(seconds))))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours} h {minutes} min {seconds} sec"
    return f"{minutes} min {seconds} sec"


def build_loader(file_path, batch_size, shuffle, num_workers, pin_memory, symmetry_pair_file_path=None):
    dataset = H5Dataset(file_path, symmetry_pair_file_path=symmetry_pair_file_path)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=Batch.from_data_list,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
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


def validate_h5_splits(paths, label_class_num, require_no_virtual_edges=False, metric_paths=None):
    split_keys = {}
    split_stats = {}
    for split, file_path in zip(("train", "val", "test"), paths):
        with h5py.File(file_path, "r") as hf:
            keys = set(hf.keys())
            if not keys:
                raise RuntimeError(f"Ablation {split} split is empty: {file_path}")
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
            if require_no_virtual_edges and virtual_edge_count:
                raise RuntimeError(
                    f"This ablation requires data without symmetry virtual edges, "
                    f"but found {virtual_edge_count} in {file_path}."
                )
            split_keys[split] = keys
            split_stats[split] = {
                "models": len(keys),
                "faces": face_count,
                "symmetry_virtual_edges": virtual_edge_count,
            }
    overlaps = {
        "train_val": sorted(split_keys["train"] & split_keys["val"]),
        "train_test": sorted(split_keys["train"] & split_keys["test"]),
        "val_test": sorted(split_keys["val"] & split_keys["test"]),
    }
    if any(overlaps.values()):
        raise RuntimeError(f"Ablation data leakage detected between splits: {overlaps}")

    if metric_paths:
        for split, metric_path in zip(("train", "val", "test"), metric_paths):
            with h5py.File(metric_path, "r") as hf:
                metric_keys = set(hf.keys())
            if metric_keys != split_keys[split]:
                raise RuntimeError(
                    f"Symmetry-metric H5 keys do not match the {split} experiment split: "
                    f"missing={len(split_keys[split] - metric_keys)}, extra={len(metric_keys - split_keys[split])}"
                )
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


def compute_dataset_signature(paths, metric_paths=None):
    records = []
    all_paths = list(paths)
    if metric_paths:
        all_paths.extend(path for path in metric_paths if path not in all_paths)
    for file_path in all_paths:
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
        "ablation_type",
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
        "classifier_hidden_dim",
        "classifier_dropout",
        "max_grad_norm",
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
            "Cannot resume because the ablation dataset has changed. "
            "Use --overwrite_output to start a fresh run on the new dataset."
        )


def resolve_run_mode(run_dir, args):
    latest_checkpoint_path = run_dir / "latest_checkpoint.pth"
    if args.resume and args.overwrite_output:
        raise ValueError("--resume and --overwrite_output cannot be used together.")
    if args.resume:
        if not latest_checkpoint_path.exists():
            raise FileNotFoundError(f"Resume requested, but checkpoint not found: {latest_checkpoint_path}")
    elif run_dir.exists() and args.overwrite_output:
        shutil.rmtree(run_dir)
    elif run_dir.exists() and latest_checkpoint_path.exists():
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


def build_low_data_experiment_plan(experiment_prefix, train_ratios):
    plan = []
    for train_ratio in train_ratios:
        ratio_tag = format_train_ratio_tag(train_ratio)
        plan.append(
            {
                "model": "full",
                "train_ratio": train_ratio,
                "experiment_name": f"{experiment_prefix}_full_{ratio_tag}",
                "uses_symmetry_prior": True,
            }
        )
        plan.append(
            {
                "model": "no_domain_knowledge",
                "train_ratio": train_ratio,
                "experiment_name": f"{experiment_prefix}_no_domain_knowledge_{ratio_tag}",
                "uses_symmetry_prior": False,
            }
        )
    return plan


def build_standard_ablation_plan():
    return [
        "no_domain_knowledge",
        "no_edge_enhanced_gat",
    ]


def resolve_run_state(run_dir, expected_dataset_signature=None):
    run_dir = Path(run_dir)
    if expected_dataset_signature is not None and run_dir.exists():
        dataset_paths_path = run_dir / "dataset_paths.json"
        if not dataset_paths_path.exists():
            return "fresh"
        with open(dataset_paths_path, "r", encoding="utf-8") as f:
            saved_dataset = json.load(f)
        if saved_dataset.get("dataset_signature") != expected_dataset_signature:
            return "fresh"
    if (run_dir / "summary.json").exists():
        return "complete"
    if (run_dir / "latest_checkpoint.pth").exists():
        return "resume"
    return "fresh"


def build_retry_batch_sizes(initial_batch_size, retry_count, reduce_on_retry=False):
    sizes = []
    batch_size = max(1, int(initial_batch_size))
    for _ in range(retry_count + 1):
        sizes.append(batch_size)
        if reduce_on_retry:
            batch_size = max(1, batch_size // 2)
    return sizes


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


def prepare_low_data_root(source_root, output_root, train_ratio, seed, overwrite):
    source_root = Path(source_root)
    output_root = Path(output_root)
    train_path, val_path, test_path = resolve_h5_paths(source_root)
    ratio_tag = format_train_ratio_tag(train_ratio)
    target_root = output_root / f"{source_root.name}_{ratio_tag}_seed{seed}"
    target_root.mkdir(parents=True, exist_ok=True)

    copy_h5_subset(train_path, target_root / "train.h5", train_ratio, seed, overwrite)
    for source_file, target_name in [(val_path, "validate.h5"), (test_path, "test.h5")]:
        target_path = target_root / target_name
        if target_path.exists() and overwrite:
            target_path.unlink()
        if not target_path.exists():
            shutil.copy2(source_file, target_path)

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


def build_common_subprocess_args(
    args,
    include_run_control=True,
    include_batch_size=True,
    epochs_override=None,
    seed_override=None,
):
    epochs = args.epochs if epochs_override is None else epochs_override
    seed = args.seed if seed_override is None else seed_override
    common_args = [
        "--seed", str(seed),
        "--epochs", str(epochs),
        "--lr", str(args.lr),
        "--weight_decay", str(args.weight_decay),
        "--symmetry_loss_warmup_epochs", str(getattr(args, "symmetry_loss_warmup_epochs", 10)),
        "--consistency_target", getattr(args, "consistency_target", "logits"),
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
        "--classifier_hidden_dim", str(getattr(args, "classifier_hidden_dim", 64)),
        "--classifier_dropout", str(getattr(args, "classifier_dropout", 0.2)),
        "--dataset", args.dataset,
        "--label_class_num", str(args.label_class_num),
        "--selection_metric", args.selection_metric,
        "--output_root", args.output_root,
        "--symmetry_loss_weight", str(args.symmetry_loss_weight),
    ]
    if include_batch_size:
        common_args += ["--batch_size", str(args.batch_size)]
    if args.pin_memory:
        common_args.append("--pin_memory")
    if getattr(args, "use_grad_checkpoint", False):
        common_args.append("--use_grad_checkpoint")
    if args.skip_train_eval_metrics:
        common_args.append("--skip_train_eval_metrics")
    else:
        common_args.append("--run_train_eval_metrics")
    if args.use_symmetry_test_postprocess:
        common_args.append("--use_symmetry_test_postprocess")
    if include_run_control:
        if args.overwrite_output:
            common_args.append("--overwrite_output")
        if args.resume:
            common_args.append("--resume")
    return common_args


def run_subprocess_with_recovery(
    base_cmd,
    run_dir,
    initial_batch_size,
    retry_count,
    cwd,
    reduce_batch_on_retry=False,
    expected_dataset_signature=None,
):
    run_dir = Path(run_dir)
    state = resolve_run_state(run_dir, expected_dataset_signature=expected_dataset_signature)
    if state == "complete":
        print(f"Skipping completed experiment: {run_dir.name}", flush=True)
        return

    batch_sizes = build_retry_batch_sizes(
        initial_batch_size,
        retry_count,
        reduce_on_retry=reduce_batch_on_retry,
    )
    for attempt, batch_size in enumerate(batch_sizes, start=1):
        state = resolve_run_state(run_dir, expected_dataset_signature=expected_dataset_signature)
        cmd = list(base_cmd) + ["--batch_size", str(batch_size)]
        if state == "resume":
            cmd.append("--resume")
        else:
            cmd.append("--overwrite_output")

        print(
            f"Launching {run_dir.name}: attempt {attempt}/{len(batch_sizes)}, "
            f"state={state}, batch_size={batch_size}",
            flush=True,
        )
        result = subprocess.run(cmd, cwd=str(cwd))
        if result.returncode == 0:
            return

        gc.collect()
        if attempt < len(batch_sizes):
            next_batch_size = batch_sizes[attempt]
            print(
                f"Experiment exited with code {result.returncode}. "
                f"Retrying from latest checkpoint with batch_size={next_batch_size}.",
                flush=True,
            )
            time.sleep(3)

    raise RuntimeError(
        f"Experiment failed after {len(batch_sizes)} attempts: {run_dir.name}"
    )


def run_low_data_symmetry_experiments(args):
    script_path = Path(__file__).resolve()
    full_model_script = script_path.parents[1] / "Model_Training" / "Train.py"
    train_ratios = parse_train_ratios(args.low_data_train_ratios)
    low_data_root = Path(args.low_data_dataset_root)
    plan = build_low_data_experiment_plan(args.low_data_experiment_prefix, train_ratios)

    prepared_roots = {}
    for train_ratio in train_ratios:
        prepared_roots[(True, train_ratio)] = prepare_low_data_root(
            args.with_symmetry_data_root,
            low_data_root,
            train_ratio,
            args.seed,
            args.overwrite_low_data_h5,
        )
        prepared_roots[(False, train_ratio)] = prepare_low_data_root(
            args.without_symmetry_data_root,
            low_data_root,
            train_ratio,
            args.seed,
            args.overwrite_low_data_h5,
        )

    common_args = build_common_subprocess_args(
        args,
        include_run_control=False,
        include_batch_size=False,
        epochs_override=args.low_data_epochs,
    )
    print("Running low-data symmetry-prior experiments sequentially:", flush=True)
    print(f"Fixed training budget: {args.low_data_epochs} epochs", flush=True)
    print(f"Fixed batch size: {args.low_data_batch_size}", flush=True)
    print(f"Train ratios: {', '.join(format_train_ratio_tag(r) for r in train_ratios)}", flush=True)

    for index, item in enumerate(plan, start=1):
        data_root = prepared_roots[(item["uses_symmetry_prior"], item["train_ratio"])]
        experiment_paths = resolve_h5_paths(data_root)
        if item["model"] == "full":
            expected_dataset_signature = compute_dataset_signature(experiment_paths)
            base_cmd = [
                sys.executable,
                str(full_model_script),
                "--test_dataset",
                "--small_data_root", str(data_root),
                "--experiment_name", item["experiment_name"],
            ] + common_args
        else:
            metric_paths = resolve_h5_paths(prepared_roots[(True, item["train_ratio"])])
            expected_dataset_signature = compute_dataset_signature(
                experiment_paths,
                metric_paths=metric_paths,
            )
            base_cmd = [
                sys.executable,
                str(script_path),
                "--ablation_type", "no_domain_knowledge",
                "--data_root", str(data_root),
                "--symmetry_metric_data_root", str(prepared_roots[(True, item["train_ratio"])]),
                "--experiment_name", item["experiment_name"],
            ] + common_args

        print(
            f"\n===== Low-data experiment {index}/{len(plan)}: "
            f"{item['experiment_name']} ({format_train_ratio_tag(item['train_ratio'])}) =====",
            flush=True,
        )
        run_dir = Path(args.output_root) / args.dataset / f"{item['experiment_name']}_seed{args.seed}"
        run_subprocess_with_recovery(
            base_cmd,
            run_dir,
            initial_batch_size=args.low_data_batch_size,
            retry_count=args.low_data_retry_count,
            cwd=script_path.parent,
            reduce_batch_on_retry=args.allow_smaller_batch_on_retry,
            expected_dataset_signature=expected_dataset_signature,
        )

    print("\nAll low-data symmetry-prior experiments finished.", flush=True)


def run_low_data_no_domain_knowledge_experiments(args):
    script_path = Path(__file__).resolve()
    train_ratios = parse_train_ratios(args.low_data_train_ratios)
    low_data_root = Path(args.low_data_dataset_root)

    print("Running low-data no-domain-knowledge experiments sequentially:", flush=True)
    print(f"Fixed training budget: {args.low_data_epochs} epochs", flush=True)
    print(f"Fixed batch size: {args.low_data_batch_size}", flush=True)
    print(f"Train ratios: {', '.join(format_train_ratio_tag(r) for r in train_ratios)}", flush=True)

    for index, train_ratio in enumerate(train_ratios, start=1):
        ratio_tag = format_train_ratio_tag(train_ratio)
        data_root = prepare_low_data_root(
            args.without_symmetry_data_root,
            low_data_root,
            train_ratio,
            args.seed,
            args.overwrite_low_data_h5,
        )
        metric_root = prepare_low_data_root(
            args.with_symmetry_data_root,
            low_data_root,
            train_ratio,
            args.seed,
            args.overwrite_low_data_h5,
        )
        experiment_paths = resolve_h5_paths(data_root)
        metric_paths = resolve_h5_paths(metric_root)
        expected_dataset_signature = compute_dataset_signature(
            experiment_paths,
            metric_paths=metric_paths,
        )
        experiment_name = f"{args.low_data_experiment_prefix}_no_domain_knowledge_{ratio_tag}"
        common_args = build_common_subprocess_args(
            args,
            include_run_control=False,
            include_batch_size=False,
            epochs_override=args.low_data_epochs,
        )
        base_cmd = [
            sys.executable,
            str(script_path),
            "--ablation_type", "no_domain_knowledge",
            "--data_root", str(data_root),
            "--symmetry_metric_data_root", str(metric_root),
            "--experiment_name", experiment_name,
        ] + common_args

        print(
            f"\n===== Low-data no-domain experiment {index}/{len(train_ratios)}: "
            f"{experiment_name} ({ratio_tag}) =====",
            flush=True,
        )
        run_dir = Path(args.output_root) / args.dataset / f"{experiment_name}_seed{args.seed}"
        run_subprocess_with_recovery(
            base_cmd,
            run_dir,
            initial_batch_size=args.low_data_batch_size,
            retry_count=args.low_data_retry_count,
            cwd=script_path.parent,
            reduce_batch_on_retry=args.allow_smaller_batch_on_retry,
            expected_dataset_signature=expected_dataset_signature,
        )

    print("\nAll low-data no-domain-knowledge experiments finished.", flush=True)


def run_all_ablation_experiments(args):
    ablation_types = build_standard_ablation_plan()
    script_path = Path(__file__).resolve()

    common_args = build_common_subprocess_args(args, include_run_control=False) + [
        "--with_symmetry_data_root", args.with_symmetry_data_root,
        "--without_symmetry_data_root", args.without_symmetry_data_root,
    ]

    with_symmetry_paths = resolve_h5_paths(args.with_symmetry_data_root)
    without_symmetry_paths = resolve_h5_paths(args.without_symmetry_data_root)

    print(
        "Running standard ablation experiments sequentially "
        "(low_data_symmetry is excluded):",
        flush=True,
    )
    for index, ablation_type in enumerate(ablation_types, start=1):
        if ablation_type == "no_domain_knowledge":
            experiment_paths = without_symmetry_paths
            metric_paths = with_symmetry_paths
            default_experiment_name = "ablation_no_domain_knowledge_current_smgnn_classifier_matched_10k"
        else:
            experiment_paths = with_symmetry_paths
            metric_paths = with_symmetry_paths
            default_experiment_name = "ablation_no_edge_enhanced_gat_current_smgnn_classifier_matched_10k"

        expected_dataset_signature = compute_dataset_signature(
            experiment_paths,
            metric_paths=metric_paths,
        )
        experiment_name = (
            f"{args.experiment_name}_{ablation_type}"
            if args.experiment_name is not None
            else default_experiment_name
        )
        run_dir = Path(args.output_root) / args.dataset / f"{experiment_name}_seed{args.seed}"
        state = resolve_run_state(
            run_dir,
            expected_dataset_signature=expected_dataset_signature,
        )
        if args.overwrite_output:
            state = "fresh"
        elif args.resume:
            state = "resume"
        if state == "complete":
            print(f"Skipping completed experiment for the current dataset: {run_dir.name}", flush=True)
            continue

        cmd = [
            sys.executable,
            str(script_path),
            "--ablation_type", ablation_type,
            "--experiment_name", experiment_name,
        ] + common_args
        cmd.append("--resume" if state == "resume" else "--overwrite_output")

        print(
            f"\n===== Ablation {index}/{len(ablation_types)}: "
            f"{ablation_type} (state={state}) =====",
            flush=True,
        )
        result = subprocess.run(cmd, cwd=str(script_path.parent))
        if result.returncode != 0:
            raise RuntimeError(f"Ablation experiment failed: {ablation_type}, exit code={result.returncode}")

    print("\nAll ablation experiments finished.", flush=True)


def parse_five_seed_values(seed_text, base_seed):
    return parse_seed_values(seed_text, base_seed, 5, "--run_five_seeds")


def parse_three_seed_values(seed_text, base_seed):
    return parse_seed_values(seed_text, base_seed, 3, "--run_three_seeds")


def parse_seed_values(seed_text, base_seed, expected_count, flag_name):
    if seed_text.strip():
        seeds = [int(value.strip()) for value in seed_text.split(",") if value.strip()]
    else:
        seeds = [base_seed + offset for offset in range(expected_count)]
    if len(seeds) != expected_count or len(set(seeds)) != expected_count:
        raise ValueError(
            f"{flag_name} requires exactly {expected_count} different seeds; "
            f"received {seeds}."
        )
    return seeds


def standard_ablation_experiment_name(args, ablation_type):
    if args.experiment_name is not None:
        return f"{args.experiment_name}_{ablation_type}"
    names = {
        "no_domain_knowledge": "ablation_no_domain_knowledge_current_smgnn_classifier_matched_10k",
        "no_edge_enhanced_gat": "ablation_no_edge_enhanced_gat_current_smgnn_classifier_matched_10k",
    }
    return names[ablation_type]


def standard_ablation_dataset_signature(args, ablation_type):
    with_symmetry_paths = resolve_h5_paths(args.with_symmetry_data_root)
    without_symmetry_paths = resolve_h5_paths(args.without_symmetry_data_root)
    if ablation_type == "no_domain_knowledge":
        return compute_dataset_signature(without_symmetry_paths, metric_paths=with_symmetry_paths)
    return compute_dataset_signature(with_symmetry_paths, metric_paths=with_symmetry_paths)


def mean_std(values):
    values = [float(value) for value in values]
    return {
        "mean": statistics.mean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "values": values,
    }


def write_seed_ablation_summary(args, ablation_type, experiment_name, seeds, run_label):
    summary_dir = Path(args.output_root) / args.dataset / f"{experiment_name}_{run_label}_seed_summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    runs = []
    for seed in seeds:
        run_dir = Path(args.output_root) / args.dataset / f"{experiment_name}_seed{seed}"
        summary_path = run_dir / "summary.json"
        if not summary_path.exists():
            raise FileNotFoundError(f"Missing completed ablation summary: {summary_path}")
        with open(summary_path, "r", encoding="utf-8") as handle:
            summary = json.load(handle)
        metrics = summary["test_metrics"]
        runs.append(
            {
                "seed": seed,
                "run_dir": str(run_dir),
                "best_epoch": summary["best_epoch"],
                "best_val_score": summary["best_val_score"],
                "trainable_parameters": summary.get("trainable_parameters"),
                "test_loss": metrics["loss"],
                "test_predict_loss": metrics["predict_loss"],
                "test_consistency_loss": metrics["consistency_loss"],
                "test_overall_accuracy": metrics["overall_accuracy"],
                "test_mean_class_accuracy": metrics["mean_class_accuracy"],
                "test_f1_score": metrics["f1_score"],
            }
        )

    aggregate_keys = [
        "test_loss",
        "test_predict_loss",
        "test_consistency_loss",
        "test_overall_accuracy",
        "test_mean_class_accuracy",
        "test_f1_score",
        "trainable_parameters",
    ]
    aggregate = {
        key: mean_std([run[key] for run in runs if run.get(key) is not None])
        for key in aggregate_keys
        if any(run.get(key) is not None for run in runs)
    }
    for metric in (
        "test_overall_accuracy",
        "test_mean_class_accuracy",
        "test_f1_score",
    ):
        aggregate[metric]["mean_pm_std"] = "{:.6f} +/- {:.6f}".format(
            aggregate[metric]["mean"],
            aggregate[metric]["std"],
        )

    payload = {
        "experiment_name": experiment_name,
        "ablation_type": ablation_type,
        "seeds": seeds,
        "epochs": args.epochs,
        "full_model_reference": "full_model_edgegat_jk025_bisym_10k_edgecount",
        "protocol": {
            "gat_hidden_dim": args.GAT_hidden_dim,
            "num_layers": args.num_layers,
            "gat_heads": args.GAT_heads,
            "graph_dropout": args.graph_dropout,
            "attention_dropout": args.attention_dropout,
            "jk_residual_alpha": args.jk_residual_alpha,
            "classifier_hidden_dim": getattr(args, "classifier_hidden_dim", 64),
            "classifier_dropout": getattr(args, "classifier_dropout", 0.2),
            "symmetry_loss_weight": args.symmetry_loss_weight,
            "symmetry_loss_warmup_epochs": args.symmetry_loss_warmup_epochs,
            "consistency_target": args.consistency_target,
            "batch_size": args.batch_size,
        },
        "runs": runs,
        "aggregate": aggregate,
    }
    save_json(summary_dir / f"{run_label}_seed_test_metrics_summary.json", payload)
    with open(summary_dir / f"{run_label}_seed_test_metrics.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(runs[0].keys()))
        writer.writeheader()
        writer.writerows(runs)
    print(
        f"{ablation_type} {run_label}-seed summary: "
        f"OA {aggregate['test_overall_accuracy']['mean_pm_std']}; "
        f"F1 {aggregate['test_f1_score']['mean_pm_std']}",
        flush=True,
    )
    return payload


def write_five_seed_ablation_summary(args, ablation_type, experiment_name, seeds):
    return write_seed_ablation_summary(args, ablation_type, experiment_name, seeds, "five")


def write_three_seed_ablation_summary(args, ablation_type, experiment_name, seeds):
    return write_seed_ablation_summary(args, ablation_type, experiment_name, seeds, "three")


def run_seed_ablation_experiments(args, seeds, run_label):
    if args.ablation_type == "all":
        ablation_types = build_standard_ablation_plan()
    elif args.ablation_type in build_standard_ablation_plan():
        ablation_types = [args.ablation_type]
    else:
        raise ValueError(f"--run_{run_label}_seeds supports only the two standard ablation types.")

    script_path = Path(__file__).resolve()
    print(f"Running {run_label}-seed ablations for seeds: {seeds}", flush=True)
    for ablation_type in ablation_types:
        experiment_name = standard_ablation_experiment_name(args, ablation_type)
        expected_dataset_signature = standard_ablation_dataset_signature(args, ablation_type)
        print(
            f"\n========== {ablation_type}: {len(seeds)} runs x {args.epochs} epochs ==========" ,
            flush=True,
        )
        for index, seed in enumerate(seeds, start=1):
            run_dir = Path(args.output_root) / args.dataset / f"{experiment_name}_seed{seed}"
            state = "fresh" if args.overwrite_output else resolve_run_state(
                run_dir,
                expected_dataset_signature=expected_dataset_signature,
            )
            if state == "complete":
                print(f"{ablation_type} seed {seed} ({index}/{len(seeds)}): complete, skipping.", flush=True)
                continue

            command = [
                sys.executable,
                str(script_path),
                "--ablation_type",
                ablation_type,
                "--experiment_name",
                experiment_name,
                "--with_symmetry_data_root",
                args.with_symmetry_data_root,
                "--without_symmetry_data_root",
                args.without_symmetry_data_root,
            ] + build_common_subprocess_args(
                args,
                include_run_control=False,
                seed_override=seed,
            )
            command.append("--resume" if state == "resume" else "--overwrite_output")
            print(
                f"\n===== {ablation_type} seed {seed} ({index}/{len(seeds)}): state={state} =====",
                flush=True,
            )
            result = subprocess.run(command, cwd=str(script_path.parent))
            if result.returncode != 0:
                raise RuntimeError(
                    f"{ablation_type} seed {seed} failed with exit code {result.returncode}"
                )
        write_seed_ablation_summary(args, ablation_type, experiment_name, seeds, run_label)


def run_five_seed_ablation_experiments(args):
    seeds = parse_five_seed_values(args.five_seed_values, args.seed)
    run_seed_ablation_experiments(args, seeds, "five")


def run_three_seed_ablation_experiments(args):
    seeds = parse_three_seed_values(args.three_seed_values, args.seed)
    run_seed_ablation_experiments(args, seeds, "three")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--label_smoothing", type=float, default=0.02)
    parser.add_argument("--use_class_balanced_loss", action="store_true", default=True)
    parser.add_argument(
        "--disable_class_balanced_loss",
        action="store_false",
        dest="use_class_balanced_loss",
    )
    parser.add_argument("--class_weight_power", type=float, default=0.5)
    parser.add_argument("--class_weight_max", type=float, default=3.0)
    parser.add_argument(
        "--symmetry_loss_weight",
        type=float,
        default=0.2,
        help="Weight for the symmetry consistency loss. Used only by symmetry-prior branches.",
    )
    parser.add_argument("--symmetry_loss_warmup_epochs", type=int, default=10)
    parser.add_argument(
        "--consistency_target",
        choices=["logits", "embedding"],
        default="logits",
        help="Consistency target for the symmetry-prior ablation.",
    )
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--pin_memory", action="store_true")
    parser.add_argument("--max_train_batches", type=int, default=0)
    parser.add_argument("--max_eval_batches", type=int, default=0)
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

    parser.add_argument("--face_made_fea_dim", type=int, default=13)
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
    parser.add_argument("--jk_residual_alpha", type=float, default=0.25)
    parser.add_argument("--classifier_hidden_dim", type=int, default=64)
    parser.add_argument("--classifier_dropout", type=float, default=0.2)
    parser.add_argument(
        "--use_grad_checkpoint",
        action="store_true",
        default=False,
        help="Match the full-model checkpointing setting. Disabled by default.",
    )
    parser.add_argument("--max_grad_norm", type=float, default=1.0)

    parser.add_argument("--dataset", default="sheet_metal")
    parser.add_argument(
        "--ablation_type",
        default="all",
        choices=[
            "all",
            "low_data_symmetry",
            "low_data_no_domain_knowledge",
            "no_domain_knowledge",
            "no_edge_enhanced_gat",
            "no_domain_no_edge_enhanced_gat",
        ],
        help="'all' runs only no_domain_knowledge and no_edge_enhanced_gat. Low-data runs require explicit selection.",
    )
    parser.add_argument("--experiment_name", default=None)
    parser.add_argument("--label_class_num", type=int, default=13)
    parser.add_argument(
        "--selection_metric",
        default="val_overall_accuracy",
        choices=["val_overall_accuracy", "val_mean_class_accuracy", "val_f1_score"],
    )
    parser.add_argument("--overwrite_output", action="store_true")
    parser.add_argument(
        "--keep_existing_output",
        action="store_false",
        dest="overwrite_output",
        help="Keep an existing run directory instead of deleting it before training.",
    )
    parser.set_defaults(overwrite_output=False)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--use_symmetry_test_postprocess",
        action="store_true",
        help="Apply hard symmetry post-processing during test. Disabled by default.",
    )
    parser.add_argument(
        "--output_root",
        default=str(Path(__file__).resolve().parents[1] / 'data' / 'training_results'),
    )
    parser.add_argument(
        "--data_root",
        default=None,
        help="Optional override for the H5 dataset root.",
    )
    parser.add_argument(
        "--with_symmetry_data_root",
        default=str(Path(__file__).resolve().parents[1] / 'data' / 'with_symmetry_prior'),
    )
    parser.add_argument(
        "--without_symmetry_data_root",
        default=str(Path(__file__).resolve().parents[1] / 'data' / 'without_symmetry_prior'),
    )
    parser.add_argument(
        "--symmetry_metric_data_root",
        default=None,
        help="Optional H5 root with symmetry pair information used only for symmetry-specific evaluation metrics.",
    )
    parser.add_argument(
        "--low_data_train_ratios",
        default="0.10,0.20,0.30",
        help="Comma-separated train ratios for low-data symmetry-prior experiments.",
    )
    parser.add_argument(
        "--low_data_epochs",
        type=int,
        default=100,
        help="Fixed epoch budget used by the low-data symmetry-prior experiments.",
    )
    parser.add_argument(
        "--low_data_batch_size",
        type=int,
        default=64,
        help="Fixed batch size used by the low-data symmetry-prior experiments.",
    )
    parser.add_argument(
        "--low_data_experiment_prefix",
        default="low_data_100epoch_gated_symmetry_embedding",
        help="Experiment-name prefix for low-data symmetry-prior experiments.",
    )
    parser.add_argument(
        "--low_data_dataset_root",
        default=str(Path(__file__).resolve().parents[1] / 'data' / 'low_data_subsets'),
        help="Where automatically generated low-data H5 subsets are stored.",
    )
    parser.add_argument(
        "--low_data_retry_count",
        type=int,
        default=2,
        help="Automatic retries after a low-data child experiment fails.",
    )
    parser.add_argument(
        "--allow_smaller_batch_on_retry",
        action="store_true",
        help="Allow recovery retries to halve batch size. Disabled by default to preserve experimental comparability.",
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
        help="Run the selected standard ablation(s) for five seeds and write mean +/- std test summaries.",
    )
    parser.add_argument(
        "--run_three_seeds",
        action="store_true",
        help="Run the selected standard ablation(s) for three seeds and write mean +/- std test summaries.",
    )
    parser.add_argument(
        "--five_seed_values",
        default="",
        help="Optional comma-separated five seeds. Default: seed, seed+1, ..., seed+4.",
    )
    parser.add_argument(
        "--three_seed_values",
        default="",
        help="Optional comma-separated three seeds. Default: seed, seed+1, seed+2.",
    )

    args = parser.parse_args()
    if args.run_three_seeds and args.run_five_seeds:
        raise ValueError("Choose only one of --run_three_seeds or --run_five_seeds.")
    if args.run_three_seeds:
        run_three_seed_ablation_experiments(args)
        sys.exit(0)
    if args.run_five_seeds:
        run_five_seed_ablation_experiments(args)
        sys.exit(0)
    if args.ablation_type == "all":
        run_all_ablation_experiments(args)
        sys.exit(0)
    if args.ablation_type == "low_data_symmetry":
        run_low_data_symmetry_experiments(args)
        sys.exit(0)
    if args.ablation_type == "low_data_no_domain_knowledge":
        run_low_data_no_domain_knowledge_experiments(args)
        sys.exit(0)

    if args.ablation_type == "no_domain_knowledge":
        use_symmetry_prior = False
        use_consistency_loss = False
        default_experiment_name = "ablation_no_domain_knowledge_current_smgnn_classifier_matched_10k"
        default_data_root = args.without_symmetry_data_root
    elif args.ablation_type == "no_edge_enhanced_gat":
        use_symmetry_prior = True
        use_consistency_loss = True
        default_experiment_name = "ablation_no_edge_enhanced_gat_current_smgnn_classifier_matched_10k"
        default_data_root = args.with_symmetry_data_root
    else:
        use_symmetry_prior = False
        use_consistency_loss = False
        default_experiment_name = "ablation_no_domain_no_edge_enhanced_gat_10k"
        default_data_root = args.without_symmetry_data_root

    if args.experiment_name is None:
        args.experiment_name = default_experiment_name
    if args.data_root is None:
        args.data_root = default_data_root

    seed_everything(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print_device_info(device)

    run_dir = Path(args.output_root) / args.dataset / f"{args.experiment_name}_seed{args.seed}"
    train_h5_file_path, val_h5_file_path, test_h5_file_path = resolve_h5_paths(args.data_root)
    metric_data_root = args.symmetry_metric_data_root
    if metric_data_root is None and use_symmetry_prior:
        metric_data_root = args.data_root
    elif metric_data_root is None and not use_symmetry_prior:
        metric_data_root = args.with_symmetry_data_root
    metric_train_h5, metric_val_h5, metric_test_h5 = resolve_h5_paths(metric_data_root) if metric_data_root else (None, None, None)
    h5_paths = (train_h5_file_path, val_h5_file_path, test_h5_file_path)
    metric_paths = (metric_train_h5, metric_val_h5, metric_test_h5) if metric_train_h5 else None
    split_stats = validate_h5_splits(
        h5_paths,
        args.label_class_num,
        require_no_virtual_edges=not use_symmetry_prior,
        metric_paths=metric_paths,
    )
    dataset_signature = compute_dataset_signature(h5_paths, metric_paths=metric_paths)
    resolve_run_mode(run_dir, args)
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
    save_json(
        run_dir / "class_weights.json",
        {
            "use_class_balanced_loss": bool(args.use_class_balanced_loss),
            "class_weight_power": args.class_weight_power,
            "class_weight_max": args.class_weight_max,
            "train_label_counts": train_label_counts.tolist(),
            "class_weights": class_weights.detach().cpu().tolist() if class_weights is not None else None,
        },
    )

    if not args.resume:
        save_json(run_dir / "config.json", vars(args))
        save_json(
            run_dir / "dataset_paths.json",
            {
                "train_h5_file_path": train_h5_file_path,
                "val_h5_file_path": val_h5_file_path,
                "test_h5_file_path": test_h5_file_path,
                "symmetry_metric_train_h5_file_path": metric_train_h5,
                "symmetry_metric_val_h5_file_path": metric_val_h5,
                "symmetry_metric_test_h5_file_path": metric_test_h5,
                "uses_symmetry_prior": use_symmetry_prior,
                "uses_symmetry_consistency_loss": use_consistency_loss,
                "symmetry_consistency_target": args.consistency_target if use_consistency_loss else None,
                "uses_separate_gated_symmetry_branch": use_symmetry_prior,
                "symmetry_loss_weight": args.symmetry_loss_weight if use_consistency_loss else 0.0,
                "symmetry_loss_warmup_epochs": args.symmetry_loss_warmup_epochs if use_consistency_loss else 0,
                "uses_symmetry_test_postprocess": use_symmetry_prior and args.use_symmetry_test_postprocess,
                "ablation_type": args.ablation_type,
                "split_stats": split_stats,
                "dataset_signature": dataset_signature,
            },
        )

    train_dataset, train_loader = build_loader(
        train_h5_file_path,
        args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        symmetry_pair_file_path=metric_train_h5,
    )
    val_dataset, val_loader = build_loader(
        val_h5_file_path,
        args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        symmetry_pair_file_path=metric_val_h5,
    )
    test_dataset, test_loader = build_loader(
        test_h5_file_path,
        args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        symmetry_pair_file_path=metric_test_h5,
    )

    if args.ablation_type == "no_domain_knowledge":
        encoder = NoDomainKnowledgeEncoder(
            made_face_fea_dim=args.face_made_fea_dim,
            face_grid_input_fea_dim=args.face_grid_dim,
            auto_face_fea_dim=args.face_auto_fea_dim,
            made_edge_fea_dim=args.edge_made_fea_dim,
            edge_grid_input_fea_dim=args.edge_grid_dim,
            auto_edge_fea_dim=args.edge_auto_fea_dim,
            gat_hidden_dim=args.GAT_hidden_dim,
            gat_heads=args.GAT_heads,
            num_layers=args.num_layers,
            graph_dropout=args.graph_dropout,
            attention_dropout=args.attention_dropout,
            use_grad_checkpoint=args.use_grad_checkpoint,
            jk_residual_alpha=args.jk_residual_alpha,
        ).to(device)
    elif args.ablation_type == "no_edge_enhanced_gat":
        encoder = NoEdgeEnhancedGCNEncoder(
            made_face_fea_dim=args.face_made_fea_dim,
            face_grid_input_fea_dim=args.face_grid_dim,
            auto_face_fea_dim=args.face_auto_fea_dim,
            gat_hidden_dim=args.GAT_hidden_dim,
            gat_heads=args.GAT_heads,
            num_layers=args.num_layers,
            graph_dropout=args.graph_dropout,
            use_grad_checkpoint=args.use_grad_checkpoint,
        ).to(device)
    else:
        if NoDomainNoEdgeEnhancedGCNEncoder is None:
            raise ModuleNotFoundError(
                "models_no_domain_no_EdgeEnhancedGAT.py is missing; "
                "cannot run no_domain_no_edge_enhanced_gat."
            )
        encoder = NoDomainNoEdgeEnhancedGCNEncoder(
            made_face_fea_dim=args.face_made_fea_dim,
            face_grid_input_fea_dim=args.face_grid_dim,
            auto_face_fea_dim=args.face_auto_fea_dim,
            gat_hidden_dim=args.GAT_hidden_dim,
            gat_heads=args.GAT_heads,
            num_layers=args.num_layers,
        ).to(device)
    classifier = Classifier(
        hidden_channels=args.GAT_hidden_dim * args.GAT_heads,
        class_num=args.label_class_num,
        mlp_hidden_channels=args.classifier_hidden_dim,
        dropout=args.classifier_dropout,
    ).to(device)

    optimizer_encoder = optim.Adam(encoder.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    optimizer_classifier = optim.Adam(classifier.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler_encoder = optim.lr_scheduler.CosineAnnealingLR(
        optimizer_encoder,
        T_max=max(1, args.epochs),
    )
    scheduler_classifier = optim.lr_scheduler.CosineAnnealingLR(
        optimizer_classifier,
        T_max=max(1, args.epochs),
    )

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
        epoch_symmetry_loss_weight = (
            effective_symmetry_loss_weight(
                args.symmetry_loss_weight,
                epoch,
                args.symmetry_loss_warmup_epochs,
            )
            if use_consistency_loss
            else 0.0
        )

        train_start = time.time()
        train_metrics = train_one_epoch(
            encoder,
            classifier,
            optimizer_encoder,
            optimizer_classifier,
            train_loader,
            device,
            args.label_class_num,
            use_consistency_loss=use_consistency_loss,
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
                use_consistency_loss=use_consistency_loss,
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
            use_consistency_loss=use_consistency_loss,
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
                row["train_loss"],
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
        scheduler_encoder.step()
        scheduler_classifier.step()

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
            use_consistency_loss=use_consistency_loss,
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
        use_consistency_loss=use_consistency_loss,
        symmetry_loss_weight=args.symmetry_loss_weight,
        class_weights=class_weights,
        label_smoothing=args.label_smoothing,
        consistency_target=args.consistency_target,
        use_symmetry_postprocess=use_symmetry_prior and args.use_symmetry_test_postprocess,
        max_batches=args.max_eval_batches,
    )
    summary = {
        "best_epoch": best_epoch,
        "selection_metric": args.selection_metric,
        "best_val_score": best_val_score,
        "best_model_train_metrics": best_model_train_metrics,
        "test_metrics": test_metrics,
        "total_training_time_sec": total_training_time_sec,
        "dataset_signature": dataset_signature,
        "training_objective": {
            "label_smoothing": args.label_smoothing,
            "use_class_balanced_loss": bool(args.use_class_balanced_loss),
            "class_weight_power": args.class_weight_power,
            "class_weight_max": args.class_weight_max,
            "max_grad_norm": args.max_grad_norm,
            "symmetry_loss_weight": args.symmetry_loss_weight if use_consistency_loss else 0.0,
            "symmetry_loss_warmup_epochs": args.symmetry_loss_warmup_epochs if use_consistency_loss else 0,
            "consistency_target": args.consistency_target if use_consistency_loss else None,
        },
        "trainable_parameters": sum(parameter.numel() for parameter in encoder.parameters())
        + sum(parameter.numel() for parameter in classifier.parameters()),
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


