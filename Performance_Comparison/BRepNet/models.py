from collections import OrderedDict

import torch
import torch.nn as nn


def build_matrix_psi(xf, xe, xc, kf, ke, kc):
    face_terms = torch.flatten(xf[kf], 1)
    edge_terms = torch.flatten(xe[ke], 1)
    coedge_terms = torch.flatten(xc[kc], 1)
    return torch.cat([face_terms, edge_terms, coedge_terms], dim=1)


def max_pool_coedges_to_edges(ze, ce):
    return torch.max(ze[ce], dim=1)[0]


def max_pool_coedges_to_faces(zf, cf, csf):
    num_filters = zf.size(1)
    padding = torch.zeros(1, num_filters, device=zf.device, dtype=zf.dtype)
    zf_padded = torch.cat([zf, padding], dim=0)
    small_face_features = torch.max(zf_padded[cf], dim=1)[0]

    pooled = [small_face_features]
    for single_face_coedges in csf:
        single_face_coedges = single_face_coedges.to(zf.device)
        pooled.append(torch.max(zf[single_face_coedges], dim=0)[0].reshape(1, num_filters))
    return torch.cat(pooled, dim=0)


class BRepNetMLP(nn.Module):
    def __init__(self, num_layers, input_size, hidden_size, output_size, final_layer, dropout):
        super().__init__()
        layers = OrderedDict()
        for layer_index in range(num_layers):
            is_first = layer_index == 0
            is_last = layer_index == num_layers - 1

            in_features = input_size if is_first else hidden_size
            out_features = output_size if is_last else hidden_size
            use_bias = not (final_layer and is_last)

            layers[f"linear_{layer_index}"] = nn.Linear(in_features, out_features, bias=use_bias)
            if dropout and dropout > 0.0:
                layers[f"dropout_{layer_index}"] = nn.Dropout(p=dropout)
            if not (final_layer and is_last):
                layers[f"relu_{layer_index}"] = nn.ReLU()
        self.mlp = nn.Sequential(layers)

    def forward(self, psi):
        return self.mlp(psi)


class BRepNetLayer(nn.Module):
    def __init__(self, num_mlp_layers, input_size, output_size, dropout):
        super().__init__()
        self.output_size = output_size
        self.mlp = BRepNetMLP(
            num_layers=num_mlp_layers,
            input_size=input_size,
            hidden_size=3 * output_size,
            output_size=3 * output_size,
            final_layer=False,
            dropout=dropout,
        )

    def forward(self, xf, xe, xc, kf, ke, kc, ce, cf, csf):
        psi = build_matrix_psi(xf, xe, xc, kf, ke, kc)
        z = self.mlp(psi)

        zc = z[:, : self.output_size]
        ze = z[:, self.output_size : 2 * self.output_size]
        zf = z[:, 2 * self.output_size :]

        he = max_pool_coedges_to_edges(ze, ce)
        hf = max_pool_coedges_to_faces(zf, cf, csf)
        return hf, he, zc


class BRepNetFaceOutputLayer(nn.Module):
    def __init__(self, num_mlp_layers, input_size, output_size, dropout):
        super().__init__()
        self.mlp = BRepNetMLP(
            num_layers=num_mlp_layers,
            input_size=input_size,
            hidden_size=output_size,
            output_size=output_size,
            final_layer=True,
            dropout=dropout,
        )

    def forward(self, xf, xe, xc, kf, ke, kc, cf, csf):
        psi = build_matrix_psi(xf, xe, xc, kf, ke, kc)
        z = self.mlp(psi)
        return max_pool_coedges_to_faces(z, cf, csf)


class NativeBRepNet(nn.Module):
    """BRepNet for preprocessed STEP-derived NPZ data, without PyTorch Lightning."""

    def __init__(
        self,
        face_feature_dim,
        edge_feature_dim,
        coedge_feature_dim,
        num_classes,
        num_layers=5,
        num_mlp_layers=2,
        num_filters=84,
        dropout=0.3,
        face_kernel_size=2,
        edge_kernel_size=5,
        coedge_kernel_size=6,
    ):
        super().__init__()
        if num_layers < 2:
            raise ValueError("BRepNet needs at least an input layer and an output layer.")

        first_input_size = (
            face_kernel_size * face_feature_dim
            + edge_kernel_size * edge_feature_dim
            + coedge_kernel_size * coedge_feature_dim
        )
        hidden_input_size = num_filters * (face_kernel_size + edge_kernel_size + coedge_kernel_size)

        self.layers = nn.ModuleList()
        self.layers.append(BRepNetLayer(num_mlp_layers, first_input_size, num_filters, dropout))
        for _ in range(2, num_layers):
            self.layers.append(BRepNetLayer(num_mlp_layers, hidden_input_size, num_filters, dropout))

        self.output_layer = BRepNetFaceOutputLayer(num_mlp_layers, hidden_input_size, num_filters, dropout)
        self.classification_layer = nn.Linear(num_filters, num_classes)

    def forward(self, batch):
        xf = batch["face_features"]
        xe = batch["edge_features"]
        xc = batch["coedge_features"]
        kf = batch["face_kernel_tensor"]
        ke = batch["edge_kernel_tensor"]
        kc = batch["coedge_kernel_tensor"]
        ce = batch["coedges_of_edges"]
        cf = batch["coedges_of_small_faces"]
        csf = batch["coedges_of_big_faces"]

        for layer in self.layers:
            xf, xe, xc = layer(xf, xe, xc, kf, ke, kc, ce, cf, csf)

        face_embeddings = self.output_layer(xf, xe, xc, kf, ke, kc, cf, csf)
        return self.classification_layer(face_embeddings)


