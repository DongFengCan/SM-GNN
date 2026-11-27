import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.nn import LayerNorm, Linear, ReLU
from torch_geometric.nn import DeepGCNLayer, GCNConv


def split_real_and_symmetry_edges(edge_index, edge_made_fea):
    symmetry_mask = edge_made_fea[:, -1] == -1
    real_mask = ~symmetry_mask
    return edge_index[:, real_mask], edge_index[:, symmetry_mask]


def make_bidirectional_edge_index(edge_index):
    if edge_index.numel() == 0:
        return edge_index
    return torch.cat((edge_index, edge_index.flip(0)), dim=1)


class GatedSymmetryFusion(nn.Module):
    """Fuse non-local symmetry messages separately from physical topology."""

    def __init__(self, hidden_dim):
        super().__init__()
        self.symmetry_conv = GCNConv(
            hidden_dim,
            hidden_dim,
            add_self_loops=False,
            normalize=True,
            bias=False,
        )
        self.gate = Linear(hidden_dim * 2, hidden_dim)
        nn.init.xavier_uniform_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -2.0)

    def forward(self, local_embedding, symmetry_edge_index):
        if symmetry_edge_index.numel() == 0:
            return local_embedding
        symmetry_edge_index = make_bidirectional_edge_index(symmetry_edge_index)
        symmetry_update = torch.tanh(self.symmetry_conv(local_embedding, symmetry_edge_index))
        gate = torch.sigmoid(self.gate(torch.cat((local_embedding, symmetry_update), dim=1)))
        return local_embedding + gate * symmetry_update


class NoEdgeEnhancedGCNEncoder(nn.Module):
    """Replace EdgeEnhancedGAT with standard GCNConv while keeping symmetry prior usable."""

    def __init__(
        self,
        made_face_fea_dim=13,
        face_grid_input_fea_dim=7,
        auto_face_fea_dim=16,
        gat_hidden_dim=64,
        gat_heads=2,
        num_layers=6,
        graph_dropout=0.15,
        use_grad_checkpoint=False,
    ):
        super().__init__()
        face_vec_input_dim = made_face_fea_dim + auto_face_fea_dim
        hidden_dim = gat_hidden_dim * gat_heads

        self.face_cnn_layers = nn.Sequential(
            nn.Conv2d(face_grid_input_fea_dim, 16, kernel_size=3),
            nn.Conv2d(16, 32, kernel_size=3),
            nn.Conv2d(32, 64, kernel_size=3),
            nn.AdaptiveAvgPool2d(output_size=1),
            nn.Flatten(),
            nn.Linear(64, auto_face_fea_dim),
        )

        self.reshape_layer = nn.Linear(face_vec_input_dim, hidden_dim)
        self.face_vec_norm = LayerNorm(face_vec_input_dim, elementwise_affine=True)
        self.gcn_layers = nn.ModuleList()
        self.symmetry_fusion = GatedSymmetryFusion(hidden_dim)
        self.graph_dropout = float(graph_dropout)
        self.use_grad_checkpoint = bool(use_grad_checkpoint)

        for k in range(1, num_layers + 1):
            conv = GCNConv(hidden_dim, hidden_dim)
            norm = LayerNorm(hidden_dim, elementwise_affine=True)
            act = ReLU(inplace=True)
            # Keep the full-model residual block and dropout protocol; only GATConv
            # is replaced by GCNConv in this ablation.
            layer = DeepGCNLayer(
                conv,
                norm,
                act,
                block="res+",
                dropout=self.graph_dropout,
                ckpt_grad=self.use_grad_checkpoint,
            )
            self.gcn_layers.append(layer)

    def forward(
        self,
        face_made_fea: Tensor,
        face_uv_grid: Tensor,
        edge_made_fea: Tensor,
        edge_u_grid: Tensor,
        adj_index: Tensor,
    ):
        del edge_u_grid

        face_uv_fea = self.face_cnn_layers(face_uv_grid)
        face_fea_vec = torch.cat((face_made_fea, face_uv_fea), dim=1)
        face_fea_vec = self.face_vec_norm(face_fea_vec)

        real_adj_index, symmetry_adj_index = split_real_and_symmetry_edges(adj_index, edge_made_fea)
        x = self.reshape_layer(face_fea_vec)
        for layer in self.gcn_layers:
            x = layer(x, real_adj_index)

        x = self.symmetry_fusion(x, symmetry_adj_index)
        return F.dropout(x, p=self.graph_dropout, training=self.training)


class Classifier(nn.Module):
    """Match the full-model classifier in every standard ablation."""

    def __init__(self, hidden_channels, class_num, mlp_hidden_channels=0, dropout=0.2):
        super().__init__()
        if mlp_hidden_channels and mlp_hidden_channels > 0:
            self.fc = nn.Sequential(
                Linear(hidden_channels, mlp_hidden_channels),
                LayerNorm(mlp_hidden_channels, elementwise_affine=True),
                ReLU(inplace=True),
                nn.Dropout(dropout),
                Linear(mlp_hidden_channels, class_num),
            )
        else:
            self.fc = Linear(hidden_channels, class_num)

    def forward(self, x):
        return self.fc(x)


