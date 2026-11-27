import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.nn import LayerNorm, Linear, ReLU
from torch_geometric.nn import DeepGCNLayer, GATConv


def split_real_edges(edge_index, edge_made_fea):
    """Drop symmetry virtual edges if a symmetry-prior H5 file is passed by mistake."""
    if edge_made_fea.numel() == 0:
        return edge_index, edge_made_fea.new_zeros((0,), dtype=torch.bool)
    real_mask = edge_made_fea[:, -1] != -1
    return edge_index[:, real_mask], real_mask


class NoDomainKnowledgeEncoder(nn.Module):
    """Same EdgeEnhancedGAT encoder as the full model, without symmetry prior logic."""

    def __init__(
        self,
        made_face_fea_dim=13,
        face_grid_input_fea_dim=7,
        auto_face_fea_dim=16,
        made_edge_fea_dim=8,
        edge_grid_input_fea_dim=12,
        auto_edge_fea_dim=16,
        gat_hidden_dim=64,
        gat_heads=2,
        num_layers=6,
        graph_dropout=0.15,
        attention_dropout=0.05,
        use_grad_checkpoint=False,
        jk_residual_alpha=0.25,
    ):
        super().__init__()
        face_vec_input_dim = made_face_fea_dim + auto_face_fea_dim
        edge_vec_dim = made_edge_fea_dim + auto_edge_fea_dim

        self.face_cnn_layers = nn.Sequential(
            nn.Conv2d(face_grid_input_fea_dim, 16, kernel_size=3),
            nn.Conv2d(16, 32, kernel_size=3),
            nn.Conv2d(32, 64, kernel_size=3),
            nn.AdaptiveAvgPool2d(output_size=1),
            nn.Flatten(),
            nn.Linear(64, auto_face_fea_dim),
        )

        self.edge_cnn_layers = nn.Sequential(
            nn.Conv1d(edge_grid_input_fea_dim, 16, kernel_size=3),
            nn.Conv1d(16, 32, kernel_size=3),
            nn.Conv1d(32, 64, kernel_size=3),
            nn.AdaptiveAvgPool1d(output_size=1),
            nn.Flatten(),
            nn.Linear(64, auto_edge_fea_dim),
        )

        self.reshape_layer = nn.Linear(face_vec_input_dim, gat_hidden_dim * gat_heads)
        self.face_vec_norm = LayerNorm(face_vec_input_dim, elementwise_affine=True)
        self.edge_vec_norm = LayerNorm(edge_vec_dim, elementwise_affine=True)
        self.gcn_layers = nn.ModuleList()
        self.graph_dropout = float(graph_dropout)
        self.use_grad_checkpoint = bool(use_grad_checkpoint)
        self.jk_residual_alpha = max(0.0, min(1.0, float(jk_residual_alpha)))

        for k in range(1, num_layers + 1):
            conv = GATConv(
                in_channels=gat_hidden_dim * gat_heads,
                out_channels=gat_hidden_dim,
                heads=gat_heads,
                concat=True,
                negative_slope=0.2,
                dropout=attention_dropout,
                edge_dim=edge_vec_dim,
            )
            norm = LayerNorm(gat_hidden_dim * gat_heads, elementwise_affine=True)
            act = ReLU(inplace=True)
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
        face_uv_fea = self.face_cnn_layers(face_uv_grid)
        face_fea_vec = torch.cat((face_made_fea, face_uv_fea), dim=1)
        face_fea_vec = self.face_vec_norm(face_fea_vec)

        real_adj_index, real_edge_mask = split_real_edges(adj_index, edge_made_fea)
        edge_u_fea = self.edge_cnn_layers(edge_u_grid[real_edge_mask])
        edge_fea_vec = torch.cat((edge_made_fea[real_edge_mask], edge_u_fea), dim=1)
        edge_fea_vec = self.edge_vec_norm(edge_fea_vec)

        x = self.reshape_layer(face_fea_vec)
        jk_sum = x
        jk_count = 1

        for layer in self.gcn_layers:
            x = layer(x, real_adj_index, edge_fea_vec)
            jk_sum = jk_sum + x
            jk_count += 1

        if self.jk_residual_alpha > 0:
            jk_mean = jk_sum / float(jk_count)
            x = (1.0 - self.jk_residual_alpha) * x + self.jk_residual_alpha * jk_mean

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


