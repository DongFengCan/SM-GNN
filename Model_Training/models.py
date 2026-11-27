import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.nn import LayerNorm, ReLU, Linear
from torch_geometric.nn import DeepGCNLayer, GATConv, GCNConv
import torch


def split_real_and_symmetry_edges(edge_index, edge_made_fea):
    symmetry_mask = edge_made_fea[:, -1] == -1
    real_mask = ~symmetry_mask
    return edge_index[:, real_mask], real_mask, edge_index[:, symmetry_mask]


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


class Classifier(nn.Module):
    def __init__(self, hidden_channels, class_num, mlp_hidden_channels=0, dropout=0.2):
        super(Classifier, self).__init__()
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
        x = self.fc(x)

        return x


class My_Rep_Encoder(nn.Module):
    def __init__(self, made_face_fea_dim = 10, face_grid_input_fea_dim = 7, auto_face_fea_dim = 16,
                       made_edge_fea_dim =  7, edge_grid_input_fea_dim = 12,auto_edge_fea_dim = 16,
                       GAT_hidden_dim = 32, GAT_heads = 2,num_layers=4,
                       graph_dropout=0.15, attention_dropout=0.05, use_grad_checkpoint=False,
                       jk_residual_alpha=0.25):

        super().__init__()

        Face_vec_input_dim = made_face_fea_dim + auto_face_fea_dim

        edge_vec_dim = made_edge_fea_dim + auto_edge_fea_dim


        self.Face_CNN_layers = nn.Sequential(
                               nn.Conv2d(in_channels=face_grid_input_fea_dim, out_channels=16,kernel_size=3),
                               nn.Conv2d(in_channels=16,out_channels=32, kernel_size=3),
                               nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3),
                               nn.AdaptiveAvgPool2d(output_size=1),
                               nn.Flatten(),
                               nn.Linear(64, auto_face_fea_dim)
                               )


        self.Edge_CNN_layers = nn.Sequential(
                               nn.Conv1d(in_channels=edge_grid_input_fea_dim, out_channels=16, kernel_size=3),
                               nn.Conv1d(in_channels=16, out_channels=32, kernel_size=3),
                               nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3),
                               nn.AdaptiveAvgPool1d(output_size=1),
                               nn.Flatten(),
                               nn.Linear(64, auto_edge_fea_dim)
                               )


        # self.conv1 = GATConv(in_channels=1433,out_channels=64,heads=4,concat=False,negative_slope=0.2,dropout=0.1)
        # self.conv2 = GATConv(in_channels=64, out_channels=7, heads=1, concat=False, negative_slope=0.2, dropout=0.1)


        self.Reshape_layer = nn.Linear(Face_vec_input_dim, GAT_hidden_dim*GAT_heads)
        self.Face_vec_norm = LayerNorm(Face_vec_input_dim, elementwise_affine=True)
        self.Edge_vec_norm = LayerNorm(edge_vec_dim, elementwise_affine=True)
        self.GCN_layers = nn.ModuleList()
        self.Symmetry_fusion = GatedSymmetryFusion(GAT_hidden_dim * GAT_heads)


        self.graph_dropout = float(graph_dropout)
        self.use_grad_checkpoint = bool(use_grad_checkpoint)
        self.jk_residual_alpha = max(0.0, min(1.0, float(jk_residual_alpha)))

        for k in range(1, num_layers + 1):
            #EdgeEnhancedGAT = GAT + Norm + relu + Dropout
            conv = GATConv(in_channels=GAT_hidden_dim*GAT_heads, out_channels=GAT_hidden_dim, heads=GAT_heads, concat=True,
                           negative_slope=0.2, dropout=attention_dropout,edge_dim=edge_vec_dim)
            norm = LayerNorm(GAT_hidden_dim*GAT_heads, elementwise_affine=True)
            act = ReLU(inplace=True)


            layer = DeepGCNLayer(conv, norm, act, block='res+', dropout=graph_dropout, ckpt_grad=self.use_grad_checkpoint)
            self.GCN_layers.append(layer)
            Face_vec_input_dim = GAT_hidden_dim*GAT_heads


    def forward(self, face_made_fea:Tensor, face_uv_grid: Tensor,edge_made_fea:Tensor, edge_u_grid: Tensor,adj_index: Tensor):


        face_uv_fea = self.Face_CNN_layers(face_uv_grid)
        face_fea_vec = torch.cat((face_made_fea,face_uv_fea),dim=1)  #batch [26] 10+16
        face_fea_vec = self.Face_vec_norm(face_fea_vec)


        real_adj_index, real_edge_mask, symmetry_adj_index = split_real_and_symmetry_edges(
            adj_index,
            edge_made_fea,
        )
        edge_u_fea = self.Edge_CNN_layers(edge_u_grid[real_edge_mask])
        edge_fea_vec = torch.cat((edge_made_fea[real_edge_mask], edge_u_fea), dim=1)
        edge_fea_vec = self.Edge_vec_norm(edge_fea_vec)


        x = self.Reshape_layer(face_fea_vec)
        jk_sum = x
        jk_count = 1


        for layer in self.GCN_layers:
            x = layer(x, real_adj_index, edge_fea_vec)
            jk_sum = jk_sum + x
            jk_count += 1

        if self.jk_residual_alpha > 0:
            jk_mean = jk_sum / float(jk_count)
            x = (1.0 - self.jk_residual_alpha) * x + self.jk_residual_alpha * jk_mean

        x = self.Symmetry_fusion(x, symmetry_adj_index)
        x = F.dropout(x, p=self.graph_dropout, training=self.training)

        return x


