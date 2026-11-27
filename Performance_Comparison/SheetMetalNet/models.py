import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.nn import LayerNorm, Linear, ReLU
from torch_geometric.nn import DeepGCNLayer, GINEConv, MLP


class SMNetEncoder(nn.Module):
    """Sheet-metalNet encoder from the original paper code, adapted to configurable features."""

    def __init__(self, in_channels, hidden_channels, num_layers, edge_vec_dim):
        super().__init__()
        self.layers = nn.ModuleList()

        for k in range(1, num_layers + 1):
            mlp = MLP([in_channels, hidden_channels, hidden_channels])
            conv = GINEConv(nn=mlp, train_eps=True, edge_dim=edge_vec_dim)
            norm = LayerNorm(hidden_channels, elementwise_affine=True)
            act = ReLU(inplace=True)
            layer = DeepGCNLayer(conv, norm, act, block="res+", dropout=0.2, ckpt_grad=k % 3)
            self.layers.append(layer)
            in_channels = hidden_channels

    def forward(self, feature_vector: Tensor, adj_index: Tensor, edge_vector: Tensor):
        x = self.layers[0].conv(feature_vector, adj_index, edge_vector)
        for layer in self.layers[1:]:
            x = layer(x, adj_index, edge_vector)

        x = self.layers[0].act(self.layers[0].norm(x))
        return F.dropout(x, p=0.2, training=self.training)


class Classifier(nn.Module):
    def __init__(self, hidden_channels, class_num):
        super().__init__()
        self.fc = Linear(hidden_channels, class_num)

    def forward(self, x):
        return self.fc(x)


