import sys
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F


UVNET_ROOT = Path(__file__).resolve().parent
if str(UVNET_ROOT) not in sys.path:
    sys.path.insert(0, str(UVNET_ROOT))

from uvnet.encoders import UVNetCurveEncoder, UVNetGraphEncoder, UVNetSurfaceEncoder


class NonLinearClassifier(nn.Module):
    def __init__(self, input_dim, num_classes, dropout=0.3):
        super().__init__()
        self.linear1 = nn.Linear(input_dim, 512, bias=False)
        self.bn1 = nn.BatchNorm1d(512)
        self.dp1 = nn.Dropout(p=dropout)
        self.linear2 = nn.Linear(512, 256, bias=False)
        self.bn2 = nn.BatchNorm1d(256)
        self.dp2 = nn.Dropout(p=dropout)
        self.linear3 = nn.Linear(256, num_classes)

        for module in self.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.kaiming_uniform_(module.weight.data)
                if module.bias is not None:
                    module.bias.data.fill_(0.0)

    def forward(self, x):
        x = F.relu(self.bn1(self.linear1(x)))
        x = self.dp1(x)
        x = F.relu(self.bn2(self.linear2(x)))
        x = self.dp2(x)
        return self.linear3(x)


class UVNetSegmenterNative(nn.Module):
    """UV-Net face segmentation model without PyTorch Lightning."""

    def __init__(
        self,
        num_classes,
        crv_in_channels=6,
        crv_emb_dim=64,
        srf_emb_dim=64,
        graph_emb_dim=128,
        dropout=0.3,
    ):
        super().__init__()
        self.curv_encoder = UVNetCurveEncoder(in_channels=crv_in_channels, output_dims=crv_emb_dim)
        self.surf_encoder = UVNetSurfaceEncoder(in_channels=7, output_dims=srf_emb_dim)
        self.graph_encoder = UVNetGraphEncoder(srf_emb_dim, crv_emb_dim, graph_emb_dim)
        self.seg = NonLinearClassifier(graph_emb_dim + srf_emb_dim, num_classes, dropout=dropout)

    def forward(self, batched_graph):
        edge_uv = batched_graph.edata["x"]
        face_uv = batched_graph.ndata["x"]

        edge_features = self.curv_encoder(edge_uv)
        face_features = self.surf_encoder(face_uv)
        node_embedding, graph_embedding = self.graph_encoder(batched_graph, face_features, edge_features)

        nodes_per_graph = batched_graph.batch_num_nodes().to(graph_embedding.device)
        graph_embedding = graph_embedding.repeat_interleave(nodes_per_graph, dim=0).to(graph_embedding.device)
        local_global_features = torch.cat((node_embedding, graph_embedding), dim=1)
        return self.seg(local_global_features)


