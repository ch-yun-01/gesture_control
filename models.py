import math
import random

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt

from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Data
import torch_geometric.nn as pyg_nn

# ---------- MLP ----------
class MLP(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(63, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 5)
        )
    def forward(self, x):
        return self.fc(x)

# ---------- CNN ----------
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv1d(1, 32, 3)
        self.c2 = nn.Conv1d(32, 64, 3)
        self.fc = nn.Sequential(
            nn.Linear(64 * 59, 128),
            nn.ReLU(),
            nn.Linear(128, 5)
        )
    def forward(self, x):
        x = F.relu(self.c1(x))
        x = F.relu(self.c2(x))
        x = x.view(x.size(0), -1)
        return self.fc(x)

# ---------- GCN ----------
class GCN(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.c1 = pyg_nn.GCNConv(3, hidden)
        self.c2 = pyg_nn.GCNConv(hidden, hidden)
        self.fc = nn.Sequential(
            nn.Linear(21 * hidden, 128),
            nn.ReLU(),
            nn.Linear(128, 5)
        )
    def forward(self, g):
        x = F.relu(self.c1(g.x, g.edge_index))
        x = F.relu(self.c2(x, g.edge_index))
        x = x.view(1, -1)
        return self.fc(x)

# ---------- GAT ----------
class GAT(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.g1 = pyg_nn.GATConv(3, hidden, heads=4, concat=False)
        self.g2 = pyg_nn.GATConv(hidden, hidden, heads=4, concat=False)
        self.fc = nn.Sequential(
            nn.Linear(21 * hidden, 128),
            nn.ReLU(),
            nn.Linear(128, 5)
        )
    def forward(self, g):
        x = F.relu(self.g1(g.x, g.edge_index))
        x = F.relu(self.g2(x, g.edge_index))
        x = x.view(1, -1)
        return self.fc(x)

# ---------- SAGE ----------
class SAGE(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.s1 = pyg_nn.SAGEConv(3, hidden)
        self.s2 = pyg_nn.SAGEConv(hidden, hidden)
        self.fc = nn.Sequential(
            nn.Linear(21 * hidden, 128),
            nn.ReLU(),
            nn.Linear(128, 5)
        )
    def forward(self, g):
        x = F.relu(self.s1(g.x, g.edge_index))
        x = F.relu(self.s2(x, g.edge_index))
        x = x.view(1, -1)
        return self.fc(x)

# ---------- GIN ----------
class GIN(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        nn1 = nn.Sequential(nn.Linear(3, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        nn2 = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.g1 = pyg_nn.GINConv(nn1)
        self.g2 = pyg_nn.GINConv(nn2)
        self.fc = nn.Sequential(
            nn.Linear(21 * hidden, 128),
            nn.ReLU(),
            nn.Linear(128, 5)
        )
    def forward(self, g):
        x = F.relu(self.g1(g.x, g.edge_index))
        x = F.relu(self.g2(x, g.edge_index))
        x = x.view(1, -1)
        return self.fc(x)

# ---------- GINE ----------
class GINE(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        nn1 = nn.Sequential(
            nn.Linear(3, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden)
        )
        nn2 = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden)
        )
        # 🔥 edge_dim=3 추가
        self.g1 = pyg_nn.GINEConv(nn1, edge_dim=3)
        self.g2 = pyg_nn.GINEConv(nn2, edge_dim=3)

        self.fc = nn.Sequential(
            nn.Linear(21 * hidden, 128),
            nn.ReLU(),
            nn.Linear(128, 5)
        )

    def forward(self, g):
        # g.x : (21,3) 처음엔
        # g.edge_attr : (E,3)
        x = F.relu(self.g1(g.x, g.edge_index, g.edge_attr))
        x = F.relu(self.g2(x, g.edge_index, g.edge_attr))
        x = x.view(1, -1)
        return self.fc(x)


# ---------- GCNII ----------
class GCNII(nn.Module):
    def __init__(self, hidden=64, layers=2):
        super().__init__()
        self.inp = nn.Linear(3, hidden)
        self.layers = nn.ModuleList([
            pyg_nn.GCN2Conv(hidden, alpha=0.1, theta=0.5, layer=i+1)
            for i in range(layers)
        ])
        self.fc = nn.Sequential(
            nn.Linear(21 * hidden, 128),
            nn.ReLU(),
            nn.Linear(128, 5)
        )
    def forward(self, g):
        x = F.relu(self.inp(g.x))
        x0 = x.clone()
        for conv in self.layers:
            x = F.relu(conv(x, x0, g.edge_index))
        x = x.view(1, -1)
        return self.fc(x)

# ---------- GT1: 기존 GraphTransformer (baseline) ----------
class GraphTransformerV1(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.inp = nn.Linear(3, hidden)
        enc = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=8,
            dim_feedforward=128,
            batch_first=True
        )
        self.tf = nn.TransformerEncoder(enc, num_layers=2)
        self.fc = nn.Sequential(
            nn.Linear(21 * hidden, 128),
            nn.ReLU(),
            nn.Linear(128, 5)
        )
    def forward(self, g):
        x = self.inp(g.x).unsqueeze(0)  # (1,21,H)
        x = self.tf(x)[0]               # (21,H)
        x = x.view(1, -1)
        return self.fc(x)

# ---------- GT2: PosEnc + mean pooling ----------
class GraphTransformerV2(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.hidden = hidden
        self.inp = nn.Linear(3, hidden)
        self.pos_emb = nn.Embedding(21, hidden)

        enc = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=4,
            dim_feedforward=128,
            batch_first=True
        )
        self.tf = nn.TransformerEncoder(enc, num_layers=2)

        self.fc = nn.Sequential(
            nn.Linear(hidden, 128),
            nn.ReLU(),
            nn.Linear(128, 5)
        )

    def forward(self, g):
        x = self.inp(g.x)  # (21,H)
        idx = torch.arange(x.size(0), device=x.device)
        x = x + self.pos_emb(idx)

        x = x.unsqueeze(0)        # (1,21,H)
        x = self.tf(x)            # (1,21,H)
        x = x.mean(dim=1)         # (1,H)
        return self.fc(x)

# ---------- GT3: Graphormer-lite ----------
class GraphTransformerV3(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.hidden = hidden
        self.inp = nn.Linear(3, hidden)
        self.pos_emb = nn.Embedding(21, hidden)
        self.edge_in = nn.Linear(3, hidden)

        enc = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=4,
            dim_feedforward=128,
            batch_first=True
        )
        self.tf = nn.TransformerEncoder(enc, num_layers=2)

        self.fc = nn.Sequential(
            nn.Linear(hidden, 128),
            nn.ReLU(),
            nn.Linear(128, 5)
        )

    def forward(self, g):
        x = self.inp(g.x)  # (21,H)
        idx = torch.arange(x.size(0), device=x.device)
        x = x + self.pos_emb(idx)

        # edge_attr 평균으로 global 구조 정보 주입
        if hasattr(g, "edge_attr") and g.edge_attr is not None:
            e = self.edge_in(g.edge_attr).mean(dim=0)  # (H,)
            x = x + e.unsqueeze(0)

        x = x.unsqueeze(0)      # (1,21,H)
        x = self.tf(x)          # (1,21,H)
        x = x.mean(dim=1)       # (1,H)
        return self.fc(x)