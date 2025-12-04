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

from sklearn.model_selection import train_test_split

device = "cuda" if torch.cuda.is_available() else "cpu"
print("DEVICE =", device)

# ============================================================
# Normalization
# ============================================================
def normalize_landmarks(lm: np.ndarray) -> np.ndarray:
    """
    lm: (21, 3) numpy array
    1) wrist(0) 기준 translation
    2) 평균 거리 기반 scale normalize
    """
    lm = lm.astype(np.float32)

    # 1) translation (wrist -> origin)
    root = lm[0].copy()
    lm -= root

    # 2) scale (mean distance)
    dist = np.linalg.norm(lm, axis=1).mean()
    if dist < 1e-6:
        dist = 1.0
    lm /= dist

    return lm

# ============================================================
# Augmentation (정규화 이후 좌표 기준)
# ============================================================
def augment_landmarks(lm: np.ndarray) -> np.ndarray:
    """
    lm: (21,3) normalization까지 끝난 좌표
    augmentation: 회전, 스케일, 좌우 플립, 노이즈
    """
    lm = lm.copy()

    # 1) 작은 회전 (x-y 평면에서 -20° ~ +20°)
    if random.random() < 0.7:
        angle = np.deg2rad(random.uniform(-20, 20))
        c, s = np.cos(angle), np.sin(angle)
        R = np.array([[c, -s],
                      [s,  c]], dtype=np.float32)
        xy = lm[:, :2]
        xy = xy @ R.T
        lm[:, :2] = xy

    # 2) 스케일 변화 (0.9 ~ 1.1배)
    if random.random() < 0.7:
        scale = random.uniform(0.9, 1.1)
        lm[:, :3] *= scale

    # 3) 좌우 플립 (x축 반전)
    if random.random() < 0.5:
        lm[:, 0] *= -1.0

    # 4) 작은 가우시안 노이즈
    if random.random() < 0.7:
        noise = np.random.normal(0, 0.02, size=lm.shape).astype(np.float32)
        lm += noise

    return lm

# ============================================================
# Dataset
# ============================================================
class HandDataset(Dataset):
    def __init__(self, df: pd.DataFrame,
                 use_normalize: bool = True,
                 augment: bool = False):
        self.df = df.reset_index(drop=True)
        labels = sorted(self.df["label"].unique())
        self.label_map = {k: i for i, k in enumerate(labels)}
        self.use_normalize = use_normalize
        self.augment = augment

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        lm = row.iloc[2:].values.astype(float).reshape(21, 3)

        # 정규화 여부
        if self.use_normalize:
            lm = normalize_landmarks(lm)

        # train일 때만 augmentation
        if self.augment:
            lm = augment_landmarks(lm)

        y = torch.tensor(self.label_map[row["label"]], dtype=torch.long)
        return lm, y

# ============================================================
# Edge Index (hand skeleton)
# ============================================================
def build_edge_index():
    edges = []
    fingers = [
        [0,1,2,3,4],
        [0,5,6,7,8],
        [0,9,10,11,12],
        [0,13,14,15,16],
        [0,17,18,19,20],
    ]
    for f in fingers:
        for i in range(len(f)-1):
            a,b = f[i], f[i+1]
            edges.append([a,b])
            edges.append([b,a])
    return torch.tensor(edges, dtype=torch.long).t()  

edge_index = build_edge_index()  # CPU 기준, 나중에 g.to(device)

# ============================================================
# Collate functions
# ============================================================
def collate_mlp(batch):
    X, Y = [], []
    for lm, y in batch:
        X.append(torch.tensor(lm.reshape(-1), dtype=torch.float32))  # (63,)
        Y.append(y)
    return torch.stack(X), torch.stack(Y)

def collate_cnn(batch):
    X, Y = [], []
    for lm, y in batch:
        X.append(torch.tensor(lm.reshape(1, -1), dtype=torch.float32))  # (1,63)
        Y.append(y)
    return torch.stack(X), torch.stack(Y)

def collate_gnn(batch):
    graphs, ys = [], []
    E = edge_index.size(1)
    for lm, y in batch:
        x = torch.tensor(lm, dtype=torch.float32)  # (21,3)

        # dummy edge_attr (GINEConv 위해 필요)
        edge_attr = torch.ones(E, 3, dtype=torch.float32)

        g = Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr
        )
        g.batch = torch.zeros(21, dtype=torch.long)
        graphs.append(g)
        ys.append(y)
    return graphs, torch.stack(ys)

# ============================================================
# 모델 정의 (MLP / CNN / GNN / GT1 / GT2 / GT3)
# ============================================================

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

# ============================================================
# Early Stopping
# ============================================================
class EarlyStopping:
    def __init__(self, patience=20):
        self.patience = patience
        self.best_loss = None
        self.counter = 0
        self.stop = False
        self.best_state = None

    def __call__(self, val_loss, model):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.best_state = model.state_dict()
        elif val_loss > self.best_loss:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop = True
        else:
            self.best_loss = val_loss
            self.best_state = model.state_dict()
            self.counter = 0

# ============================================================
# Train / Eval
# ============================================================
def train_epoch(model, loader, optimizer, model_type):
    model.train()
    total, correct, loss_sum = 0, 0, 0.0

    for batch in loader:
        optimizer.zero_grad()

        if model_type in ["MLP", "CNN"]:
            x, y = batch
            x, y = x.to(device), y.to(device)
            pred = model(x)
        else:
            graphs, y = batch
            y = y.to(device)
            preds = []
            for g in graphs:
                g = g.to(device)
                preds.append(model(g))
            pred = torch.cat(preds, dim=0)

        loss = F.cross_entropy(pred, y)
        loss.backward()
        optimizer.step()

        loss_sum += loss.item() * y.size(0)
        correct += (pred.argmax(1) == y).sum().item()
        total += y.size(0)

    return loss_sum / total, correct / total

@torch.no_grad()
def eval_epoch(model, loader, model_type):
    model.eval()
    total, correct, loss_sum = 0, 0, 0.0

    for batch in loader:
        if model_type in ["MLP", "CNN"]:
            x, y = batch
            x, y = x.to(device), y.to(device)
            pred = model(x)
        else:
            graphs, y = batch
            y = y.to(device)
            preds = []
            for g in graphs:
                g = g.to(device)
                preds.append(model(g))
            pred = torch.cat(preds, dim=0)

        loss = F.cross_entropy(pred, y)
        loss_sum += loss.item() * y.size(0)
        correct += (pred.argmax(1) == y).sum().item()
        total += y.size(0)

    return loss_sum / total, correct / total

# ============================================================
# Load Data (공통)
# ============================================================
df = pd.read_csv("hand_landmarks.csv")
idx_all = list(range(len(df)))
train_idx, test_idx = train_test_split(idx_all, test_size=0.2, random_state=42)

# ============================================================
# 4가지 설정 (norm on/off × aug on/off)
# ============================================================
EPOCHS = 500
PATIENCE = 30

all_scores = {}  # {(norm,aug): {model_name: acc}}

for use_norm in [0, 1]:
    for use_aug in [0, 1]:
        print(f"\n\n==================== SETTING: norm={use_norm}, aug={use_aug} ====================")

        # Dataset / Loader 생성
        train_ds = HandDataset(
            df.iloc[train_idx],
            use_normalize=bool(use_norm),
            augment=bool(use_aug)
            
        )
        
        print(f"\n[Check] Label Mapping: {train_ds.label_map}")
        # 예시 출력: {'BACK': 0, 'GO': 1, 'LEFT': 2, 'RIGHT': 3, 'STOP': 4}
        test_ds = HandDataset(
            df.iloc[test_idx],
            use_normalize=bool(use_norm),
            augment=False       # test는 항상 augmentation X
        )

        loader_tr = {
            "MLP":   DataLoader(train_ds, 32, shuffle=True, collate_fn=collate_mlp),
            "CNN":   DataLoader(train_ds, 32, shuffle=True, collate_fn=collate_cnn),
            "GCN":   DataLoader(train_ds, 1, shuffle=True, collate_fn=collate_gnn),
            "GAT":   DataLoader(train_ds, 1, shuffle=True, collate_fn=collate_gnn),
            "SAGE":  DataLoader(train_ds, 1, shuffle=True, collate_fn=collate_gnn),
            "GIN":   DataLoader(train_ds, 1, shuffle=True, collate_fn=collate_gnn),
            "GINE":  DataLoader(train_ds, 1, shuffle=True, collate_fn=collate_gnn),
            "GCNII": DataLoader(train_ds, 1, shuffle=True, collate_fn=collate_gnn),
            "GT1":   DataLoader(train_ds, 1, shuffle=True, collate_fn=collate_gnn),
            "GT2":   DataLoader(train_ds, 1, shuffle=True, collate_fn=collate_gnn),
            "GT3":   DataLoader(train_ds, 1, shuffle=True, collate_fn=collate_gnn),
        }

        loader_te = {
            "MLP":   DataLoader(test_ds, 32, collate_fn=collate_mlp),
            "CNN":   DataLoader(test_ds, 32, collate_fn=collate_cnn),
            "GCN":   DataLoader(test_ds, 1, collate_fn=collate_gnn),
            "GAT":   DataLoader(test_ds, 1, collate_fn=collate_gnn),
            "SAGE":  DataLoader(test_ds, 1, collate_fn=collate_gnn),
            "GIN":   DataLoader(test_ds, 1, collate_fn=collate_gnn),
            "GINE":  DataLoader(test_ds, 1, collate_fn=collate_gnn),
            "GCNII": DataLoader(test_ds, 1, collate_fn=collate_gnn),
            "GT1":   DataLoader(test_ds, 1, collate_fn=collate_gnn),
            "GT2":   DataLoader(test_ds, 1, collate_fn=collate_gnn),
            "GT3":   DataLoader(test_ds, 1, collate_fn=collate_gnn),
        }

        # 11개 모델 생성
        models = {
            "MLP":   MLP(),
            "CNN":   CNN(),
            "GCN":   GCN(),
            "GAT":   GAT(),
            "SAGE":  SAGE(),
            "GIN":   GIN(),
            "GINE":  GINE(),
            "GCNII": GCNII(),
            "GT1":   GraphTransformerV1(),
            "GT2":   GraphTransformerV2(),
            "GT3":   GraphTransformerV3(),
        }

        model_scores = {}

        for name, model in models.items():
            print(f"\n---------- Training {name} (norm={use_norm}, aug={use_aug}) ----------")

            model = model.to(device)
            optimizer = optim.Adam(model.parameters(), lr=0.001)
            es = EarlyStopping(patience=PATIENCE)

            train_losses, test_losses, test_accs = [], [], []

            for epoch in range(EPOCHS):
                tr_loss, tr_acc = train_epoch(model, loader_tr[name], optimizer, name)
                te_loss, te_acc = eval_epoch(model, loader_te[name], name)

                train_losses.append(tr_loss)
                test_losses.append(te_loss)
                test_accs.append(te_acc)

                print(f"[{name}] Epoch {epoch:03d} | "
                      f"train_loss={tr_loss:.4f} | test_loss={te_loss:.4f} | "
                      f"train_acc={tr_acc:.3f} | test_acc={te_acc:.3f}")

                es(te_loss, model)
                if es.stop:
                    print("EARLY STOPPING TRIGGERED")
                    break

            # best state 로드 & 저장
            model.load_state_dict(es.best_state)
            model_path = f"best_{name}_norm{use_norm}_aug{use_aug}.pt"
            torch.save(model.state_dict(), model_path)
            print(f"SAVED → {model_path}")

            best_acc = max(test_accs)
            model_scores[name] = best_acc

            # 개별 loss/acc plot 저장
            plt.figure(figsize=(6,4))
            plt.plot(train_losses, label="train loss")
            plt.plot(test_losses, label="test loss")
            plt.plot(test_accs, label="test acc")
            plt.legend()
            plt.title(f"{name} (norm={use_norm}, aug={use_aug})")
            plt.grid()
            plt.tight_layout()
            plt.savefig(f"{name}_norm{use_norm}_aug{use_aug}_plot.png")
            plt.close()

        # 이번 설정의 결과 저장
        all_scores[(use_norm, use_aug)] = model_scores

        # 설정별 성능 비교 그래프
        sorted_scores = dict(sorted(model_scores.items(),
                                    key=lambda x: x[1],
                                    reverse=True))

        plt.figure(figsize=(10,6))
        plt.bar(sorted_scores.keys(), sorted_scores.values())
        plt.xticks(rotation=45)
        plt.ylim(0, 1)
        plt.ylabel("Best Test Accuracy")
        plt.title(f"Model Comparison (norm={use_norm}, aug={use_aug})")
        for i, (k, v) in enumerate(sorted_scores.items()):
            plt.text(i, v + 0.01, f"{v:.2f}", ha='center')
        plt.tight_layout()
        plt.savefig(f"model_comparison_norm{use_norm}_aug{use_aug}.png")
        plt.close()

        print(f"\n===== Scores (norm={use_norm}, aug={use_aug}) =====")
        print(sorted_scores)

# 전체 요약 출력
print("\n\n==================== ALL SETTINGS SUMMARY ====================")
for (use_norm, use_aug), scores in all_scores.items():
    print(f"\n--- norm={use_norm}, aug={use_aug} ---")
    for k, v in sorted(scores.items(), key=lambda x: x[1], reverse=True):
        print(f"{k}: {v:.4f}")
