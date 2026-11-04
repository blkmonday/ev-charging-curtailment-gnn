import numpy as np 
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_fscore_support, average_precision_score

from .config import CONFIG, SEED
from .features import RATIO_COLS, FEATURES, Xy

import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, SAGEConv

from .graph import site_edges, build_graphs, split_graphs


#split by time not randomly

def time_split(nodes, cfg=CONFIG):
    """First 70% of windows train, next 10% val, rest test."""
    windows = sorted(nodes["window"].unique())
    i_train = int(len(windows) * cfg["train_frac"])
    i_val = int(len(windows) * (cfg["train_frac"] + cfg["val_frac"]))

    train = nodes[nodes["window"] < windows [i_train]]
    val = nodes[(nodes["window"] >= windows[i_train]) & (nodes["window"] < windows[i_val])]
    test = nodes[nodes["window"] >= windows[i_val]]
    return train, val, test

#added to fix power_std median from being 0 so the division has something to divide by

def Xy(part):
    """Feature matrix and labels, NaN filled with neutral ratio."""
    X = part[FEATURES].fillna(1.0).astype(float).to_numpy()
    y = part["label"].to_numpy()
    return X, y

def fit_lr(train, seed=SEED):
    """Standardize, then logistic regression weight for the 2% positives"""
    X, y = Xy(train)
    scaler = StandardScaler().fit(X)
    clf = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed)
    clf.fit(scaler.transform(X), y)
    return scaler, clf

def score(model, part):
    """Probability of attack for each node."""
    scaler, clf = model
    X, _ = Xy(part)
    return clf.predict_proba(scaler.transform(X))[:, 1]


def evaluate(y, scores, name, thresh=0.5):
    """Precision / recall / F1 on one threshold, plush threshold free PR_AUC"""
    pred = (scores >= thresh).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(
        y, pred, average="binary", zero_division=0
    )
    return {
        "model": name,
        "precision": p,
        "recall": r,
        "f1": f1,
        "pr_auc": average_precision_score(y, scores),
        "base_rate": y.mean(),
    }

class GCN(torch.nn.Module):
    """Two hop message passing, then per node attack score."""

    def __init__(self, n_features, hidden=32):
        super().__init__()
        self.conv1 = GCNConv(n_features, hidden)
        self.conv2 = GCNConv(hidden, hidden)
        self.out = torch.nn.Linear(hidden, 1)

    def forward(self, x, edge_index):
        h = F.relu(self.conv1(x, edge_index))
        h = F.relu(self.conv2(h, edge_index))
        return self.out(h).squeeze(-1)

def fit_graph_scaler(train_graphs):
    """StandardScaler fitted on the training graphs only"""
    return StandardScaler().fit(np.vstack([g.x.numpy() for g in train_graphs]))

def scale_graphs(graphs, scaler):
    """Copy of the graphs list with standardized features."""
    out = []
    for g in graphs:
        gg = g.clone()
        gg.x = torch.tensor(scaler.transform(g.x.numpy()), dtype=torch.float)
        out.append(gg)
    return out

def fit_gcn(train_graphs, arch=GCN, epochs=30, hidden=32, lr=0.01, seed=SEED):
    """Fit a GCN on the training graphs. Returns (scaler,models), like fit_lr"""
    torch.manual_seed(seed)

    scaler = fit_graph_scaler(train_graphs)
    train = scale_graphs(train_graphs, scaler)

    n_pos = sum(float(g.y.sum()) for g in train)
    n_neg = sum(g.num_nodes for g in train) - n_pos
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(n_neg / n_pos))

    model = arch(train[0].x.shape[1], hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    model.train()
    for epoch in range(epochs):
        for g in train:
            opt.zero_grad()
            loss = loss_fn(model(g.x, g.edge_index), g.y)
            loss.backward()
            opt.step()
    return scaler, model

def score_gcn(model_pair, graphs):
    """Attack probability per node, concatenated in graph order"""
    scaler, model = model_pair
    model.eval()
    out = []
    with torch.no_grad():
        for g in scale_graphs(graphs, scaler):
            out.append(torch.sigmoid(model(g.x, g.edge_index)).numpy())
    return np.concatenate(out)





class SAGE(torch.nn.Module):
    """Same shape as GCN, but concat aggration instead of mean"""
    def __init__(self, n_features, hidden=32):
        super().__init__()
        self.conv1 = SAGEConv(n_features, hidden)
        self.conv2 = SAGEConv(hidden, hidden)
        self.out = torch.nn.Linear(hidden, 1)

    def forward(self, x, edge_index):
        h = F.relu(self.conv1(x, edge_index))
        h = F.relu(self.conv2(h, edge_index))
        return self.out(h).squeeze(-1)   
            



if __name__ == "__main__":
    from .data import load_raw, build_sessions, filter_sessions
    from .nodes import aggregate_windows
    from .attack import plan_episodes, build_labeled_nodes
    from .features import add_ratio_features


    sessions, _= filter_sessions(build_sessions(load_raw()))
    episodes = plan_episodes(aggregate_windows(sessions))
    nodes = add_ratio_features(build_labeled_nodes(sessions, episodes))

    train, val, test = time_split(nodes)
    model = fit_lr(train)

    for name, part in [("val", val), ("test", test)]:
        m = evaluate(part["label"].to_numpy(),score(model, part), f"LR-{name}")
        print(f"{m['model']:<9} P ={m['precision']:.3f} R={m['recall']:.3f} " 
              f"F1={m['f1']:.3f} PR-AUC={m['pr_auc']:.3f} (base {m['base_rate']*100:.2f}%)")

    att = test[test["label"] == 1].assign(pred=(score(model, test)[test["label"] == 1] >= 0.5))
    print("\nrecall by coordination size")
    for k, g in att.groupby("coord_size"):
      print(f"  k={int(k)} n={len(g):>3}  recall={g['pred'].mean():.3f}")
    print("\nrecall by severity")
    for a, g in att.groupby("alpha"):
        print(f"  alpha{a}  n={len(g):>3} recall-{g['pred'].mean():.3f}")