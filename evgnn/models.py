import numpy as np 
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_fscore_support, average_precision_score

from .config import CONFIG, SEED
from .features import RATIO_COLS

FEATURES = [f"{c}_ratio" for c in RATIO_COLS]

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