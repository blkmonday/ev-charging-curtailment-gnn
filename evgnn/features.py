import pandas as pd
from .config import CONFIG


def clean_train_mask(nodes, cfg=CONFIG):
  """Rows safe to compute baseline from: training period and not attacked"""
  windows = sorted(nodes["window"].unique())
  cutoff = windows[int(len(windows) * cfg["train_frac"])]
  return (nodes["window"] < cutoff) & (nodes["label"] == 0)

RATIO_COLS = ["power_mean", "power_std", "energy_sum", "n_sessions"]

def add_ratio_features(nodes, cfg=CONFIG):
    """Divides each nodes value by the stations own clean training baseline"""
    nodes = nodes.copy()
    safe = nodes[clean_train_mask(nodes, cfg)]


    for col in RATIO_COLS:
        baseline = safe.groupby("station_id")[col].median()
        nodes[f"{col}_ratio"] = nodes[col]/nodes["station_id"].map(baseline).replace(0, pd.NA)
        

    return nodes
      