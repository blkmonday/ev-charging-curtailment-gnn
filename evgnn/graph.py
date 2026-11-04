"""Station day nodes -> graphs
Two edge types:
site_edges chargers at one address share a transformer and a management system
corr_edges stations whose daily power tracks each in which catches coordination the atacjers chose 
"""


from itertools import combinations

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data


from .config import CONFIG, SEED
from .features import FEATURES, Xy

def site_edges(nodes):
    """Undirected station pairs that share a physical address """""
    pairs = set()
    for site, group in nodes.groupby("site"):
        stations = sorted(group["station_id"].unique())
        for a, b in combinations(stations, 2):
            pairs.add((a, b))
    return sorted(pairs)



def build_graphs(nodes, pairs):
    """One graph per window, with site edges and corr edges"""
    graphs = []
    for window, group in nodes.groupby("window"):
        group = group.reset_index(drop=True)
        index_of = {s: i for i, s in enumerate(group["station_id"])}

        src, dst = [],[]
        for a, b in pairs:
            if a in index_of and b in index_of:
                src += [index_of[a], index_of[b]]
                dst += [index_of[b], index_of[a]]

        X, y = Xy(group)
        graphs.append(Data(
            x=torch.tensor(X, dtype=torch.float),
            y=torch.tensor(y, dtype=torch.float),
            edge_index=torch.tensor([src, dst], dtype=torch.long),
            window=window,
            coord_size=torch.tensor(group["coord_size"].to_numpy(), dtype=torch.long),
            alpha=torch.tensor(group["alpha"].to_numpy(), dtype=torch.float)
        ))
    return graphs 

def split_graphs(graphs, cfg=CONFIG):
    """Same time ordered cuttoffs as models.time_split, applied to the graphs list"""
    windows = sorted(g.window for g in graphs)
    w_train = windows[int(len(windows) * cfg["train_frac"])] 
    w_val = windows[int(len(windows) * (cfg["train_frac"] + cfg["val_frac"]))]

    train = [g for g in graphs if g.window < w_train]
    val = [g for g in graphs if w_train <= g.window < w_val]
    test = [g for g in graphs if g.window >= w_val]
    return train, val, test
