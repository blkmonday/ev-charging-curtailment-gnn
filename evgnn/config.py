"""Every methodological choice for the project, in one place.

Used by: data.py (and, as the project grows, nodes.py / attack.py / graph.py / models.py)
"""

import json
from pathlib import Path
import pandas as pd

# One seed for every random choice in the pipeline. Attack injection is random;
# without a fixed seed the reported numbers drift between runs and nothing reproduces.
SEED = 42

# Built from __file__ so the paths work no matter which directory you run from.
#   __file__      = .../ev-gnn/evgnn/config.py
#   .parent       = .../ev-gnn/evgnn
#   .parent.parent= .../ev-gnn          <- the project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"        # the Palo Alto session CSV
OUT_DIR = PROJECT_ROOT / "output"       # metrics tables, saved config
FIG_DIR = PROJECT_ROOT / "figures"      # figures for the paper

CONFIG = {
  
  # --- data scope (data.py) ---------------------------------------------------------
  # Every value below is a claim the paper has to defend. The comment is the defence.

  # 2011-2015 has too few sessions per day to build a useful daily graph from.
  "date_start": "2016-01-01",

  # Stops before 2020 on purpose. COVID collapsed commuter-lot demand mid-year, which
  # shifts each station's "normal". Since detection measures power RELATIVE to a
  # station's own baseline, a structural break in that baseline muddies the result.
  "date_end": "2019-12-31",

  # 3 minutes. Below this, someone plugged in and walked away dividing energy by a
  # near-zero duration produces a nonsense kW. Drops 2,708 sessions.
  "min_charge_hours": .05,

  # A station needs history before it can have a "normal" to deviate from. On this
  # dataset the date filter already removes the only station group under this bar
  # (SHERMAN, installed Dec 2020), so it currently drops 0 kept as a guard.
  "min_sessions_per_station": 500,

  # Physical sanity bounds on derived power (energy_kwh / charge_hours).
  # Floor 0.2: catches true junk (the minimum observed is 0.002 kW) without cutting
  #   healthy Level 1 charging, which normally runs 0.89-1.28 kW. A floor of 1.0 would
  #   have removed 816 real Level 1 sessions.
  # Ceiling 7.2: the Level 2 hardware maximum. The raw file contains values up to
  #   419 kW, which are recording errors. Together these drop 104 sessions.
  "power_min_kw": 0.2,
  "power_max_kw": 7.2,

  # --- node definition (nodes.py) ---
  "window": "1D",

  # --- threat model(attacks.py) ---
  "attack_window_fraction": 0.15,  #share of windows containing an attack
  "curtail_alphas": [0.3, 0.5, 0.7], #how hard:severe, moderate, subtle
  "coord_sizes": [1, 2 , 4, 8], #how many stations hit together
  "coordinate_within_site": True, #prefer co-located stations

  # -- split --
  "train_frac": 0.70,

  "val_frac": 0.10
}
