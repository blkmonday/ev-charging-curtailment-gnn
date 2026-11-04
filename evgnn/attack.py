import numpy as np
import pandas as pd
from .config import CONFIG, SEED

def apply_curtailment(sess, station_ids, window, alpha):
  """Curtailment is given stations during one window
  
  The attacker caps current, so power drops, Parking duration is set by the drivers day, not the car, so
  charge_hours is not changed and the energy delivered falls instead.
  """

  hit = (sess["station_id"].isin(station_ids)) & (sess["window"] == window)

  sess.loc[hit, "energy_kwh"] = sess.loc[hit, "energy_kwh"] * alpha
  sess.loc[hit, "avg_power_kw"] = (
    sess.loc[hit, "energy_kwh"] / sess.loc[hit, "charge_hours"]
    )
  
  return sess, int(hit.sum())
  

def inject(sess, episodes, cfg=CONFIG):
  sess = sess.copy()
  sess["window"] = sess["start"].dt.floor(cfg["window"])

  for window, stations, alpha in episodes:
    sess, n = apply_curtailment(sess, stations, window, alpha)

  
  return sess

def pick_stations(active, k, site_of, rng, within_site=True):
    """k stations for one episode, filling from one site first when within_site."""
    if not within_site:
        return list(rng.choice(active, size=k, replace=False))

    anchor = rng.choice(active)
    same = [s for s in active if site_of[s] == site_of[anchor]]
    chosen = list(rng.choice(same, size=min(k, len(same)), replace=False))

    if len(chosen) < k:
        taken = set(chosen)
        rest = [s for s in active if s not in taken]
        chosen += list(rng.choice(rest, size=k - len(chosen), replace=False))

    return chosen

def plan_episodes(nodes, cfg=CONFIG, seed=SEED):
  """decides which windows get attacked, by which stations, at what alpha"
  returns a list of (window, [station_ids, alpha])
  """
  rng = np.random.default_rng(seed)


  windows = sorted(nodes["window"].unique())
  n_attacks = int(len(windows) * cfg["attack_window_fraction"])
  chosen = rng.choice(windows, size=n_attacks, replace=False)
  site_of = dict(zip(nodes["station_id"], nodes["site"]))

  episodes = []
  for window in chosen:
      active = nodes[nodes["window"] == window]["station_id"].unique()


      k = rng.choice(cfg[("coord_sizes")])    #<-how many stations
      k = min(k,len(active))    #doesnt ask for more than exit

      stations = pick_stations(active, k, site_of, rng, cfg["coordinate_within_site"])

      alpha = rng.choice(cfg["curtail_alphas"])    #how hard the attack hits

      episodes.append((window, list(stations), alpha))


  return episodes

def build_labeled_nodes(sess, episodes, cfg=CONFIG):

    """Injects the episodes, re aggregate and label each nodes 0/1
    
    Returns nodes with 'label", 'coord+size', and 'alpha' columns
      """
    from .nodes import aggregate_windows

    attacked = {}
    for window, stations, alpha in episodes:
       for station in stations:
           attacked[(station, window)] = (len(stations), float(alpha))

    nodes = aggregate_windows(inject(sess, episodes), cfg)

    keys = list(zip(nodes["station_id"], nodes["window"]))
    nodes["label"] = [1 if k in attacked else 0 for k in keys]
    nodes["coord_size"] = [attacked.get(k, (0, 0.0))[0] for k in keys]
    nodes["alpha"] = [attacked.get(k, (0, 0.0))[1] for k in keys]

    return nodes