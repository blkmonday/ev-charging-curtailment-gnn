import pandas as pd
from .config import CONFIG



def aggregate_windows(sess, cfg=CONFIG):
  """One row per station(station_id, window). """
  sess = sess.copy()
  sess["window"] = sess["start"].dt.floor(cfg["window"])

  grouped = sess.groupby(["station_id", "window"], observed=True)

  
  nodes = grouped.agg(
    n_sessions=("energy_kwh", "size"),
    energy_sum=("energy_kwh", "sum"),
    charge_hours_sum=("charge_hours", "sum"),
    power_std=("avg_power_kw", "std"),
    power_mean=("avg_power_kw", "mean"),
    site=("site","first")

    ).reset_index()
  nodes["power_std"] = nodes["power_std"].fillna(0.0)

  return nodes

if __name__ == "__main__":
  from.data import load_raw,build_sessions, filter_sessions
  raw = load_raw()

  sessions, _ = filter_sessions(build_sessions(raw))
  nodes = aggregate_windows(sessions)
  print(f"{len(sessions):,} sessions -> {len(nodes):,} nodes")
  print(nodes.head(5).to_string(index=False))

