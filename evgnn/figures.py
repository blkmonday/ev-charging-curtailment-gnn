import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .config import FIG_DIR

def plot_attack(clean, attacked, station, start, end, name="attack_demo"):
  """Daily power for one station, clean vs attacked."""

  c = clean[(clean.station_id == station) & clean.window.between(start, end)]
  a = attacked[(attacked.station_id == station) & attacked.window.between(start, end)]

  fig, ax = plt.subplots(figsize=(11, 4))
  ax.plot(c.window, c.power_mean, color="#9aa0a6", linewidth=3, label="clean")
  ax.plot(a.window, a.power_mean, color="#eb6834", linewidth=1.5, label="attacked")

  ax.set_ylabel("daily mean power (kW)")
  ax.set_title(f"{station} — coordinated curtailment, alpha = 0.3")
  ax.legend()
  fig.autofmt_xdate()

  FIG_DIR.mkdir(parents=True, exist_ok=True)
  path = FIG_DIR / f"{name}.png"
  fig.savefig(path, dpi=200, bbox_inches="tight")
  print("saved", path)

if __name__ == "__main__":
  from .data import load_raw, build_sessions, filter_sessions
  from .nodes import aggregate_windows
  from .attack import inject

  sessions, _ = filter_sessions(build_sessions(load_raw()))

  episodes = [
    (pd.Timestamp("2016-03-07"), ["BRYANT #1", "BRYANT #2"], 0.3),
    (pd.Timestamp("2016-03-14"), ["BRYANT #1", "BRYANT #2"], 0.3),
    (pd.Timestamp("2016-03-21"), ["BRYANT #1", "BRYANT #2"], 0.3),
      ]

  clean = aggregate_windows(sessions)
  attacked = aggregate_windows(inject(sessions, episodes))

  plot_attack(clean, attacked, "BRYANT #1",
              pd.Timestamp("2016-03-01"), pd.Timestamp("2016-03-31"))