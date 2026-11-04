import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import pandas as pd

from .config import FIG_DIR

# Colour follows the model, never its rank in the data, so a figure drawn with a
# subset of models keeps every line the same colour it had before. Marker shape
# repeats the distinction, so the lines stay separable in greyscale and for
# colour-blind readers.
MODEL_ORDER = ["LR", "GCN", "SAGE"]
MODEL_COLOR = {"LR": "#2a78d6", "GCN": "#eb6834", "SAGE": "#1baf7a"}
MODEL_MARKER = {"LR": "o", "GCN": "s", "SAGE": "^"}

INK = "#0b0b0b"
INK_SOFT = "#52514e"
GRID = "#e5e4e0"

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

def recall_by_k(df):
    """long sweep rows -> mean and sd of recall per model per k."""
    rows = df[df["slice"].str.startswith("k=")].copy()
    rows["k"] = rows["slice"].str.removeprefix("k=").astype(int)
    return rows.groupby(["model", "k"])["recall"].agg(["mean", "std"]).reset_index()


def plot_recall_vs_k(df, name="recall_vs_k"):
  """Mean recall against coordination size, one line per model.

  Error bars are the standard deviation across sweep seeds, where each seed
  redraws both the attack episodes and the model initialisation. A rising line
  whose error bars do not swamp the rise is the paper's central claim: detection
  improves as the attack becomes more coordinated.
  """
  g = recall_by_k(df)

  fig, ax = plt.subplots(figsize=(7, 4.5))

  for model in MODEL_ORDER:
    part = g[g["model"] == model].sort_values("k")
    if part.empty:
      continue
    ax.errorbar(part["k"], part["mean"], yerr=part["std"],
                color=MODEL_COLOR[model], marker=MODEL_MARKER[model],
                markersize=8, linewidth=2, capsize=4, label=model, zorder=3)
    # Direct label at the line end: the green passes CVD checks but sits under
    # 3:1 contrast on white, so identity can't rest on colour alone.
    last = part.iloc[-1]
    ax.annotate(model, (last["k"], last["mean"]), xytext=(10, 0),
                textcoords="offset points", color=INK_SOFT,
                va="center", fontsize=10)

  ax.set_xscale("log", base=2)
  ax.set_xticks(sorted(g["k"].unique()))
  ax.xaxis.set_major_formatter(ScalarFormatter())
  ax.set_xlabel("stations curtailed together (k)", color=INK_SOFT)
  ax.set_ylabel("recall", color=INK_SOFT)
  ax.set_ylim(0, 1.05)
  ax.set_xlim(right=sorted(g["k"].unique())[-1] * 1.45)

  ax.grid(axis="y", color=GRID, linewidth=0.8)
  ax.set_axisbelow(True)
  ax.spines["top"].set_visible(False)
  ax.spines["right"].set_visible(False)
  ax.spines["left"].set_color(GRID)
  ax.spines["bottom"].set_color(GRID)
  ax.tick_params(colors=INK_SOFT)
  ax.legend(frameon=False, loc="lower right", labelcolor=INK)

  FIG_DIR.mkdir(parents=True, exist_ok=True)
  path = FIG_DIR / f"{name}.png"
  fig.savefig(path, dpi=200, bbox_inches="tight")
  print("saved", path)


if __name__ == "__main__":
  from .data import load_raw, build_sessions, filter_sessions
  from .nodes import aggregate_windows
  from .attack import inject
  from .config import OUT_DIR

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

  sweep_csv = OUT_DIR / "sweep.csv"
  if sweep_csv.exists():
    plot_recall_vs_k(pd.read_csv(sweep_csv))
  else:
    print(f"no {sweep_csv} yet - run python -m evgnn.sweep first")
      