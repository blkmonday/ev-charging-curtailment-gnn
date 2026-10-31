# GNN Detection of Coordinated Charging-Power Curtailment Attacks

**Jai Barber** · Southern University and A&M College

Implementation for the study framed in *Literature Review: GNN Detection of Coordinated
Charging-Power Curtailment Attacks on EV Charging Stations*. The review ends on this gap:

> Nobody I found has used a GNN to catch coordinated curtailment from real station data.

## The idea in one paragraph

A networked Level 2 charger is told by a central management system how much current to
allow. An attacker in that control path lowers the limit. The station still reports a
healthy session — car plugged in, energy flowing, nothing faulted. It is just **slower
than it should be**. A single curtailed station looks like a slow car. Several curtailed
at once, at the same address or across correlated sites, looks like something else — and
that difference is only visible if the detector can see a station's *neighbours*. That is
the argument for a graph neural network over per-station tabular models.

## Status

| Module | State | What it does |
|---|---|---|
| `evgnn/config.py` | **done** | every parameter the paper has to defend, in one dict |
| `evgnn/data.py` | **done** | 85 MB raw CSV → 184,582 clean sessions |
| `evgnn/nodes.py` | **done** | sessions → 37,038 nodes, one per station per day |
| `evgnn/attack.py` | **done** | threat model: coordinated curtailment injection + labels |
| `evgnn/features.py` | **done** | per-station baselines, ratio features |
| `evgnn/models.py` | **baseline done** | time split + logistic regression; GNNs pending |
| `evgnn/figures.py` | **done** | clean vs. curtailed power for one station |
| `evgnn/graph.py` | next | edges, PyG `Data` objects |
| `evgnn/sweep.py` | planned | recall vs. coordination size — the headline figure |

## Running it

```bash
cd ev-gnn
source .venv/bin/activate
python -m evgnn.data
```

Note the `-m` and the dot. `python evgnn/data.py` fails — the modules use relative
imports (`from .config import ...`), which only resolve when Python loads the file as
part of the `evgnn` package.

### Setup from scratch

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python pandas numpy scikit-learn matplotlib
```

Later modules will also need `torch`, `torch_geometric`, and `xgboost`.

### Data

The CSV is **not in this repo** (85 MB). Download *Electric Vehicle Charging Station
Usage (July 2011 – Dec 2020)* from the City of Palo Alto open data portal and place it at:

```
ev-gnn/data/EVChargingStationUsage.csv
```

## Current output

```
184,582 sessions retained
33 stations across 8 sites
2016-01-01 to 2019-12-30

   2,708  charging under 3 minutes
     104  power outside physical bounds
  72,021  outside 2016-2019
       0  station under 500 sessions
       0  missing date / energy / duration
```

Eight sites: BRYANT, CAMBRIDGE, HAMILTON, HIGH, MPL, RINCONADA LIB, TED THOMPSON,
WEBSTER.


Both of these came out of looking at the data rather than from convention, so both need
a sentence in the methods section.

**Stopping at 2019, not 2020.** COVID collapsed commuter-lot demand partway through 2020,
which shifts each station's idea of "normal". Detection measures power *relative to a
station's own baseline*, so a structural break in that baseline muddies every result that
follows. Cutting at 2019 costs a year of data and buys a stable baseline.

**A 0.2 kW power floor, not 1.0.** The floor exists to catch recording errors — the raw
file contains derived values as low as 0.002 kW and as high as 419 kW. But Level 1 ports
normally deliver 0.89–1.28 kW, so a 1.0 floor would have removed **816 healthy Level 1
sessions** along with the junk:

| Floor | Rows dropped | Level 1 among them |
|---|---|---|
| 0.2 | 104 | 35 |
| 0.5 | 261 | 122 |
| 1.0 | 1,241 | 816 |

The ceiling of 7.2 kW is the Level 2 hardware maximum, which is a spec rather than a
round number.

**Filter order affects the reported numbers.** SHERMAN's 39 sessions are all from
December 2020, so the date filter removes them before the session-count filter sees them
— which is why `station under 500 sessions` reports 0 rather than 39. The surviving table
is identical either way, but the drop table a reviewer reads is not.

## Baseline result

```bash
python -m evgnn.models
```

Logistic regression on four per-station ratio features
(`power_mean`, `power_std`, `energy_sum`, `n_sessions`, each divided by that station's
own median over clean training windows). Time-ordered split: 70% train / 10% val / 20%
test, split on **windows**, never rows.

| split | n nodes | attacked | precision | recall | F1 | PR-AUC | base rate |
|---|---|---|---|---|---|---|---|
| train | 24,326 | 591 | — | — | — | — | 2.43% |
| val | 4,230 | 96 | 0.193 | 0.927 | 0.320 | 0.784 | 2.27% |
| test | 8,482 | 129 | 0.190 | 0.868 | 0.311 | 0.701 | 1.52% |

PR-AUC 0.701 against a 1.52% base rate is roughly **46× chance**, so per-station
curtailment is detectable without any graph. Two breakdowns matter more than the
headline numbers.

**Recall is flat in coordination size — the gap this project exists to fill.**

| k (stations hit together) | n | recall |
|---|---|---|
| 1 | 9 | 0.889 |
| 2 | 16 | 0.875 |
| 4 | 32 | 0.781 |
| 8 | 72 | 0.903 |

Eight stations curtailed in lockstep are no more detectable than one. This is not a
tuning failure: logistic regression is a weighted sum of *one node's* features, so
coordination is absent from its input by construction. The same flatness appears
upstream in the raw feature itself (`power_mean_ratio` is 0.48 / 0.50 / 0.51 / 0.47
across k = 1/2/4/8), which confirms the information is missing from the features rather
than being lost by the classifier. Recovering it requires edges.

**Recall collapses on subtle attacks.**

| alpha | n | recall |
|---|---|---|
| 0.3 | 60 | 1.000 |
| 0.5 | 29 | 1.000 |
| 0.7 | 40 | 0.575 |

Curtailment to 70% of normal hides inside ordinary day-to-day variation.

**Where the GNN has to win.** Recall is already 0.87, so there is little headroom on
that axis. The usable weakness is **precision 0.190** — four false alarms per true
detection, which no operator would tolerate. Neighbour context is exactly what
separates "this station is slow" from "this station is slow *and so are its same-site
neighbours*", so precision and PR-AUC are the comparison to report.

Fitted coefficients show why the baseline is blunt:

```
power_mean_ratio     -3.124
n_sessions_ratio     +0.329
energy_sum_ratio     -0.166
power_std_ratio      -0.118
```

One feature dominates by an order of magnitude. The model effectively learned a single
threshold on "power below this station's normal" — high recall, poor precision, which is
what a genuinely weak baseline should look like.

### Methodology notes for the write-up

- **Split on windows, not rows.** A random split would place two stations from the same
  attack episode on opposite sides of the split, letting the model half-memorise the
  episode instead of detecting it.
- **Baselines come from training-period, label-0 windows only** (`features.clean_train_mask`).
  Computing station medians over all data would leak both the test period and the attacks.
- **`StandardScaler` is fitted on train and only applied to val/test**, and is returned
  alongside the classifier so the two cannot be separated.
- **`class_weight="balanced"`.** At a 2.4% positive rate, an unweighted model reaches
  97.6% accuracy by predicting "clean" for everything.
- **Missing ratios are filled with 1.0**, the neutral value, not 0. A station whose
  baseline `power_std` median is 0 yields NaN (68 such rows in test); 1.0 means
  "indistinguishable from this station's normal", whereas 0 would read as a total power
  collapse and manufacture false attacks.
- **One `evaluate()` for every model.** LR, RF, XGBoost, GCN and GraphSAGE are all scored
  by the same function at the same threshold, so the only difference between the tabular
  and graph results is the graph itself.
- **Episodes are planned on the clean node table, before injection**, so which stations
  get attacked is independent of the attack signal.
- **Both a fixed-threshold score and PR-AUC are reported.** Precision/recall at 0.5 can
  be moved by choosing a friendlier threshold; PR-AUC summarises the ranking across all
  thresholds and is the defensible model-to-model comparison.

**Limitation.** Only 9 test-set attacks have k=1, so per-k recall at the small end has
wide error bars. The sweep in `sweep.py` should average over multiple seeds rather than
report a single run.

## Known cleanup

- `data.py` runs its demo block on **import**, not just on `python -m evgnn.data`. Guard
  it with `if __name__ == "__main__":` before `nodes.py` imports from it.
- `test = pd.Series([...])` near the top of `data.py` is a leftover; safe to delete.
- `from pathlib import Path` in `data.py` is unused.

## Dataset reconciliation

The literature review cites "80,000 sessions / 33 stations". The station count matches
exactly.

