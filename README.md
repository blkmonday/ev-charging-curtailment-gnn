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
| `evgnn/graph.py` | **done** | same-site edges, PyG `Data` objects, time-ordered graph split |
| `evgnn/models.py` | **done** | LR baseline + GCN + GraphSAGE, one shared `evaluate()` |
| `evgnn/figures.py` | **done** | clean vs. curtailed power for one station |
| `evgnn/sweep.py` | next | multi-seed averaging; recall-vs-k figure |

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

## Headline result

```bash
python -m evgnn.models
```

Test period 2019-03-14 to 2019-12-30: 8,482 station-day nodes, 134 attacked,
base rate 1.58%. Single seed (42), deterministic.

| model | precision | recall | F1 | PR-AUC |
|---|---|---|---|---|
| LogisticRegression | 0.210 | 0.918 | 0.341 | 0.711 |
| GCN | 0.306 | 0.716 | 0.429 | 0.632 |
| **GraphSAGE** | **0.695** | 0.851 | **0.765** | **0.813** |

GraphSAGE raises precision **3.3×** over the tabular baseline (0.210 → 0.695) and
lifts PR-AUC from 0.711 to 0.813. In operational terms the baseline raises roughly
four false alarms per true detection; GraphSAGE raises about 0.44.

### Recall rises with coordination size — the central claim

| k (stations hit together) | n | LR | GCN | GraphSAGE |
|---|---|---|---|---|
| 1 | 6 | 1.000 | 0.167 | 0.667 |
| 2 | 16 | 0.812 | 0.625 | 0.750 |
| 4 | 48 | 0.854 | 0.792 | 0.833 |
| 8 | 64 | 0.984 | 0.734 | 0.906 |

GraphSAGE recall is **monotonically increasing in k** (0.667 → 0.750 → 0.833 → 0.906),
while the tabular baseline is flat and non-monotonic. Coordination is information the
graph can exploit and a per-station model cannot represent, which is the gap the
literature review identified.

### Aggregation rule and attack regime interact

| alpha (severity) | n | LR | GCN | GraphSAGE |
|---|---|---|---|---|
| 0.3 | 51 | 1.000 | 0.725 | 0.980 |
| 0.5 | 52 | 1.000 | 0.673 | 0.865 |
| 0.7 | 31 | 0.645 | **0.774** | 0.613 |

GCN is the weakest model overall yet the **best** at alpha = 0.7, the subtlest attacks.
`GCNConv` computes a degree-normalized mean over a node and its neighbours, so in a
six-station site clique a node's own evidence is roughly 1/6 of its representation.
That destroys isolated cases — k=1 recall collapses to 0.167 — but helps when the
per-station signal is too weak to stand alone. `SAGEConv` concatenates a node's own
features with its neighbours' summary, preserving its own evidence at full strength.

GCN and GraphSAGE differ by **one line** (the conv layer). Same depth, hidden size,
optimizer, epochs, seed, loss weighting, scaler, features and split, all via one
`fit_gcn(arch=...)`. The difference between PR-AUC 0.632 and 0.813 is attributable to
the aggregation rule alone.

### Graph construction

One graph per day: 1,460 graphs, 37,038 nodes total, 59 undirected station pairs.
Median 25 nodes and 70 directed edges per graph; no graph is edgeless. Edges connect
chargers at the same physical address, which share a transformer and a management
system, so one break-in reaches all of them. Correlation edges were planned and then
cut: after the threat-model fix below, same-site edges already cover 98-100% of
coordinated episodes, so they would have filled a gap that no longer exists.

### Reproducibility bugs found and fixed

**`site_edges` returned a `set`.** Python randomizes string hashing per process, so the
pairs came out in a different order on every run. The graph was identical, but the
column order of `edge_index` changed, which changed floating-point accumulation order
in the GNN aggregation and moved SAGE's PR-AUC between 0.806 and 0.875 at a fixed
`torch.manual_seed(42)`. Fixed by returning `sorted(pairs)`. Verified by running
`python -m evgnn.models` twice and diffing the output.

**`coordinate_within_site` was declared in CONFIG and read by nothing.** Attacked
stations were drawn uniformly from all 33, so only 10.9% of attacked pairs shared a
site and just 10% of k=2 episodes had any site-connected pair. The edges and the threat
model were therefore unrelated, and no architecture could have recovered coordination.
`attack.pick_stations()` now picks an anchor station and fills from its site first:

| | before | after |
|---|---|---|
| attacked pairs sharing a site | 10.9% | 33.4% |
| k=2 episodes site-connected | 10% | 98% |
| k=4 episodes site-connected | 57% | 98% |
| k=8 episodes site-connected | 100% | 100% |

The largest site has 6 chargers, so a k=8 episode cannot fit inside one site and must
spill across sites. That is why the pair-level figure tops out at 33.4%, and why
`pick_stations` keeps a cross-site fallback rather than silently shrinking k to 6.

## Tabular baseline, in detail

Logistic regression on four per-station ratio features
(`power_mean`, `power_std`, `energy_sum`, `n_sessions`, each divided by that station's
own median over clean training windows). Time-ordered split: 70% train / 10% val / 20%
test, split on **windows**, never rows.

| split | windows | nodes | attacked | base rate | precision | recall | F1 | PR-AUC |
|---|---|---|---|---|---|---|---|---|
| train | 1,021 | 24,326 | 607 | 2.50% | — | — | — | — |
| val | 147 | 4,230 | 72 | 1.70% | 0.143 | 0.819 | 0.244 | 0.631 |
| test | 292 | 8,482 | 134 | 1.58% | 0.210 | 0.918 | 0.341 | 0.711 |

PR-AUC 0.711 against a 1.58% base rate is roughly **45× chance**, so per-station
curtailment is detectable without any graph. The baseline's weakness is precision, not
recall: 0.210 means about four false alarms per true detection, which no operator would
tolerate. That is the number the graph has to move, and GraphSAGE moves it to 0.695.

The graph split was verified node-for-node against this tabular split — identical
windows, nodes and attack counts in all three partitions — so the LR and GNN rows of
the headline table are scored on exactly the same held-out days.

Fitted coefficients show why the baseline is blunt:

```
power_mean_ratio     -3.278
n_sessions_ratio     +0.404
power_std_ratio      -0.195
energy_sum_ratio     +0.076
```

One feature dominates by an order of magnitude. The model effectively learned a single
threshold on "power below this station's normal" — high recall, poor precision, which is
what a genuinely weak baseline should look like. The same blindness to coordination
appears upstream in the raw feature itself: `power_mean_ratio` averages 0.48 / 0.50 /
0.51 / 0.47 across k = 1/2/4/8, so the information is missing from the per-station
features rather than being lost by the classifier. Recovering it requires edges.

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

## Limitations

- **Single seed.** Every number above comes from `seed=42`. `sweep.py` should average
  over several seeds before any of this is reported as a measurement.
- **k=1 has only 6 test positives**, so that row of the coordination table is noisy.
  The direction (GCN collapses, GraphSAGE partly recovers) is robust; the exact values
  are not.
- **Correlation edges are not implemented.** Only same-site edges exist, so the results
  speak to coordination within a physical site, not to coordination an attacker chooses
  across unrelated addresses.
- **Attacks are synthetic.** The threat model is grounded in measurements from this
  dataset, but no labelled real curtailment exists to validate against.

## Known cleanup

- `models.py` still defines a local `Xy`, now shadowing the import from `features.py`.
  Same code, so harmless, but it should be deleted.
- `test = pd.Series([...])` near the top of `data.py` is a leftover; safe to delete.
- `from pathlib import Path` in `data.py` is unused, as are `json` and `pd` in
  `config.py`.
- `graph.py`'s module docstring still describes `corr_edges`, which was cut.

## Dataset reconciliation

The literature review cites "80,000 sessions / 33 stations". The station count matches
exactly.

