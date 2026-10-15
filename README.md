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
| `evgnn/nodes.py` | next | sessions → one node per station per day |
| `evgnn/attack.py` | planned | threat model: coordinated curtailment injection |
| `evgnn/features.py` | planned | per-station baselines, ratio features |
| `evgnn/graph.py` | planned | edges, time-ordered splits, PyG graphs |
| `evgnn/models.py` | planned | LR / RF / XGB vs GCN / GraphSAGE |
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

## Decisions that belong in the write-up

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

## Known cleanup

- `data.py` runs its demo block on **import**, not just on `python -m evgnn.data`. Guard
  it with `if __name__ == "__main__":` before `nodes.py` imports from it.
- `test = pd.Series([...])` near the top of `data.py` is a leftover; safe to delete.
- `from pathlib import Path` in `data.py` is unused.

## Dataset reconciliation

The literature review cites "80,000 sessions / 33 stations". The station count matches
exactly. The session count here is 184,582 — worth checking whether the 80,000 figure came
from a narrower date range or a single port type before the paper quotes both.
