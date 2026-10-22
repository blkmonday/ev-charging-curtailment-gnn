"""Raw Palo Alto CSV -> one clean table of charging sessions.

Source: City of Palo Alto, "Electric Vehicle Charging Station Usage
(July 2011 - Dec 2020)". One row per charging session.

The calculation this whole project rests on:

    energy_kwh / charge_hours  =  avg_power_kw

A session that took 6.25 kWh over 1.9 hours was fed at 3.29 kW. That rate is what an
attacker in the charger's control path lowers, so it is the signal every later module
watches.

Pipeline, in order:
    load_raw()        read the CSV, 6 of its 33 columns
    build_sessions()  derive avg_power_kw, clean station_id, derive site
    filter_sessions() drop unusable rows, counting what each filter removed

Run it:  python -m evgnn.data      (from the ev-gnn folder, with .venv activated)
"""

import pandas as pd
from .config import CONFIG, DATA_DIR



def parse_hhmmss(series):
  """'1:54:03' -> 1.900833 hours.

  The CSV stores durations as text. They have to become numbers before anything can be
  divided by them. errors="coerce" turns anything unparseable into NaT instead of
  raising, so one bad row can't kill the whole run -- it gets dropped later by name.

  Handles values over 24 hours ('114:32:21' -> 114.539167); Total Duration really does
  contain multi-day values.
  """
  td = pd.to_timedelta(series, errors="coerce")

  return td.dt.total_seconds() / 3600

# Leftover from testing parse_hhmmss by hand. Safe to delete.
test = pd.Series(["1:54:03", "0:01:54", "114:32:21"])


def load_raw():
  """Read the session CSV off disk. 259,415 rows x 6 columns.

  Two arguments doing real work:

  usecols  -- the file has 33 columns and is 85 MB. Naming the 6 we need makes pandas
              skip the rest entirely: much faster, much less memory. It also fails
              loudly if a name is misspelled, which is a feature.
  encoding -- "utf-8-sig" strips the byte-order mark this file starts with. Without it
              the first column is named "﻿Station Name" and every lookup on
              "Station Name" raises a KeyError that looks impossible, because the name
              prints correctly.
  """
  cols = [
    "Station Name", 
    "Start Date", 
    "Total Duration (hh:mm:ss)", 
    "Charging Time (hh:mm:ss)", 
    "Energy (kWh)", 
    "Port Type",

  ]
  return pd.read_csv(DATA_DIR / "EVChargingStationUsage.csv", usecols=cols, encoding="utf-8-sig")




def build_sessions(raw):
  """Raw rows -> the clean 8-column session table.

  Derives three things the raw file doesn't contain:

  avg_power_kw -- energy / charging hours. THE signal. An attacker lowering the current
                  limit shows up here and almost nowhere else: the station still logs a
                  session, still delivers energy, just slower.

  station_id   -- one charger, normalised. The raw names come in three spellings:
                      'PALO ALTO CA / BRYANT #1'    hash, no space
                      'PALO ALTO CA / BRYANT # 1'   hash, WITH space
                      'PALO ALTO CA / SHERMAN 1'    no hash at all
                  The first two are the SAME physical charger typed two ways. Left
                  un-normalised they become two nodes, each holding half the sessions,
                  so neither has a trustworthy baseline.

  site         -- one physical address ('HAMILTON #1' -> 'HAMILTON'). Chargers at one
                  address share a transformer and a management system, so one break-in
                  reaches all of them. This becomes the first edge type in the graph.
  """
  sessions = pd.DataFrame({
    "station_id": raw["Station Name"],
    "start":  pd.to_datetime(raw["Start Date"], format="%m/%d/%Y %H:%M"),
    "energy_kwh": raw["Energy (kWh)"],
    "charge_hours": parse_hhmmss(raw["Charging Time (hh:mm:ss)"]),
    "total_hours":  parse_hhmmss(raw["Total Duration (hh:mm:ss)"]),
    "port_type":  raw["Port Type"],
        })
  
  sessions["avg_power_kw"] = sessions["energy_kwh"] / sessions["charge_hours"]

  sessions["station_id"] = (sessions["station_id"]
    .str.replace(r"^PALO ALTO CA\s*/\s*", "", regex=True)
    .str.replace(r"#\s+", "#", regex=True)
    .str.strip())
  sessions["site"] = sessions["station_id"].str.replace(r"[\s#]*\d+$", "", regex=True)
  
  return sessions


def _keep(df, mask, label, drops):
  """Keep the rows where `mask` is True, recording how many were removed under `label`.

  Filtering and counting in one place, so the count can't be forgotten. The paper has to
  report how many rows each filter removed -- a reviewer will ask.

  A mask is a column of True/False, one per row:
      sessions["charge_hours"] >= 0.05   ->   [True, False, True, ...]
      sessions[mask]                     ->   only the True rows

  The leading underscore marks this as internal to the module.
  """
  before =len(df)
  df = df[mask]
  drops[label] = before - len(df)
  return df


def filter_sessions(sessions, cfg=CONFIG):
  """Drop unusable rows. Returns (sessions, drops).

  `drops` maps each filter's label to how many rows it removed. On the current CONFIG:

      2,708   charging under 3 minutes
        104   power outside physical bounds
     72,021   outside 2016-2019
          0   station under 500 sessions
          0   missing date / energy / duration
    -------
    184,582   sessions retained, 33 stations across 8 sites

  NOTE ON ORDER: filter order changes the reported numbers even though the surviving
  table is identical. SHERMAN's 39 sessions are all from Dec 2020, so the date filter
  removes them before the session-count filter ever sees them -- which is why that one
  reports 0 rather than 39. Worth one sentence in the methods section.
  """
  drops = {}
  
  sessions = _keep(
    sessions,
    sessions["charge_hours"] >= cfg["min_charge_hours"],
    "charging under 3 minutes",
    drops,
  )
  
  sessions = _keep(
    sessions,
    sessions["avg_power_kw"].between(cfg["power_min_kw"], cfg["power_max_kw"]), "power outside physical bounds",
    drops,
  )
  sessions = _keep(
    sessions,
    sessions["start"].between(cfg["date_start"], cfg["date_end"]), "outside 2016-2019",
    drops,
  )

  counts = sessions["station_id"].value_counts()
  keep_ids = counts[counts >= cfg["min_sessions_per_station"]].index
  
  sessions = _keep(
  sessions,
  sessions["station_id"].isin(keep_ids), "station under 500 sessions",
  drops,
  )

  sessions = _keep(
    sessions,
    sessions[["start", "energy_kwh", "charge_hours"]].notna().all(axis=1), "missing date / energy / duration",
    drops,
  )
  return sessions, drops

# ---------------------------------------------------------------------------------
# Running this module prints the dataset paragraph for the paper's methods section.
#
# TODO: these lines run on IMPORT as well as on `python -m evgnn.data`, which means the
# next module (nodes.py) will trigger the whole 85 MB pipeline just by importing
# load_raw. Fix by indenting everything below under:
#
#     if __name__ == "__main__":
#
# That guard is True only when the file is run directly, False when it's imported.
# ---------------------------------------------------------------------------------

if __name__ == "__main__":
    raw = load_raw
    sessions = build_sessions(raw)
    print(sessions["site"].value_counts())
    sessions, drops = filter_sessions(sessions)
    print(f"{len(sessions):,} sessions retained")
    print(f"{sessions['station_id'].nunique()} stations across {sessions['site'].nunique()} sites")
    print(f"{sessions['start'].min().date()} to {sessions['start'].max().date()}")
    for label, n in drops.items():
      print(f"{n:>8,} {label}")

