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
  

