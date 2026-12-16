"""Afterimage SDK quickstart: wrap any frozen visual inspector into a reset-safe planner in 25 lines."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from afterimage_sdk import (
    AfterimagePlanner, ActiveCalMonitor, RuntimeEconomics,
    ACT_EARLY, ACT_DEFER, ACT_LOCK, REP_SEATED, REP_JAMMED, REP_UNREAD,
)

# Suppose a learned CheckWorldModel predicts how readable a fragile rear PCB stays
# depending on whether a tall front power block is installed EARLY (occludes camera!) or DEFERRED.
CH_VISIBLE = np.array([[0.99, 0.01, 0.00], [0.01, 0.99, 0.00]])   # Clean 3D line-of-sight
CH_BLOCKED = np.array([[0.02, 0.02, 0.96], [0.02, 0.02, 0.96]])   # Blocked by tall 3D power block

def channel_fn(order, slot):
    return CH_BLOCKED if order[0] == ACT_EARLY else CH_VISIBLE

def buried_fn(order, slot):
    return order[0] == ACT_EARLY

for label, econ in [
    ("Default factory ($18 defect, camera ON)",  RuntimeEconomics(defect_cost=18.0, camera_online=True)),
    ("Low-stakes prototype ($3 defect, cam ON)", RuntimeEconomics(defect_cost=3.0,  camera_online=True)),
    ("Aerospace camera blackout (camera OFF)",   RuntimeEconomics(defect_cost=18.0, camera_online=False)),
]:
    order, loss = AfterimagePlanner(econ).choose_work_order([0.34], channel_fn, buried_fn)
    names = {ACT_EARLY: "INSTALL_TALL_EARLY", ACT_DEFER: "DEFER_TALL_KEEP_SIGHTLINE", ACT_LOCK: "ENGAGE_MECHANICAL_CLAMP"}
    print(f"  {label:42s} -> {names[order[0]]:26s} (exp post-reset loss = {loss:.2f})")
