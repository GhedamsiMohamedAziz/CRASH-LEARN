"""reward.py — reward function and its weight sets.

Everything is expressed in physical units so the weights stay readable:
progress in metres gained along the centerline, steering jerk in radians of
commanded change per step, collisions as booleans.

The base term is progress, not speed: a speed-driven reward produces a car
that floors it into the first wall and dies of DNF four seconds later.
Wall contact is already punished implicitly (velocity is zeroed, progress
stalls), so the explicit wall penalty stays small on purpose.
"""

WEIGHTS = {
    "v1": {
        "progress": 1.0,    # per metre of centerline progress (signed, so reversing costs)
        "step": 0.02,       # per step: time is money
        "wall": 0.5,        # per step in wall contact
        "vehicle": 0.0,     # per step in vehicle contact — Part 3 only
        "smooth": 0.5,      # per rad of |delta steering command|
        "lap": 5.0,         # per completed lap
        "dnf": 10.0,        # once, when the sim freezes us
        "finish": 10.0,     # once, when the required laps are done
        "pinned": 0.0,
    },
    # v1 lesson: with wall contact at -0.5/step the mean policy learned to bounce
    # off walls at 5 m/s and, once pinned nose-first, kept pushing forward until
    # the DNF. Pinning (contact at zero speed) now costs more than reversing does
    # in lost progress, and the DNF is expensive enough to matter 4 s ahead.
    "v2": {
        "progress": 1.0,
        "step": 0.02,
        "wall": 1.0,
        "vehicle": 0.0,
        "smooth": 0.5,
        "lap": 5.0,
        "dnf": 30.0,
        "finish": 10.0,
        "pinned": 1.0,      # per step in wall contact with |v| < 0.05 m/s, on top of "wall"
    },
    # Part 3: v2 plus a moderate vehicle-contact cost. Deliberately no bonus for
    # proximity (breeds blocking) and no big penalty (breeds a driver that yields).
    "v3": {
        "progress": 1.0, "step": 0.02, "wall": 1.0, "vehicle": 1.0, "smooth": 0.5,
        "lap": 5.0, "dnf": 30.0, "finish": 10.0, "pinned": 1.0,
    },
    # v4: responsibility. A contact with the nearest opponent ahead of us
    # (x_rel > 0) is us rear-ending someone; one with it behind is us being hit.
    "v4": {
        "progress": 1.0, "step": 0.02, "wall": 1.0, "vehicle": 0.5, "vehicle_front": 1.0,
        "smooth": 0.5, "lap": 5.0, "dnf": 30.0, "finish": 10.0, "pinned": 1.0,
    },
}


def compute(w, *, progress_delta, track_len, wall, vehicle, dsteer_cmd,
            lap_complete, dnf, finished, pinned=False, vehicle_front=False):
    """Return (reward, terms). `terms` is logged separately in TensorBoard."""
    terms = {
        "progress": w["progress"] * progress_delta * track_len,
        "step": -w["step"],
        "wall": -w["wall"] if wall else 0.0,
        "pinned": -w["pinned"] if pinned else 0.0,
        "vehicle": -w["vehicle"] if vehicle else 0.0,
        "vehicle_front": -w.get("vehicle_front", 0.0) if (vehicle and vehicle_front) else 0.0,
        "smooth": -w["smooth"] * abs(dsteer_cmd),
        "lap": w["lap"] if lap_complete else 0.0,
        "dnf": -w["dnf"] if dnf else 0.0,
        "finish": w["finish"] if finished else 0.0,
    }
    return float(sum(terms.values())), terms
