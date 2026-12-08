"""Replay the donor assignment in the original development assay using scoring-only geometry."""
import json
import numpy as np
from afterimage.contamination import action_plan, wall_ahead
from afterimage.environment import World

def audit(base, count=100):
    same = 0
    for i in range(count):
        seed = base + i
        observed, blind = action_plan(np.random.default_rng(seed), 12)
        recipient = World(seed)
        donor = World(base + (i + 1) % count)
        for action in observed + blind:
            recipient.advance(action)
        for action in blind:
            donor.advance(action)
        same += int(wall_ahead(donor) == wall_ahead(recipient))
    return {"base": base, "worlds": count, "same_wall_fact": same, "opposite_wall_fact": count - same}

if __name__ == "__main__":
    print(json.dumps([audit(base) for base in (1300000, 1400000)], indent=2))
