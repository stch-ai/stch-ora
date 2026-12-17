"""Runs on the VM: the table of an eval_batch.sh batch. usage: python3 eval_sum.py runs/<name> [more batches]

For each trial: the share of the jeans' flat area they cover at the start and at the end (tools/spread_score.py's
measure), and whether they ended spread, which is 95% covered or more."""
import json
import sys
from pathlib import Path

import numpy as np

SPREAD = 0.95


def covered(q):
    return len(np.unique(np.floor(q[:, :2] / 0.01).astype(int), axis=0)) / (len(q) / 2)


rows = {}
for batch in sys.argv[1:]:
    for log in sorted(Path(batch).glob("*/log.npz")):
        if log.stat().st_size == 0:                  # an empty log.npz holds a start back from eval_batch.sh: not run yet
            continue
        meta = json.loads((log.parent / "meta.json").read_text())
        start = covered(np.load(meta["args"]["start_state"])["particle_q"])
        end = covered(np.load(log)["particle_q"])
        rows.setdefault(Path(batch).name, []).append((log.parent.name, start, end))
        print(f"{Path(batch).name:>28} {log.parent.name:>10}  start {start:4.0%}  end {end:4.0%}  {'SPREAD' if end >= SPREAD else ''}")
for name, r in rows.items():
    ends = np.array([e for _, _, e in r]); starts = np.array([s for _, s, _ in r])
    print(f"{name}: {int((ends >= SPREAD).sum())} of {len(r)} spread; covered, median {np.median(ends):.0%} "
          f"(starts {np.median(starts):.0%}); gained on {int((ends > starts + 0.02).sum())}, lost on {int((ends < starts - 0.02).sum())}")
