"""Runs on the VM: N fair dropped starts of a drop_batch.sh batch, as a starts file for eval_batch.sh.

  python3 drop_pick.py <prefix> [N, default 30] [--first] > starts.txt

A start is fair by twin.py's present limits (DROP_BOX, DROP_TOP_M), applied to each drop.json, so a batch made under
earlier limits is judged by these. From the fair ones it takes the N most unlike each other: each heap is reduced to
which 2 cm cells of the table it covers, two heaps are as far apart as their cells differ (1 - shared / either), and
starts are added one at a time, each the one furthest from its nearest already taken (the first is the lowest
seed). --first takes the first N by seed instead. Needs numpy: run it with ClothDojo's python."""
import json
import sys
from pathlib import Path

import numpy as np

BOX, TOP = ((0.0, -0.72), (0.90, 0.72)), 0.20
runs = Path(__file__).resolve().parent / "runs"
args = [a for a in sys.argv[1:] if not a.startswith("--")]
n, fair = int(args[1]) if len(args) > 1 else 30, []
for f in sorted(runs.glob(args[0] + "*/drop.json"), key=lambda f: json.loads(f.read_text())["seed"]):
    d = json.loads(f.read_text())
    (lo, hi), ok = d["box_m"], (f.parent / "log.npz").exists()
    if ok and d["robot_contacts"] == 0 and d["top_m"] <= TOP and lo[0] >= BOX[0][0] and lo[1] >= BOX[0][1] and hi[0] <= BOX[1][0] and hi[1] <= BOX[1][1]:
        fair.append((f.parent.name, d["covered"]))
if "--first" in sys.argv or len(fair) <= n:
    picked = list(range(min(n, len(fair))))
else:
    def cells(name):
        q = np.load(runs / name / "log.npz")["particle_q"][:, :2]
        return set(map(tuple, np.floor(q / 0.02).astype(int)))
    grids = [cells(name) for name, _ in fair]
    apart = np.array([[1 - len(a & b) / len(a | b) for b in grids] for a in grids])
    picked = [0]
    while len(picked) < n:
        nearest = apart[:, picked].min(1)
        nearest[picked] = -1
        picked.append(int(nearest.argmax()))
    print(f"least unlike pair among the taken: {min(apart[i, j] for i in picked for j in picked if i < j):.2f}", file=sys.stderr)
print("\n".join(fair[i][0] for i in picked))
print(f"{len(fair)} fair, {len(picked)} taken; covered {sorted(fair[i][1] for i in picked)}", file=sys.stderr)
