"""Two bench tests of the sim's cloth, physics only, to set its stiffness against real denim.

Both lay the jeans over the table's edge, hems first, and wait for them to come to rest:
  overhang  10 cm of the legs past the edge. How far the tip droops: a cantilever test, which measures bending.
            Two layers of 12 oz denim reach about 41 deg at 10 cm (a bending length of about 5 cm).
  hang      35 cm past the edge, hanging by its own weight. How much the hanging cloth has stretched along its
            length. Denim stretches well under 1 % like this; a few per cent reads as rubber.

Runs on the VM in ClothDojo's venv, from ClothDojo's repo root:
  .venv/bin/python ~/piper-clothdojo/sim/cloth_test.py --rig rig_jeans.json [name=value ...]
--save <file.npz> keeps each test's side view (every particle's y and z, every second step) for a video.
name=value overrides ClothDojo's cloth numbers (ShirtFlattenSpec), a tuple as a,b,c: stretch_stiffness_uv=200,200,10
"""
import sys
from pathlib import Path

import numpy as np

SAVE = sys.argv[sys.argv.index("--save") + 1] if "--save" in sys.argv else None   # side-view frames, for a video
if SAVE: i = sys.argv.index("--save"); del sys.argv[i:i + 2]
FRAMES = {}
over = [v for v in sys.argv[1:] if "=" in v]
sys.argv = [v for v in sys.argv if "=" not in v]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import twin   # noqa: E402

INTS = ("style3d_iterations", "style3d_linear_iterations", "sim_substeps")
for kv in over:
    k, v = kv.split("=")
    if k == "sim_substeps": twin.SUBSTEPS = int(v); continue
    twin.CLOTH[k] = tuple(float(x) for x in v.split(",")) if "," in v else int(v) if k in INTS else float(v)
RIG, ORIGIN = twin.RIG, twin.ORIGIN
garment = RIG["shirt"]["garment_id"]
assets = Path("benchmark/assets").resolve()
rt = twin.build(assets, garment)
first = twin.start_row(str(Path.home() / "piper-clothdojo/dataset"))
twin.set_arms(rt, first)
sim = twin.Stepper(rt)
template = np.load(assets.parent / "conditions/rgb-fold/templates" / f"{garment}.npz")["particle_q"]
length = float(np.ptp(template[:, 0]))
t = RIG["table"]
edge_y = t["centre_m"][1] - t["half_extents_m"][1]          # the table's right edge, in the rig's frame
table_z = RIG["table_z_m"]["value"]
# Lengthwise neighbours on the 1 cm grid: same panel, same place across, one cell further along.
key = {tuple(np.round(p * 1000).astype(int)): i for i, p in enumerate(template)}
pairs = np.array([(i, key[(k[0] + 10, k[1], k[2])]) for k, i in key.items() if (k[0] + 10, k[1], k[2]) in key])
hem = np.nonzero(template[:, 0] > template[:, 0].max() - 0.015)[0]


def rest(overhang, seconds):
    twin.place_shirt(rt, assets, garment, [0.75, edge_y + length / 2 - overhang], 3, 0.0)   # waist to +y, hems past the edge
    frames = FRAMES.setdefault(f"{overhang:.2f}", [])
    for n in range(int(seconds * RIG["fps"])):
        sim.step(first)
        if SAVE and n % 2 == 0: frames.append((rt.state_0.particle_q.numpy() - ORIGIN)[:, 1:].astype(np.float32))
    return rt.state_0.particle_q.numpy() - ORIGIN


q = rest(0.10, 4.0)
drop = table_z + 0.004 - q[hem, 2].mean()
out = edge_y - q[hem, 1].mean()
print(f"overhang 10 cm: tip {drop * 100:.1f} cm below the table, {out * 100:.1f} cm out: {np.degrees(np.arctan2(drop, out)):.0f} deg  (denim: about 41)")
q = rest(0.35, 5.0)
free = (q[pairs[:, 0], 1] < edge_y - 0.03) & (q[pairs[:, 1], 1] < edge_y - 0.03)
if SAVE: np.savez_compressed(SAVE, edge_y=edge_y, table_z=table_z, fps=RIG["fps"] / 2, **{f"yz_{k}": np.array(v) for k, v in FRAMES.items()})
if not free.any(): print("hang 35 cm: nothing hangs (it slid off the table or back onto it)"); sys.exit(0)
strain = np.linalg.norm(q[pairs[free, 0]] - q[pairs[free, 1]], axis=1) / 0.01 - 1
slid = edge_y - 0.35 - q[hem, 1].mean()
print(f"hang 35 cm: stretch along the length mean {strain.mean() * 100:+.1f} %, worst 5 % above {np.percentile(strain, 95) * 100:+.1f} %; "
      f"tip {(table_z - q[hem, 2].mean()) * 100:.1f} cm below the table (35 if it neither stretched nor slid); cloth {twin.CLOTH}")
