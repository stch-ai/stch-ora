"""A library of jeans for --vary: pairs of different size, cut and wash, each made by sim/jeans.py.

FoldNet++ (arXiv 2609.12433, section 3.4 and appendix B.1) trains on 1,000 T-shirts of different cut and print, each
scaled x 0.9 to 1.1. The twin had one pair of jeans. This writes COUNT pairs, each drawn from its number:
  size    the rig's pair (104 cm long, 44 at the hip) x 0.9 to 1.1, as the paper scales
  cut     length and hip a few percent more either way, the waist 84 to 93% of the hip, the hems' 19 cm x 0.85 to
          1.15 (narrow to straight), 3 to 6 cm between the hems
  rips    the two knee rips, on half of the pairs
  wash    one of WASHES, each channel x 0.9 to 1.1, with one of THREADS for the stitching
twin.py --vary picks one pair per episode from the stch_jeans_lib_* it finds, and still draws the shade on top.

Runs on the VM in ClothDojo's venv, from ClothDojo's repo root (about 3 s a pair):
  .venv/bin/python ~/piper-clothdojo/sim/jeans_library.py [--count 64]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

PREFIX = "stch_jeans_lib_"
MESH = 2      # sim/jeans.py's mesh: 2 since 2026-12-11, when the legs began to part at the crotch. A pair made with another is made again
WASHES = {"charcoal": (40, 42, 47), "black": (22, 22, 24), "dark indigo": (28, 36, 62), "mid blue": (52, 78, 122),
          "light blue": (110, 140, 175), "grey": (95, 98, 104)}                      # RGB 0 to 255; charcoal is the rig's pair
THREADS = {"tan": (120, 112, 98), "orange": (170, 110, 50), "white": (190, 190, 185), "tonal": None}   # tonal: the wash, lighter


def variant(n):
    """Pair number n's arguments for sim/jeans.py, and what was drawn."""
    r = np.random.default_rng([244, n])
    size = r.uniform(0.9, 1.1)
    length, hip = 104.0 * size * r.uniform(0.97, 1.03), 44.0 * size * r.uniform(0.95, 1.05)
    hip = min(hip, 50.6)   # jeans.py's pattern sheet takes a hip up to 50.67 cm; the draw can reach 50.82 (none of pairs 0 to 1999 does)
    wash_name = list(WASHES)[r.integers(len(WASHES))]
    wash = np.clip(np.array(WASHES[wash_name]) * r.uniform(0.9, 1.1, 3), 0, 255)
    thread_name = list(THREADS)[r.integers(len(THREADS))]
    thread = THREADS[thread_name] or np.clip(wash * 1.4, 0, 255)
    drawn = {"size": size, "length": length, "hip": hip, "waist": hip * r.uniform(0.84, 0.93), "rise": 27.0 * size * r.uniform(0.95, 1.05),
             "hem": 19.0 * size * r.uniform(0.85, 1.15), "gap": r.uniform(3.0, 6.0), "rips": bool(r.uniform() < 0.5),
             "wash": wash_name, "wash_rgb": [round(float(v), 1) for v in wash], "thread": thread_name,
             "thread_rgb": [round(float(v), 1) for v in thread]}
    drawn = {k: round(float(v), 2) if isinstance(v, float) else v for k, v in drawn.items()}
    drawn["mesh"] = MESH
    args = ["--id", f"{PREFIX}{n:03d}", "--px", "8", "--paint-seed", str(1000 + n)]
    for k in ("length", "hip", "waist", "rise", "hem", "gap"): args += [f"--{k}", str(drawn[k])]
    args += ["--wash", *map(str, drawn["wash_rgb"]), "--stitch", *map(str, drawn["thread_rgb"])]
    if not drawn["rips"]: args.append("--no-rips")
    return args, drawn


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=64)
    ap.add_argument("--assets", default="benchmark/assets")
    a = ap.parse_args()
    out = Path(a.assets).resolve() / "garments/converted"
    for n in range(a.count):
        args, drawn = variant(n)
        folder = out / f"{PREFIX}{n:03d}"
        if (folder / "variant.json").exists() and json.loads((folder / "variant.json").read_text()) == drawn: continue
        subprocess.run([sys.executable, str(Path(__file__).with_name("jeans.py")), "--assets", a.assets, *args], check=True, stdout=subprocess.DEVNULL)
        (folder / "variant.json").write_text(json.dumps(drawn, indent=1))
        print(f"{PREFIX}{n:03d}", drawn, flush=True)
    print("LIBRARY_DONE", len(sorted(out.glob(PREFIX + "*"))), "pairs")
