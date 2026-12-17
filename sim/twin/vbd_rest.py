"""How still the VBD cloth lies with nothing holding it: the test behind "why does the VBD fold shake".

It starts the tee from a saved cloth (the end of a ghost run) or laid flat, steps vbd_cloth.VbdCloth with no holds,
and measures how much each particle moves about its own half-second average. No arms, no Isaac, no ClothDojo
runtime: only the tee's mesh from ClothDojo's assets.

  vbd_rest.py --out DIR --start RUN/log.npz [--seconds 5] [--substeps 20] [--vbd name=value ...]
  vbd_rest.py --out DIR --flat ...                     the flat shirt, front over back, in place of a saved cloth

Runs on the VM in ClothDojo's venv, from ClothDojo's repo root, as twin.py does. Writes rest.json (the measures) and
rest.npz (the top's height per frame, each particle's shake, the last cloth).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import twin
import vbd_cloth

WINDOW_S = 0.5      # a particle's shake is its distance from its own average over this long


def shake(track, fps):
    """track: (frames, particles, 3) metres. Each particle's rms distance from its own running average, in metres."""
    w = int(WINDOW_S * fps) | 1
    c = np.cumsum(np.concatenate([np.zeros_like(track[:1]), track]), axis=0, dtype=np.float64)
    mean = (c[w:] - c[:-w]) / w                                    # frames w//2 .. frames - w//2 - 1
    return np.sqrt((np.linalg.norm(track[w // 2:len(track) - w // 2] - mean, axis=2) ** 2).mean(axis=0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--assets", default="benchmark/assets")
    ap.add_argument("--garment", default=twin.RIG["shirt"]["garment_id"])
    ap.add_argument("--start", help="a ghost run's log.npz: its last cloth is the start")
    ap.add_argument("--flat", action="store_true", help="start from the flat shirt on the table")
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--judge", type=float, default=3.0, help="the last this many seconds are measured")
    ap.add_argument("--substeps", type=int, default=20)
    ap.add_argument("--vbd", nargs="*", default=[], help="vbd_cloth.DEFAULTS to override, as name=value")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    assets, fps, table = Path(a.assets).resolve(), twin.RIG["fps"], twin.RIG["table_z_m"]["value"]
    from clothdojo.sim.cloth import load_garment_mesh
    mesh = twin.garment_mesh(assets, a.garment)
    worn_cm = load_garment_mesh(assets / "garments/converted" / a.garment / f"{a.garment}.usdc")[0]
    if a.flat:
        start = twin.flat_shirt(assets, a.garment, twin.RIG["shirt"]["centre_m"]) - twin.ORIGIN
    else:
        start = np.load(a.start)["particle_q"].reshape(-1, 3) - twin.ORIGIN
    options = {k: float(v) for k, v in (item.split("=") for item in a.vbd)}
    cloth = vbd_cloth.VbdCloth(worn_cm * 0.01 * mesh["shirt_scale"], mesh["triangles"], start, table, fps, a.substeps, **options)
    frames, t0, track = int(a.seconds * fps), time.time(), []
    for i in range(frames):
        cloth.step(lambda k: None)
        track.append(cloth.cloth().astype(np.float32))
        if not np.isfinite(track[-1]).all():
            print(f"burst at {i / fps:.2f} s", flush=True); break
    wall = time.time() - t0
    track = np.stack(track)
    ok = bool(np.isfinite(track).all())
    judged = track[-int(a.judge * fps):] if ok else track[:1]
    mm = 1000.0
    per = shake(judged, fps) * mm if ok and len(judged) > 2 * fps else np.full(track.shape[1], np.nan)
    top = (judged[:, :, 2].max(axis=1) - table) * mm
    w = int(WINDOW_S * fps) | 1
    pad = np.pad(top, w // 2, mode="edge")
    top_res = top - np.array([np.median(pad[i:i + w]) for i in range(len(top))])
    step = np.linalg.norm(np.diff(judged, axis=0), axis=2) * mm          # mm a frame, (frames - 1, particles)
    speed = cloth.state_0.particle_qd.numpy()                            # cm/s, the solver's own, at the last step
    report = {
        "start": "flat" if a.flat else a.start, "seconds": a.seconds, "judged_s": a.judge, "substeps": a.substeps,
        "vbd": cloth.options, "finite": ok, "wall_s": round(wall, 1), "particles": int(track.shape[1]),
        "shake_mm": {"median": float(np.nanmedian(per)), "p95": float(np.nanpercentile(per, 95)), "max": float(np.nanmax(per))},
        "shaking_share": float(np.mean(per > 0.1)),                      # particles that shake more than 0.1 mm rms
        "height_mm": {"mean": float((judged[-1][:, 2].mean() - table) * mm),
                      "p95": float((np.percentile(judged[-1][:, 2], 95) - table) * mm)},
        "top_mm": float(top[-1]), "top_shake_mm": float(top_res.std()), "top_peak_to_peak_mm": float(np.ptp(top_res)),
        "move_mm_per_frame": {"median": float(np.median(step)), "p95": float(np.percentile(step, 95))},
        "drift_mm": {"median": float(np.median(np.linalg.norm(judged[-1] - judged[0], axis=1)) * mm),
                     "p95": float(np.percentile(np.linalg.norm(judged[-1] - judged[0], axis=1), 95) * mm)},
        "solver_speed_mm_s": {"median": float(np.median(np.linalg.norm(speed, axis=1)) * 10),
                              "p95": float(np.percentile(np.linalg.norm(speed, axis=1), 95) * 10)},
    }
    (out / "rest.json").write_text(json.dumps(report, indent=1))
    np.savez_compressed(out / "rest.npz", top_mm=top, shake_mm=per, particle_q=track[-1] + twin.ORIGIN, height_mm=(track[-1][:, 2] - table) * mm)
    s = report["shake_mm"]
    print(f"REST {Path(a.out).name}: shake median {s['median']:.3f} p95 {s['p95']:.3f} max {s['max']:.2f} mm, "
          f"{report['shaking_share']:.0%} of particles over 0.1 mm, top {report['top_mm']:.1f} mm shaking {report['top_shake_mm']:.3f} mm rms, "
          f"p95 height {report['height_mm']['p95']:.1f} mm, drift median {report['drift_mm']['median']:.2f} mm,solver speed median {report['solver_speed_mm_s']['median']:.1f} mm/s, "
          f"finite {ok}, {wall:.0f} s", flush=True)


if __name__ == "__main__":
    main()
