"""Teleop the sim live: the real Piper leaders drive the sim's arms, and a browser page shows what the cameras see.

Runs on the VM in ClothDojo's venv, from ClothDojo's repo root (l4/teleop.sh start does that):

  live.py --out DIR [--view-every 3] [--port 8767] [--leader-port 5557]

Two local ports, reached from the Mac through an SSH tunnel (l4/teleop.sh tunnel):
  leader port   one JSON line per reading from teleop/leader_bridge.py: {"row": [14 numbers], "fresh": [l, r]}
  page port     the viewer: the three sim cameras and a top-down sketch, the state, and the keys below

Keys (on the page): 1 2 3 reset the shirt to placement A B C · b engage teleop (the sim arms glide onto the leaders
over 2 s) · f free (the arms hold) · s start recording · n save the episode · d discard it.

The sim runs as fast as it can, which is slower than real time; the page shows the factor. Move the leaders at that
pace: episodes are recorded in sim time, so they play back at normal speed. A saved episode holds every frame's
commands, joints and cloth particles, so the training cameras can be rendered from it afterwards (twin.py rerender).
"""
import argparse
import json
import os
import queue
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import twin  # noqa: E402

PLACEMENTS = {"1": ("A", (0.35, 0.00), 0.0), "2": ("B", (0.30, -0.07), -8.0), "3": ("C", (0.38, 0.07), 8.0)}
MAX_STEP_DEG = 5.0          # the most a sim joint's target moves in one 1/30 s step (150 deg/s)


class Leaders:
    """The latest reading from the Mac's leader bridge."""

    def __init__(self, port):
        self.row, self.fresh, self.at, self.count = None, (False, False), 0.0, 0
        srv = socket.socket(); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", port)); srv.listen(1)
        threading.Thread(target=self._serve, args=(srv,), daemon=True).start()

    def _serve(self, srv):
        while True:
            conn, _ = srv.accept()
            buf = b""
            try:
                while True:
                    data = conn.recv(65536)
                    if not data: break
                    buf += data
                    *lines, buf = buf.split(b"\n")
                    if lines:
                        m = json.loads(lines[-1])
                        self.row, self.fresh, self.at = np.asarray(m["row"], np.float32), tuple(m["fresh"]), time.time()
                        self.count += len(lines)
            except (OSError, ValueError):
                pass
            conn.close()

    def latest(self):
        return self.row if self.row is not None and time.time() - self.at < 1.0 else None


class Page:
    def __init__(self, port):
        self.jpeg, self.status, self.cmds = b"", {}, queue.Queue()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path.startswith("/cmd"):
                    outer.cmds.put(self.path.split("c=")[-1][:1]); return self._send(b"ok", "text/plain")
                if self.path.startswith("/status"): return self._send(json.dumps(outer.status).encode(), "application/json")
                if self.path.startswith("/frame"): return self._send(outer.jpeg, "image/jpeg")
                if self.path.startswith("/view"):
                    self.send_response(200); self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f"); self.end_headers()
                    last = None
                    try:
                        while True:
                            if outer.jpeg is not last:
                                last = outer.jpeg
                                self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + last + b"\r\n")
                            time.sleep(0.02)
                    except OSError:
                        return
                return self._send((HERE / "live.html").read_bytes(), "text/html")   # read each time: edits show on reload

            def _send(self, body, kind):
                self.send_response(200); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(body)))
                self.end_headers(); self.wfile.write(body)

            def log_message(self, *a):
                pass

        threading.Thread(target=ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever, daemon=True).start()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default=str(HERE.parent / "dataset"))
    ap.add_argument("--assets", default="benchmark/assets")
    ap.add_argument("--garment", default=twin.RIG["shirt"]["garment_id"])
    ap.add_argument("--port", type=int, default=8767)
    ap.add_argument("--leader-port", type=int, default=5557)
    ap.add_argument("--view-every", type=int, default=5, help="render the cameras every this many physics steps")
    ap.add_argument("--cloth", nargs="*", default=["self_contact_radius=0.001", "particle_radius=0.0015"])
    ap.add_argument("--no-cameras", action="store_true", help="the top-down sketch only: fastest")
    ap.add_argument("--all-cameras", action="store_true", help="the wrist cameras too (slower); default is the workspace camera")
    ap.add_argument("--substeps", type=int, default=4, help="physics steps per 1/30 s frame: 4 runs near real time, 10 is ClothDojo's")
    a = ap.parse_args()
    import cv2
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    assets, fps, table = Path(a.assets).resolve(), twin.RIG["fps"], twin.RIG["table_z_m"]["value"]
    twin.CLOTH.update({k: float(v) for k, v in (item.split("=") for item in a.cloth)})
    twin.SUBSTEPS = a.substeps
    app = None
    if not a.no_cameras:
        from clothdojo.rollout.isaac import isaac_application
        keep = isaac_application("0")     # held for the process's life: letting it go closes Isaac at once
        app = keep.__enter__()
        globals()["_isaac"] = keep
    rt = twin.build(assets, a.garment)
    g = twin.make_garment(assets, a.garment)
    ready = twin.start_row(a.data)
    sim = twin.Stepper(rt)
    twin.set_arms(rt, ready); twin.place_shirt(rt, assets, a.garment, PLACEMENTS["1"][1], 3, PLACEMENTS["1"][2])
    for _ in range(fps): sim.step(ready)
    cams = None if a.no_cameras else twin.Cameras(app, rt, assets, a.garment, twin.CAMS if a.all_cameras else twin.CAMS[:1])
    leaders, page = Leaders(a.leader_port), Page(a.port)
    print(f"[live view] page on 127.0.0.1:{a.port}, leaders on 127.0.0.1:{a.leader_port}", flush=True)

    def cloth():
        return rt.state_0.particle_q.numpy() - twin.ORIGIN

    def sketch():
        c, im = cloth(), np.full((480, 480, 3), 255, np.uint8)
        px = lambda p: (int(440 - (p[1] + 0.55) * 400), int(450 - (p[0] + 0.1) * 400))
        for p in c[::3]: cv2.circle(im, px(p), 1, (int(60 + 600 * max(p[2] - table, 0)),) * 2 + (90,), -1)
        return im

    mode, target, placement, rec, saved, step, glide = "free", ready.copy(), "1", None, 0, 0, 0
    images, t_win, n_win, factor = None, time.time(), 0, 0.0
    while True:
        while not page.cmds.empty():
            c = page.cmds.get()
            if c in PLACEMENTS:
                placement, mode, rec = c, "free", None
                twin.set_arms(rt, ready); target = ready.copy()
                twin.place_shirt(rt, assets, a.garment, PLACEMENTS[c][1], 3, PLACEMENTS[c][2])
                for _ in range(fps): sim.step(ready)
            elif c == "b" and leaders.latest() is not None: mode, glide = "teleop", 2 * fps
            elif c == "f": mode = "free"
            elif c == "s": rec = {"state": [], "action": [], "joint_q": [], "particle_q": []}
            elif c == "d": rec = None
            elif c == "n" and rec and len(rec["state"]) > fps:
                score = g.score(cloth(), table)
                name = out / f"episode_{saved:03d}_{PLACEMENTS[placement][0]}"
                np.savez_compressed(str(name) + ".npz", **{k: np.asarray(v) for k, v in rec.items()},
                                    placement=PLACEMENTS[placement][0], shirt_xy=PLACEMENTS[placement][1], yaw_deg=PLACEMENTS[placement][2],
                                    substeps=a.substeps, cloth=json.dumps(twin.CLOTH))
                Path(str(name) + ".json").write_text(json.dumps({"frames": len(rec["state"]), "seconds": round(len(rec["state"]) / fps, 1),
                                                                 "placement": PLACEMENTS[placement][0], "score": score}, indent=1))
                print(f"saved {name.name}: {len(rec['state'])} frames, score {score['total']}", flush=True)
                saved, rec = saved + 1, None
        lead = leaders.latest()
        if mode == "teleop" and lead is not None:
            want = lead.copy()
            limit = MAX_STEP_DEG if glide <= 0 else max(0.4, np.abs(want - target)[[0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]].max() / max(glide, 1))
            joints = [i for i in range(14) if i not in (6, 13)]
            target[joints] += np.clip(want[joints] - target[joints], -limit, limit)
            target[[6, 13]] = want[[6, 13]]
            glide -= 1
        sim.step(target)
        step += 1; n_win += 1
        if rec is not None:
            rec["state"].append(sim.state_row()); rec["action"].append(target.copy())
            rec["joint_q"].append(rt.state_0.joint_q.numpy().copy()); rec["particle_q"].append(rt.state_0.particle_q.numpy().astype(np.float32))
        if step % a.view_every == 0:
            sk = sketch()
            if cams is not None:
                images = cams()
                tiles = [images[c] for c in cams.names]
                view = np.hstack([tiles[0], cv2.resize(sk, (640, 480))])
                if len(tiles) == 3: view = np.vstack([view, np.hstack(tiles[1:])])
            else:
                view = sk
            page.jpeg = cv2.imencode(".jpg", cv2.cvtColor(view, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()
        if time.time() - t_win > 1.0:
            factor = n_win / fps / (time.time() - t_win); t_win, n_win = time.time(), 0
            pins = rt.grasp.pin_count.numpy()[0].tolist()
            page.status = {"mode": mode, "placement": PLACEMENTS[placement][0], "recording": rec is not None,
                           "frames": len(rec["state"]) if rec else 0, "saved": saved, "speed": round(factor, 2),
                           "leaders": lead is not None, "fresh": list(leaders.fresh), "holding": pins,
                           "grip": [round(float(target[6]), 2), round(float(target[13]), 2)]}


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
    finally:
        sys.stdout.flush()
        os._exit(0)
