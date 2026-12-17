"""The scripted master: one of the teleop demos, warped onto the sim's cloth.

A demo is the operator's hand path, timing and gripper commands. The master keeps all of that and moves only where
each grasp happens: a grasp goes to the cloth the simulator actually has near the demo's grasp point (it reads the
cloth's particles, which a camera policy can't), and the carry and release that follow keep that same shift. Between
grasps the shift is blended, so the motion stays the operator's. Each arm's joints are then re-solved for the shifted fingertip.

So the master folds the way the demos fold, and every demo is a different master.
"""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).resolve().parent
CHAIN = json.loads((HERE / "piper_chain.json").read_text())
SHUT = 0.08            # dataset gripper value below which the jaws count as closed (the sim pins cloth below 0.082)
REAL_HALF_SPACING = 0.307   # the real bases, centre to centre 0.614 m (tools/calib_head.py)


def fk(q_rad):
    """Pinch-point pose in the arm's base frame, from 6 joint angles."""
    T = np.eye(4)
    for j, q in zip(CHAIN["joints"], q_rad):
        T = T @ np.array(j["origin"])
        Rj = np.eye(4); Rj[:3, :3] = R.from_rotvec(np.array(j["axis"]) * q).as_matrix()
        T = T @ Rj
    P = np.eye(4); P[:3, 3] = CHAIN["pinch_in_link6"]
    return T @ P


def ik(target, seed, iters=12, damping=0.02, turn_weight=0.3):
    """Joint angles whose pinch-point pose is target (4x4), starting from seed. Damped least squares. turn_weight
    is how much a radian of hand-angle error counts against a metre of position error: lower it and the hand's angle
    gives way to reach the position."""
    q = np.array(seed, float)
    lo = np.array([j["limit"][0] for j in CHAIN["joints"]]); hi = np.array([j["limit"][1] for j in CHAIN["joints"]])

    def err(q):
        T = fk(q)
        return np.concatenate([target[:3, 3] - T[:3, 3], (R.from_matrix(target[:3, :3]) * R.from_matrix(T[:3, :3]).inv()).as_rotvec() * turn_weight])

    for _ in range(iters):
        e = err(q)
        if np.linalg.norm(e) < 2e-4: break
        J = np.stack([(err(q + d) - e) / -1e-5 for d in np.eye(6) * 1e-5], 1)
        q = np.clip(q + np.clip(J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(6), e), -0.2, 0.2), lo, hi)
    return q, float(np.linalg.norm(err(q)[:3]))


def events(grip):
    """(frame, 'close' | 'open') for one gripper's command column."""
    shut = grip < SHUT
    return [(int(i) + 1, "close" if shut[i + 1] else "open") for i in np.nonzero(np.diff(shut.astype(int)))[0] if i > 4]


class Master:
    """Step through a demo's actions, shifting each arm's fingertip onto the sim's cloth."""

    def __init__(self, actions, demo_box, sim_half_spacing, table_z, snap_m=0.08, inset_m=0.015, lookahead=(45, 15), program=None):
        """program: a fold program learned from an earlier run of this demo (learned(), below). With one, every
        grasp goes to a named particle of the garment and every release to where a named particle now lies, so the
        fold is the same particle-on-particle fold wherever the shirt starts."""
        self.program = program or {}
        self.act = np.asarray(actions, float)
        self.n = len(self.act)
        self.box, self.table_z, self.snap, self.inset, self.look = demo_box, table_z, snap_m, inset_m, lookahead
        self.arms = []
        for name, o, sign in (("left", 0, 1.0), ("right", 7, -1.0)):
            poses = [fk(np.radians(a[o:o + 6])) for a in self.act]
            self.arms.append({"name": name, "o": o, "base_real": np.array([0.0, sign * REAL_HALF_SPACING, 0.0]),
                              "base_sim": np.array([0.0, sign * sim_half_spacing, 0.0]), "poses": poses,
                              "events": events(self.act[:, o + 6]), "k": 0, "from": np.zeros(3), "to": np.zeros(3),
                              "f0": 0, "offset": np.zeros(3), "q": np.radians(self.act[0, o:o + 6]), "log": [],
                              "held": None, "pending": None, "learned": {}})
        self.sim_box = None
        self.ik_err = 0.0

    def start(self, cloth_xyz):
        """Call once with the settled cloth: fixes the demo-shirt to sim-shirt mapping."""
        x0, x1 = cloth_xyz[:, 0].min(), cloth_xyz[:, 0].max()
        body = cloth_xyz[(cloth_xyz[:, 0] > x0 + 0.1 * (x1 - x0)) & (cloth_xyz[:, 0] < x0 + 0.4 * (x1 - x0))]
        self.sim_box = {"x": [x0, x1], "y": [body[:, 1].min(), body[:, 1].max()]}     # hem to collar; the body's two sides
        self.rest = cloth_xyz.copy()                                                  # the flat garment: who neighbours whom
        for arm in self.arms: self._plan(arm, cloth_xyz, 0)

    def _map(self, p):
        """A point on the demo's table to the same place on the sim's shirt: hem to collar along x, body side to body
        side along y (the sleeves are left out, the two shirts' sleeves differ most)."""
        q = np.array(p, float)
        for i, ax in enumerate("xy"):
            a0, a1 = self.box[ax]; b0, b1 = self.sim_box[ax]
            q[i] = b0 + (p[i] - a0) * (b1 - b0) / (a1 - a0)
        return q

    def _plan(self, arm, cloth, frame):
        """The shift this arm's fingertip should have at its next event, from the cloth as it is now."""
        if arm["k"] >= len(arm["events"]):
            arm["to"] = np.zeros(3); return
        f, kind = arm["events"][arm["k"]]
        demo = arm["poses"][f][:3, 3] + arm["base_real"]
        named = self.program.get(arm["name"], {}).get(str(f), {})
        if kind == "open":
            # Let go where the operator did relative to where he took hold: the shift of the grasp carries through
            # the carry. (Mapping the release through the shirts' boxes instead stretched the cloth: the grasp had
            # snapped to the shoulder while the release went to the box's edge, the sleeve tip.)
            arm["to"] = arm["from"].copy()
            if named.get("q") is not None:      # the program names the particle this grasp was laid onto
                arm["to"][:2] = cloth[named["q"]][:2] - demo[:2]
            arm["log"].append({"frame": frame, "event": f, "kind": kind, "demo": demo.round(3).tolist(), "goal": (demo + arm["to"]).round(3).tolist()})
            return
        goal = self._map(demo)
        if named.get("p") is not None:          # the program names the particle to take hold of
            p = cloth[named["p"]]
            goal[:2] = p[:2]
            if demo[2] < self.table_z + 0.05: goal[2] = max(self.table_z + 0.004, min(demo[2], p[2] + 0.004))
        elif kind == "close":
            d = np.linalg.norm(cloth[:, :2] - goal[:2], axis=1)
            if d.min() < self.snap * 2:
                near = cloth[d < max(d.min() + 0.01, 0.012)]
                p = near[np.argmax(near[:, 2])]                      # the top layer there
                centre = cloth[:, :2].mean(0)
                inward = centre - p[:2]; inward /= max(np.linalg.norm(inward), 1e-6)
                goal[:2] = p[:2] + inward * self.inset * (d.min() > 0.005)   # off the cloth: come in over its edge
                if demo[2] < self.table_z + 0.05:                    # a grasp on the table, not one in the air
                    goal[2] = max(self.table_z + 0.004, min(demo[2], p[2] + 0.004))
        arm["to"] = goal - demo
        arm["log"].append({"frame": frame, "event": f, "kind": kind, "demo": demo.round(3).tolist(), "goal": goal.round(3).tolist()})

    def step(self, i, cloth_xyz):
        """The 14-number command for frame i, given the cloth now (rig frame)."""
        row = self.act[i].copy()
        worst = 0.0
        for arm in self.arms:
            ev = arm["events"]
            if arm["k"] < len(ev):
                f, _ = ev[arm["k"]]
                if f - i in self.look: self._plan(arm, cloth_xyz, i)       # look again shortly before acting
                if i >= f:                                                    # the event has happened: plan the next
                    self._learn(arm, f, ev[arm["k"]][1], cloth_xyz)
                    arm["from"], arm["f0"], arm["k"] = arm["to"].copy(), f, arm["k"] + 1
                    self._plan(arm, cloth_xyz, i)
            if arm["pending"] and i == arm["pending"][0] + 12:                # the released cloth has landed: on what?
                f_open, held = arm["pending"]; arm["pending"] = None
                far = np.linalg.norm(self.rest - self.rest[held], axis=1) > 0.08      # not the held patch itself
                below = cloth_xyz[:, 2] < cloth_xyz[held, 2] - 0.001
                d = np.where(far & below, np.linalg.norm(cloth_xyz[:, :2] - cloth_xyz[held, :2], axis=1), np.inf)
                arm["learned"][str(f_open)] = {"q": int(d.argmin()) if d.min() < 0.04 else None}
            f1 = ev[arm["k"]][0] if arm["k"] < len(ev) else self.n
            s = np.clip((i - arm["f0"]) / max(f1 - arm["f0"], 1), 0, 1)
            s = s * s * (3 - 2 * s)
            want = arm["from"] * (1 - s) + arm["to"] * s
            arm["offset"] += (want - arm["offset"]) * 0.2                    # no jumps when a plan changes
            target = arm["poses"][i].copy()
            target[:3, 3] += arm["offset"] + arm["base_real"] - arm["base_sim"]
            arm["q"], e = ik(target, arm["q"])
            worst = max(worst, e)
            row[arm["o"]:arm["o"] + 6] = np.degrees(arm["q"])
        self.ik_err = worst
        return row

    def _learn(self, arm, f, kind, cloth):
        """Note which particle a grasp took, and after a release (12 frames on, in step) which one it was laid on."""
        if kind == "close":
            pinch = fk(arm["q"])[:3, 3] + arm["base_sim"]
            d = np.linalg.norm(cloth - pinch, axis=1)
            arm["held"] = int(d.argmin()) if d.min() < 0.03 else None
            arm["learned"][str(f)] = {"p": arm["held"]}
        elif arm["held"] is not None:
            arm["pending"], arm["held"] = (f, arm["held"]), None

    def learned(self):
        """This run as a fold program: per arm and event, the particle taken (p) or the particle laid onto (q)."""
        return {arm["name"]: arm["learned"] for arm in self.arms}

    def report(self):
        return {arm["name"]: arm["log"] for arm in self.arms}


def fold_score(cloth_xyz, flat_area, table_z):
    """How folded the cloth is, from its particles: the area it covers from above against its flat area, and how
    tall it stands. A neat fold of a tee into a rectangle covers roughly a fifth to a third of its flat area."""
    import cv2
    xy = (cloth_xyz[:, :2] * 200).astype(np.int32)                   # 5 mm cells
    xy -= xy.min(0)
    m = np.zeros(xy.max(0)[::-1] + 1, np.uint8); m[xy[:, 1], xy[:, 0]] = 1
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    (_, (w, h), _) = cv2.minAreaRect(cloth_xyz[:, :2].astype(np.float32))
    return {"coverage": round(float(m.sum()) / 200 ** 2 / flat_area, 3), "box_m": [round(float(max(w, h)), 3), round(float(min(w, h)), 3)],
            "height_m": round(float(np.percentile(cloth_xyz[:, 2], 99) - table_z), 3),
            "centre_m": cloth_xyz[:, :2].mean(0).round(3).tolist()}
