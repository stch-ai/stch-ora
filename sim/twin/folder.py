"""The key-point master: folds the shirt in the rig's order, each fold planned from the garment's mesh.

garment.py says what the fold is: five folds, each a line on the garment and the side carried over it. This module
carries them out. Before each fold it reads where the cloth's particles are now and works out, in the rig's frame,

  - the fold line: the best line through the particles that lie on it in the plan,
  - where to take hold: the particles of the carried side at the fold's grasp places, wherever they now are,
  - where to lay them: their mirror image across the line,

and then moves the pinch point up and over the line on an arc. It never looks at a camera; the cameras record what a
policy would see. Speeds and the hand's angle at the cloth are the operator's (taken from a teleop demo).
"""
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

import master

OPEN, SHUT = 0.55, 0.0      # the dataset's gripper values: the operator opens to about 0.55, and 0 is shut

# Which arm(s) make each fold of garment.fold_plan. A two-arm fold is held at the two corners of the carried side's far
# edge, a one-arm fold at that edge's middle.
ARMS = [("left", "right"), ("right",), ("left",), ("left", "right"), ("right",)]
SIDE_FOLDS = ()          # folds to hold by the body's strip where the sleeve joins it, not by the sleeve (tried: worse)
NEAR_M, FAR_M = 0.13, 0.70   # how near to its base and how far from it an arm takes hold: the pinch point reaches
                             # 0.72 m at table height, and under 0.13 m the hand has no steady angle to come down at.
                             # (0.20 moved the fourth fold's holds together and skewed it: 0 of 9 on the grid.)
LEANS = np.radians(np.arange(-80.0, 81.0, 10.0))   # the hand's lean away from its base that _pose may choose from


def minjerk(s):
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


class FoldMaster:
    def __init__(self, garment, ready_row, grasp_pose, table_z, sim_half_spacing=0.30, fps=30, pace=1.0, lift=0.9,
                 folds=(0, 1, 2, 3, 4), slack=0.025, edge_pct=95):
        """ready_row: the 14 numbers of the pose the arms wait in (the demos' start pose). grasp_pose: per arm, the
        pinch frame's pose at a grasp on the table, in the arm's base frame (from a demo). pace: 1 is the
        operator's speed; lift: how high the arc rises, as a share of the carried distance."""
        self.g, self.table_z, self.fps, self.pace, self.lift = garment, table_z, fps, pace, lift
        self.slack, self.edge_pct = slack, edge_pct
        self.stages, self.folds = garment.stages(), folds
        self.arms = {}
        for name, o, sign in (("left", 0, 1.0), ("right", 7, -1.0)):
            q = np.radians(ready_row[o:o + 6])
            self.arms[name] = {"o": o, "base": np.array([0.0, sign * sim_half_spacing, 0.0]), "q": q,
                               "ready": master.fk(q), "home": q, "grasp": grasp_pose[name], "grip": SHUT, "segments": [], "t": 0.0,
                               "pose": master.fk(q)}
        self.k, self.wait, self.log, self.ik_err, self.done = -1, int(0.5 * fps), [], 0.0, False

    # ---- planning one fold from the cloth as it is ------------------------------------------------------------------

    def plan(self, k, cloth):
        st, arms = self.stages[k], ARMS[k]
        on_line = np.abs(st["dist"]) < 0.012
        pts = cloth[on_line, :2]
        centre = pts.mean(0)
        _, _, vt = np.linalg.svd(pts - centre)
        along = vt[0]
        normal = np.array([-along[1], along[0]])
        moving = np.nonzero(st["moving"])[0]
        if (cloth[moving, :2].mean(0) - centre) @ normal < 0: normal = -normal            # towards the carried side
        sleeves = moving[self.g.sleeve[moving]]
        if k in SIDE_FOLDS: moving = moving[~self.g.sleeve[moving]]                        # hold the body's strip, not the sleeve
        far = (cloth[moving, :2] - centre) @ normal                                        # each carried particle's distance from the line
        edge = moving[far > np.percentile(far, self.edge_pct if k not in SIDE_FOLDS else 75)]         # the carried side's far edge
        s = (cloth[edge, :2] - centre) @ along
        if len(arms) == 2:
            lo, hi = edge[s < np.percentile(s, 22)], edge[s > np.percentile(s, 78)]
            lo, hi = self._corner(cloth, lo, along, centre, 1), self._corner(cloth, hi, along, centre, -1)
            holds = {"left": lo, "right": hi} if cloth[lo, 1].mean() > cloth[hi, 1].mean() else {"left": hi, "right": lo}
        elif k in SIDE_FOLDS and len(sleeves):
            # where the sleeve joins the strip: a hold there brings the sleeve in with it
            join = np.abs(s - np.median((cloth[sleeves, :2] - centre) @ along))
            holds = {arms[0]: edge[join < max(0.025, np.percentile(join, 20))]}
        else:
            mid = np.abs(s - np.median(s))
            holds = {arms[0]: edge[mid < max(0.02, np.percentile(mid, 15))]}
        entry = {"fold": st["fold"]["name"], "line": [centre.round(3).tolist(), along.round(3).tolist()], "arms": {}}
        for arm, ids in holds.items():
            ids = self._in_reach(arm, cloth, ids, edge, moving)
            xy = cloth[ids, :2].mean(0) - 0.012 * normal                                  # a finger's width in from the very edge
            stack = cloth[np.linalg.norm(cloth[:, :2] - xy, axis=1) < 0.015, 2]
            z = np.median(stack) if len(stack) else cloth[ids, 2].mean()                   # mid-stack: take every layer there
            grasp = np.array([*xy, max(self.table_z + 0.004, z)])
            r = float((grasp[:2] - centre) @ normal)
            foot = grasp[:2] - r * normal
            lay = foot - (r - self.slack) * normal          # short of the mirror image: cloth this thick needs length to go round the fold
            near = np.linalg.norm(cloth[:, :2] - lay, axis=1) < 0.04
            lay_z = (cloth[near, 2].max() if near.any() else self.table_z) + 0.02
            self._segments(arm, grasp, foot, normal, r, lay_z)
            entry["arms"][arm] = {"grasp": grasp.round(3).tolist(), "lay": [*lay.round(3).tolist(), round(float(lay_z), 3)],
                                  "carry_m": round(2 * r, 3), "particles": int(len(ids)), "ik_mm": 0.0}
            self.arms[arm]["ids"], self.arms[arm]["lay"] = ids, lay
        self.log.append(entry)

    @staticmethod
    def _corner(cloth, ids, along, centre, inward):
        """The particles of one end of the far edge, stepped in from the very corner along the edge."""
        s = (cloth[ids, :2] - centre) @ along * -inward
        return ids[(s <= np.percentile(s, 80)) | (len(ids) < 8)]

    def _in_reach(self, arm, cloth, ids, edge, moving):
        """ids if the arm reaches them. If not, as many particles that it does reach, the nearest to them: of the far
        edge if any, else of the whole carried side. A hold out of reach closes on nothing."""
        base = self.arms[arm]["base"][:2]
        want = cloth[ids, :2].mean(0)
        if NEAR_M <= np.linalg.norm(want - base) <= FAR_M: return ids
        for pool in (edge, moving):
            d = np.linalg.norm(cloth[pool, :2] - base, axis=1)
            ok = pool[(d >= NEAR_M + 0.01) & (d <= FAR_M - 0.01)]
            if len(ok):
                d = np.linalg.norm(cloth[ok, :2] - want, axis=1)
                return ok[d <= np.sort(d)[min(len(d), len(ids)) - 1]]
        return ids

    def _check(self, cloth):
        """After a fold: how far from where it was to be laid each grasped patch ended (it tells a missed grasp)."""
        if not self.log: return
        for arm, rec in self.log[-1]["arms"].items():
            if "missed_m" not in rec:
                rec["missed_m"] = round(float(np.linalg.norm(cloth[self.arms[arm]["ids"], :2].mean(0) - self.arms[arm]["lay"])), 3)

    def note_pins(self, counts):
        """Called every frame with how many particles each gripper holds (left, right): kept as each fold's most."""
        if self.log:
            for arm, n in zip(("left", "right"), counts):
                rec = self.log[-1]["arms"].get(arm)
                if rec: rec["held"] = max(rec.get("held", 0), int(n))

    def _pose(self, arm, xyz):
        """A pinch pose in the arm's base frame: at xyz (rig frame), with the hand angled as the operator's was at a
        grasp, swung round the base with the target (the same wrist, a different shoulder turn), then leaned away from
        the base or towards it as far as the arm needs to get there."""
        a = self.arms[arm]
        p = np.asarray(xyz, float) - a["base"]
        azimuth = np.arctan2(p[1], p[0])
        swing = azimuth - np.arctan2(a["grasp"][1, 3], a["grasp"][0, 3])
        # Far from the base the wrist can't stay nearly upright: an arm at full stretch leans its hand outward. Close
        # to the base, and high over it, the hand leans another way. Take the lean nearest the usual one that the arm
        # reaches.
        usual = np.radians(55.0) * float(np.clip((np.hypot(p[0], p[1]) - 0.42) / 0.22, 0.0, 1.0))
        best = None
        for lean in [usual, *sorted(LEANS, key=lambda x: abs(x - usual))]:
            outward = R.from_rotvec(lean * np.array([-np.sin(azimuth), np.cos(azimuth), 0.0]) * -1.0)
            T = np.eye(4)
            T[:3, :3] = (outward * R.from_euler("z", swing)).as_matrix() @ a["grasp"][:3, :3]
            T[:3, 3] = p
            err = master.ik(T, a["home"], iters=40, turn_weight=0.3)[1]
            if best is None or err < best[0]: best = (err, T)
            if err < 0.003: break
        return best[1]

    def _segments(self, arm, grasp, foot, normal, r, lay_z):
        a, p = self.arms[arm], 1.0 / self.pace
        seg = []
        seg.append((self._pose(arm, grasp + [0, 0, 0.10]), OPEN, 1.3 * p))
        seg.append((self._pose(arm, grasp), OPEN, 0.6 * p))
        seg.append((self._pose(arm, grasp), SHUT, 0.45 * p))
        rise = float(np.clip(self.lift * r, 0.06, 0.15))
        arc_time = float(np.clip(1.3 + 4.0 * r, 1.6, 3.2)) * p
        steps = 8
        for i in range(1, steps + 1):                                    # up and over the fold line
            th = np.pi * i / steps
            xy = foot + (r - self.slack * i / steps) * np.cos(th) * normal
            z = grasp[2] + (lay_z - grasp[2]) * i / steps + rise * np.sin(th)
            seg.append((self._pose(arm, [*xy, z]), SHUT, arc_time / steps, "linear"))
        seg.append((seg[-1][0], OPEN, 0.45 * p))
        up = seg[-1][0].copy(); up[2, 3] += 0.10
        seg.append((up, OPEN, 0.6 * p))
        seg.append((a["ready"], OPEN, 1.1 * p))
        a["segments"], a["t"] = seg, 0.0

    # ---- stepping ---------------------------------------------------------------------------------------------------

    def step(self, cloth):
        """The next frame's 14-number command. cloth: the particles now, in the rig's frame."""
        busy = any(a["segments"] for a in self.arms.values())
        if not busy:
            if self.wait > 0:
                self.wait -= 1
            elif self.k + 1 < len(self.folds):
                self._check(cloth)
                self.k += 1
                self.plan(self.folds[self.k], cloth)
                self.wait = int(0.4 * self.fps)                           # the pause after this fold, before the next
            else:
                self._check(cloth)
                self.done = True
        row, worst = np.zeros(14, np.float32), 0.0
        for name, a in self.arms.items():
            if a["segments"]:
                target, grip, dur, *kind = a["segments"][0]
                if a["t"] == 0.0: a["from"], a["from_grip"] = a["pose"].copy(), a["grip"]
                a["t"] += 1.0 / self.fps
                s = min(a["t"] / dur, 1.0)
                w = s if kind else minjerk(s)
                pose = np.eye(4)
                pose[:3, 3] = a["from"][:3, 3] * (1 - w) + target[:3, 3] * w
                pose[:3, :3] = Slerp([0, 1], R.from_matrix([a["from"][:3, :3], target[:3, :3]]))(w).as_matrix()
                a["pose"], a["grip"] = pose, a["from_grip"] + (grip - a["from_grip"]) * min(s * 2.5, 1.0)
                a["q"], e = master.ik(pose, a["q"], iters=25, turn_weight=0.08)
                if e > 0.002:                                             # at full stretch: let the hand's angle give way more
                    q, e2 = master.ik(pose, a["q"], iters=60, turn_weight=0.02)
                    if e2 < e: a["q"], e = q, e2
                worst = max(worst, e)
                rec = self.log[-1]["arms"].get(name)
                if rec: rec["ik_mm"] = max(rec["ik_mm"], round(e * 1000, 1))
                if s >= 1.0: a["segments"].pop(0); a["t"] = 0.0
            row[a["o"]:a["o"] + 6] = np.degrees(a["q"])
            row[a["o"] + 6] = a["grip"]
        self.ik_err = worst
        return row
