"""The rig's five folds made with no arms: patches of cloth are pinned and carried over each fold line on an arc.

It is the key-point folder (folder.py) with the arms taken out. Each fold is planned the same way from the cloth's
particles: the fold line, the hold or two holds on the carried side's far edge, and where to lay them. Then, in place
of a gripper, every particle within patch_m of a hold is moved along the same arc at the same speed and let go. What
is left is the cloth's own behaviour: twin.py ghost runs it on this twin's cloth, and sims/piper-lehome on PhysX
particle cloth. numpy only, and it knows no simulator.
"""
import numpy as np

HOLDS = [2, 1, 1, 2, 1]     # how many holds make each fold of garment.fold_plan (the rig: both arms, right, left, both, right)


class GhostFolder:
    def __init__(self, garment, table_z, pace=1.0, lift=0.9, slack=0.025, edge_pct=95, patch_m=0.02, folds=(0, 1, 2, 3, 4),
                 holds=HOLDS):
        """pace: 1 is the operator's speed. lift: how high the arc rises, as a share of the carried distance. slack:
        lay each fold this far short of its mirror image. patch_m: the radius of cloth a hold takes. holds: how many
        holds make each fold of the plan (1 or 2)."""
        self.g, self.table_z, self.pace, self.lift, self.hold_counts = garment, table_z, pace, lift, list(holds)
        self.slack, self.edge_pct, self.patch_m = slack, edge_pct, patch_m
        self.stages, self.folds = garment.stages(), list(folds)
        self.k, self.holds, self.times, self.next_at, self.log, self.done = -1, [], None, 0.5, [], False

    def plan(self, k, cloth, t):
        st = self.stages[k]
        pts = cloth[np.abs(st["dist"]) < 0.012, :2]                     # the particles on the fold line
        centre = pts.mean(0)
        along = np.linalg.svd(pts - centre)[2][0]
        normal = np.array([-along[1], along[0]])
        moving = np.nonzero(st["moving"])[0]
        if (cloth[moving, :2].mean(0) - centre) @ normal < 0: normal = -normal            # towards the carried side
        far = (cloth[moving, :2] - centre) @ normal
        edge = moving[far > np.percentile(far, self.edge_pct)]                            # the carried side's far edge
        s = (cloth[edge, :2] - centre) @ along
        if self.hold_counts[k] == 2:
            groups = [self._corner(cloth, edge[s < np.percentile(s, 22)], along, centre, 1),
                      self._corner(cloth, edge[s > np.percentile(s, 78)], along, centre, -1)]
        else:
            mid = np.abs(s - np.median(s))
            groups = [edge[mid < max(0.02, np.percentile(mid, 15))]]
        self.holds, entry = [], {"fold": st["fold"]["name"], "holds": []}
        for ids in groups:
            xy = cloth[ids, :2].mean(0) - 0.012 * normal                                  # a finger's width in from the very edge
            near = np.linalg.norm(cloth[:, :2] - xy, axis=1)
            stack = cloth[near < 0.015, 2]
            z = max(self.table_z + 0.004, float(np.median(stack)) if len(stack) else float(cloth[ids, 2].mean()))
            taken = np.nonzero((near < self.patch_m) & (np.abs(cloth[:, 2] - z) < 0.02))[0]   # every layer at the hold
            r = float((xy - centre) @ normal)
            foot = xy - r * normal
            lay = foot - (r - self.slack) * normal
            under = np.linalg.norm(cloth[:, :2] - lay, axis=1) < 0.04
            lay_z = (float(cloth[under, 2].max()) if under.any() else self.table_z) + 0.02
            self.holds.append({"ids": taken, "start": cloth[taken].copy(), "grasp": np.array([*xy, z]), "foot": foot, "normal": normal,
                               "r": r, "lay": lay, "lay_z": lay_z, "rise": float(np.clip(self.lift * r, 0.06, 0.15))})
            entry["holds"].append({"grasp": [round(float(v), 3) for v in (*xy, z)], "lay": [round(float(v), 3) for v in (*lay, lay_z)],
                                   "carry_m": round(2 * r, 3), "particles": int(len(taken))})
        p = 1.0 / self.pace
        arc = max(float(np.clip(1.3 + 4.0 * h["r"], 1.6, 3.2)) for h in self.holds) * p
        take = t + 0.45 * p                                              # the jaws close, then the carry, then they open
        self.times = {"take": t, "lift": take, "lay": take + arc, "free": take + arc + 0.45 * p}
        self.next_at = self.times["free"] + 2.1 * p                     # the arm's retreat and the pause before the next fold
        self.log.append(entry)

    @staticmethod
    def _corner(cloth, ids, along, centre, inward):
        """The particles of one end of the far edge, stepped in from the very corner along the edge."""
        s = (cloth[ids, :2] - centre) @ along * -inward
        return ids[(s <= np.percentile(s, 80)) | (len(ids) < 8)]

    def update(self, t, cloth):
        """Call once a frame with the cloth as it is. Plans the next fold when its time comes. Returns how many
        particles each hold has (two numbers, as the rig's two grippers)."""
        if self.times and t >= self.times["free"]:
            for h, rec in zip(self.holds, self.log[-1]["holds"]):       # how far from its place each patch was laid
                rec["missed_m"] = round(float(np.linalg.norm(cloth[h["ids"], :2].mean(0) - h["lay"])), 3)
            self.times, self.holds = None, []
        if not self.times and t >= self.next_at:
            if self.k + 1 < len(self.folds):
                self.k += 1
                self.plan(self.folds[self.k], cloth, t)
            else:
                self.done = True
        n = [len(h["ids"]) for h in self.holds] if self.times else []
        return (n + [0, 0])[:2]         # with one hold the second number is 0, whichever arm the rig would use

    def pins(self, t):
        """The particles held at time t and where each must be: (ids, positions), or None when nothing is held."""
        if not self.times or not (self.times["take"] <= t < self.times["free"]): return None
        s = float(np.clip((t - self.times["lift"]) / (self.times["lay"] - self.times["lift"]), 0.0, 1.0))
        ids, where = [], []
        for h in self.holds:
            th = np.pi * s
            xy = h["foot"] + (h["r"] - self.slack * s) * np.cos(th) * h["normal"]
            z = h["grasp"][2] + (h["lay_z"] - h["grasp"][2]) * s + h["rise"] * np.sin(th)
            ids.append(h["ids"])
            where.append(h["start"] + (np.array([*xy, z]) - h["grasp"]))
        return np.concatenate(ids), np.concatenate(where)
