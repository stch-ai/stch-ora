"""Run the ClothDojo twin with a crease-holding arm and synchronized two-hand carries.

Use the same working directory, interpreter and arguments as twin.py fold:
    python /path/to/sim/crease_fold.py fold --out /path/to/run --save-trace
Add --sleeve-anchors-only to leave the support hand parked during the final fold.
--inner-hem-grasps selects two interior grip points for the fourth fold.
--match-hem-landing aims the fourth fold at its observed receiving patches.
"""
import numpy as np

import folder


class CreaseFolder(folder.FoldMaster):
    sleeve_anchors_only = False
    inner_hem_grasps = False
    match_hem_landing = False

    def _segments(self, arm, grasp, foot, normal, r, lay_z):
        if self.match_hem_landing and self.current_fold == 3:
            # Land on the current receiving material. A mirror about the fitted
            # crease can fall short when the shirt is already distorted.
            target = self.hem_targets[arm]
            shift = grasp[:2] - target[:2]
            distance = np.linalg.norm(shift)
            if distance > 1e-5:
                normal = shift / distance
                r = (distance + self.slack) / 2
                foot = grasp[:2] - r * normal
                lay_z = target[2]
        # Lower the edge close to the receiving layer, then let motion die away before opening.
        super()._segments(arm, grasp, foot, normal, r, lay_z - 0.012)
        segments = self.arms[arm]["segments"]
        release = next(i for i in range(3, len(segments)) if segments[i][1] == folder.OPEN)
        segments.insert(release, (segments[release][0], folder.SHUT, 0.55 / self.pace))

    def _in_reach(self, arm, cloth, ids, edge, moving):
        if self.inner_hem_grasps and self.current_fold == 3:
            # Support the middle of the hem. At each quarter-span, find the
            # exposed near edge locally; a global leading-edge mask can miss
            # the middle of a scalloped hem entirely.
            line = cloth[np.abs(self.stages[3]["dist"]) < 0.012, :2]
            centre = line.mean(axis=0)
            _, _, vt = np.linalg.svd(line - centre, full_matrices=False)
            along = vt[0] if vt[0, 1] > 0 else -vt[0]
            normal = np.array([-along[1], along[0]])
            xy = cloth[moving, :2] - centre
            normal *= np.sign(xy.mean(axis=0) @ normal)
            lateral = xy @ along
            lo, hi = np.percentile(lateral, [2, 98])
            fraction = 0.75 if arm == "left" else 0.25
            lane = moving[np.abs(lateral - (lo + fraction * (hi - lo))) < 0.018]
            if len(lane):
                depth = (cloth[lane, :2] - centre) @ normal
                ids = lane[depth >= np.percentile(depth, self.edge_pct)]
        ids = super()._in_reach(arm, cloth, ids, edge, moving)
        if self.match_hem_landing and self.current_fold == 3:
            from scipy.spatial import cKDTree
            fixed = np.flatnonzero(~self.stages[3]["moving"])
            ideal = self.stages[4]["before"][:, :2]
            _, near = cKDTree(ideal[fixed]).query(ideal[ids], k=8)
            xy = np.median(cloth[fixed[near], :2].mean(axis=1), axis=0)
            around = np.linalg.norm(cloth[:, :2] - xy, axis=1) < 0.04
            top = cloth[around, 2].max() if around.any() else self.table_z
            self.hem_targets[arm] = np.r_[xy, top + 0.02]
        return ids

    def plan(self, k, cloth):
        self.current_fold = k
        self.hem_targets = {}
        super().plan(k, cloth)
        active = folder.ARMS[k]
        entry = self.log[-1]
        for name in active:
            rec = entry["arms"][name]
            if name in self.hem_targets:
                target = self.hem_targets[name]
                self.arms[name]["lay"] = target[:2]
                rec["lay"] = target.round(3).tolist()
                rec["carry_m"] = round(float(np.linalg.norm(target[:2] - rec["grasp"][:2])), 3)
            rec["lay"][2] = round(rec["lay"][2] - 0.012, 3)
        if len(active) == 2:
            # A shorter radius gives the stock controller a shorter carry. Keep each corner at
            # the same angular phase so one corner cannot start releasing while the other travels.
            left, right = (self.arms[name]["segments"] for name in active)
            for i, (a, b) in enumerate(zip(left, right)):
                duration = max(a[2], b[2])
                left[i] = (*a[:2], duration, *a[3:])
                right[i] = (*b[:2], duration, *b[3:])
            return

        if self.sleeve_anchors_only and k == 4:
            return

        carrier = active[0]
        helper = "left" if carrier == "right" else "right"
        arm = self.arms[helper]
        grasp = np.asarray(entry["arms"][carrier]["grasp"][:2])
        centre, along = np.asarray(entry["line"])
        normal = np.array([-along[1], along[0]])
        normal *= np.sign((grasp - centre) @ normal)
        xy = cloth[:, :2]
        depth = (centre - xy) @ normal
        # Keep the helper beside the sweep of the carrying hand, on the stationary side
        # of the *observed* crease. Use the material mask as well in case layers overlap.
        offset = np.abs((xy - grasp) @ along)
        reach = np.linalg.norm(xy - arm["base"][:2], axis=1)
        candidates = np.flatnonzero(
            ~self.stages[k]["moving"] & (depth > 0.012) & (depth < 0.065)
            & (offset > 0.095) & (reach > folder.NEAR_M + 0.015) & (reach < folder.FAR_M - 0.025)
        )
        if not len(candidates):
            entry["anchor"] = "no reachable crease patch"
            return
        cost = (np.abs(depth - 0.03) + np.abs(offset - 0.12) + 0.15 * reach)[candidates]
        chosen = candidates[np.argmin(cost)]
        local = np.linalg.norm(xy - xy[chosen], axis=1) < 0.012
        point = np.r_[xy[chosen], max(self.table_z + 0.004, np.max(cloth[local, 2]) - 0.003)]
        pose = self._pose(helper, point)
        up = self._pose(helper, point + [0, 0, 0.10])
        # Stay closed through the carrier's arc and dwell, then release together.
        carrier_segments = self.arms[carrier]["segments"]
        release = next(i for i in range(3, len(carrier_segments)) if carrier_segments[i][1] == folder.OPEN)
        # Match even the intermediate arc segments: step() rounds each segment to
        # frames separately and scales the jaw interpolation by that segment's duration.
        arm["segments"] = []
        for i, (_, grip, duration, *kind) in enumerate(carrier_segments):
            if i == 0 or i == release + 1:
                target = up
            elif i == release + 2:
                target = arm["ready"]
            else:
                target = pose
            arm["segments"].append((target, grip, duration, *kind))
        arm["t"] = 0.0
        arm["ids"], arm["lay"] = np.flatnonzero(local), point[:2]
        entry["arms"][helper] = {"role": "anchor", "grasp": point.round(3).tolist(),
                                 "lay": point.round(3).tolist(), "ik_mm": 0.0}


if __name__ == "__main__":
    import sys

    import twin

    if "--sleeve-anchors-only" in sys.argv:
        sys.argv.remove("--sleeve-anchors-only")
        CreaseFolder.sleeve_anchors_only = True

    if "--inner-hem-grasps" in sys.argv:
        sys.argv.remove("--inner-hem-grasps")
        CreaseFolder.inner_hem_grasps = True

    if "--match-hem-landing" in sys.argv:
        sys.argv.remove("--match-hem-landing")
        CreaseFolder.match_hem_landing = True

    folder.FoldMaster = CreaseFolder
    twin.main()
