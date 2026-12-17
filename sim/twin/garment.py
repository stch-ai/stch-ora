"""The shirt as the scripted master knows it: its key points on the mesh, and a 100-point rubric for a fold.

Everything here is computed from the garment's flat template (one position per mesh particle) and a cloth state (the
same particles, wherever they are now). numpy and OpenCV only, so it runs in the sim on the VM and on the Mac alike.

Garment coordinates: u runs from the hem (0) to the collar, v across the shirt (0 on its centre line, positive to the
rig's left when the shirt lies collar away from the arms, so 'left' and 'right' below are the left and right arm's
sides). Both are in metres on the flat garment.
"""
import numpy as np


class Garment:
    def __init__(self, template_xyz, triangles, scale=1.0, side_inset=0.04):
        """template_xyz: ClothDojo's flat template (collar towards +y, the shirt's width along x)."""
        t = np.asarray(template_xyz, float)
        self._template_z = t[:, 2]
        self.side_inset = side_inset           # how far inside the body's edge each side fold's line runs
        self.tri = np.asarray(triangles, int)
        u = (t[:, 1] - t[:, 1].min()) * scale
        hemward = t[:, 1] < np.percentile(t[:, 1], 40)                     # below the sleeves: the body alone
        centre = (t[hemward, 0].min() + t[hemward, 0].max()) / 2
        v = -(t[:, 0] - centre) * scale      # the template's +x is the rig's right once the collar points away from the arms
        self.u, self.v, self.length = u, v, float(u.max())
        self.half_width = float(np.abs(v[hemward]).max())                  # the body's half width near the hem
        # Where the sleeves leave the body: the lowest u at which the shirt is clearly wider than its body
        steps = np.linspace(0, self.length, 60)
        wide = [np.abs(v[(u >= a) & (u < b)]).max() > self.half_width + 0.04 for a, b in zip(steps[:-1], steps[1:])]
        self.armpit_u = float(steps[int(np.argmax(wide))])
        self.sleeve = np.abs(v) > self.half_width + 0.02                   # particles of either sleeve
        a = self.tri
        e1, e2 = self._flat()[a[:, 1]] - self._flat()[a[:, 0]], self._flat()[a[:, 2]] - self._flat()[a[:, 0]]
        self.tri_area = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
        self.flat_area = float(self._footprint(self._flat())[0])
        self.keys = self._key_points()

    def _flat(self):
        return np.stack([self.u, self.v], 1)

    def near(self, u, v, radius=0.02):
        """The particles (both layers) within radius of a place on the flat garment."""
        d = np.hypot(self.u - u, self.v - v)
        return np.nonzero(d < max(radius, d.min() + 1e-6))[0]

    def _key_points(self):
        """Named places on the garment, each a set of particle indices."""
        L, w, a = self.length, self.half_width, self.armpit_u
        tip = {s: int(np.argmax(self.v * s)) for s in (1, -1)}
        top = {s: self.u[(self.v * s > w * 0.55) & (self.v * s < w * 0.95) & (self.u > a)].max() for s in (1, -1)}
        keys = {"collar": self.near(L, 0.0), "hem_centre": self.near(0.0, 0.0)}
        for name, s in (("left", 1), ("right", -1)):
            keys[f"hem_{name}"] = self.near(0.0, s * w)
            keys[f"side_{name}"] = self.near(a * 0.5, s * w)               # half way up the body's side
            keys[f"armpit_{name}"] = self.near(a, s * w)
            keys[f"shoulder_{name}"] = self.near(top[s], s * w * 0.75)
            keys[f"sleeve_{name}"] = self.near(self.u[tip[s]], self.v[tip[s]])
        return keys

    def where(self, cloth_xyz, key):
        """A key point's position now: the mean of its particles."""
        return np.asarray(cloth_xyz)[self.keys[key]].mean(0)

    def fold_plan(self):
        """The rig's fold as five folds on the garment, in the operator's order. Each is a line (a point on it and
        its direction, in garment coordinates u, v) and the side that is carried over it (+1: the side to the left of
        the direction). Lines are placed on the garment as it lies after the folds before.
          1 collar half over the hem half     2 right side in     3 left side in
          4 near half over the far half       5 right half over the left"""
        L, w = self.length, self.half_width
        mid, tuck = 0.52 * L, w - self.side_inset   # each side fold takes the sleeve and a strip of the body
        return [{"name": "top over bottom", "point": (mid, 0.0), "dir": (0.0, 1.0), "side": -1},
                {"name": "right side in", "point": (0.0, -tuck), "dir": (1.0, 0.0), "side": -1},
                {"name": "left side in", "point": (0.0, tuck), "dir": (1.0, 0.0), "side": 1},
                {"name": "near over far", "point": (mid / 2, 0.0), "dir": (0.0, 1.0), "side": 1},
                {"name": "right over left", "point": (0.0, 0.0), "dir": (1.0, 0.0), "side": -1}]

    def stages(self, layer_m=0.005):
        """The garment before each fold of the plan and after the last, as exact geometry: a list of (u, v, height)
        arrays, with for each fold the particles carried and every particle's signed distance to its line."""
        order = np.argsort(np.argsort(self._template_z))                   # the flat shirt is two layers: back, front
        p = np.stack([self.u, self.v, np.where(order < len(order) / 2, 0.0, layer_m) + layer_m / 2], 1)
        out = []
        for f in self.fold_plan():
            a, d = np.array(f["point"]), np.array(f["dir"])
            normal = np.array([-d[1], d[0]]) * f["side"]                    # points to the carried side
            dist = (p[:, :2] - a) @ normal
            moving = dist > 0
            out.append({"before": p.copy(), "moving": moving, "dist": dist, "fold": f})
            stay_top = p[~moving, 2].max()
            p = p.copy()
            p[moving, :2] -= 2 * dist[moving, None] * normal
            p[moving, 2] = stay_top + layer_m + (p[moving, 2].max() - p[moving, 2])
        out.append({"before": p.copy()})
        return out

    def ideal_fold(self, layer_m=0.005):
        """The fold_plan carried out exactly, as geometry: each fold mirrors the carried side across its line and
        lays it, turned over, on top of what stays. Returns particle positions (u, v, height above the table). It is
        what a perfect operator would leave if cloth had no say; settled in the simulator it shows the best score this
        cloth can reach."""
        order = np.argsort(np.argsort(self._template_z))                   # the flat shirt is two layers: back, front
        p = np.stack([self.u, self.v, np.where(order < len(order) / 2, 0.0, layer_m) + layer_m / 2], 1)
        for f in self.fold_plan():
            a, d = np.array(f["point"]), np.array(f["dir"])
            normal = np.array([-d[1], d[0]]) * f["side"]                    # points to the carried side
            dist = (p[:, :2] - a) @ normal
            moving = dist > 0
            if not moving.any(): continue
            stay_top = p[~moving & (np.abs(dist) < 0.5), 2].max() if (~moving).any() else 0.0
            p[moving, :2] -= 2 * dist[moving, None] * normal
            p[moving, 2] = stay_top + layer_m + (p[moving, 2].max() - p[moving, 2])
        return p

    # ---- the rubric ------------------------------------------------------------------------------------------------

    @staticmethod
    def _footprint(xy):
        """The area the points cover seen from above (m2), and their filled mask's outline."""
        import cv2
        cell = 0.004
        p = ((xy - xy.min(0)) / cell).astype(np.int32) + 4
        m = np.zeros((p[:, 1].max() + 5, p[:, 0].max() + 5), np.uint8)
        m[p[:, 1], p[:, 0]] = 1
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        return m.sum() * cell * cell, m

    BODY_KEYS = ("collar", "hem_centre", "hem_left", "hem_right", "side_left", "side_right", "armpit_left", "armpit_right",
                 "shoulder_left", "shoulder_right")

    def key_error(self, cloth_xyz):
        """How far the body's ten key points are from where the exact fold puts them, in metres (root mean square),
        after sliding and turning the exact fold's layout to fit best. The sleeve tips are left out: 'sleeves in'
        covers them, and a tidy fold can lay a sleeve in more than one way."""
        ideal = self.ideal_fold()
        a = np.array([ideal[self.keys[k], :2].mean(0) for k in self.BODY_KEYS])
        b = np.array([np.asarray(cloth_xyz)[self.keys[k], :2].mean(0) for k in self.BODY_KEYS])
        a0, b0 = a - a.mean(0), b - b.mean(0)
        best = np.inf
        for mirror in (1.0, -1.0):          # either handedness: the layout is compared, not which way up it was made
            am = a0 * [1.0, mirror]
            u_, _, vt = np.linalg.svd(am.T @ b0)
            r = u_ @ np.diag([1.0, np.linalg.det(u_ @ vt)]) @ vt
            best = min(best, float(np.sqrt(((am @ r - b0) ** 2).sum(1).mean())))
        return best

    def wrinkle(self, cloth_xyz, tilt_deg=30.0, line_m=0.015):
        """How crumpled the cloth lies: the share of its area (as cut, flat) that is tilted more than tilt_deg from
        the table. A shirt lying flat, or folded into flat layers, is near 0; a bunched one is not, however compact.
        Triangles within line_m of a planned fold line are left out: they bend by design."""
        if not hasattr(self, "_on_line") or self._on_line[0] != line_m:
            near = np.zeros(len(self.u), bool)
            for st in self.stages()[:-1]: near |= np.abs(st["dist"]) < line_m
            self._on_line = (line_m, near[self.tri].any(1))
        c = np.asarray(cloth_xyz, float)
        a, b, d = c[self.tri[:, 0]], c[self.tri[:, 1]], c[self.tri[:, 2]]
        n = np.cross(b - a, d - a)
        upright = np.abs(n[:, 2]) / np.maximum(np.linalg.norm(n, axis=1), 1e-12) < np.cos(np.radians(tilt_deg))
        counted = self.tri_area * ~self._on_line[1]
        return float((counted * upright).sum() / max(counted.sum(), 1e-9))

    def score(self, cloth_xyz, table_z):
        """A fold's score out of 100, with each part's points and the measurement behind it.

        The fold being scored is the rig's: the shirt folded into a small rectangle with its sleeves inside.
          key points   35  the body's ten key points lie where the exact fold puts them
          compact      20  the area it covers from above, against the flat shirt's
          rectangular  15  how much of its bounding rectangle it fills
          sleeves in   15  how much of both sleeves lies within the folded body's outline
          settled      15  the stack is low and nothing hangs from a gripper
        Each part is linear between a 'full marks' and a 'no marks' value (RUBRIC). Those values are set to what the
        exact fold reaches once this simulator's cloth has settled, which stacks several times thicker than fabric
        (twin.py ideal): 100 means as good as perfect geometry gets here. A shirt left flat scores 0."""
        import cv2
        c = np.asarray(cloth_xyz, float)
        area, _ = self._footprint(c[:, :2])
        (_, (rw, rh), _) = cv2.minAreaRect(c[:, :2].astype(np.float32))
        body = c[~self.sleeve]
        rect = cv2.minAreaRect(body[:, :2].astype(np.float32))
        box = cv2.boxPoints((rect[0], (rect[1][0] + 0.02, rect[1][1] + 0.02), rect[2]))
        inside = np.array([cv2.pointPolygonTest(box, (float(x), float(y)), False) >= 0 for x, y in c[self.sleeve][::3, :2]])
        height = c[:, 2] - table_z
        measured = {"key_points": self.key_error(c), "compact": area / self.flat_area, "rectangular": area / max(rw * rh, 1e-9),
                    "sleeves_in": float(inside.mean()), "settled": float(np.percentile(height, 99.5))}
        parts = {}
        for name, (points, full, zero) in RUBRIC.items():
            parts[name] = points * float(np.clip((measured[name] - zero) / (full - zero), 0, 1))
        folded = parts["compact"] / RUBRIC["compact"][0]
        parts["settled"] *= folded                      # a shirt left lying flat is low and at rest: no credit
        parts["sleeves_in"] *= folded
        parts = {k: round(v, 1) for k, v in parts.items()}
        return {"total": round(sum(parts.values()), 1), "parts": parts, "measured": {k: round(float(v), 3) for k, v in measured.items()},
                "box_m": [round(float(max(rw, rh)), 3), round(float(min(rw, rh)), 3)]}


# part: (points, the measurement that earns all of them, the measurement that earns none)
RUBRIC = {
    "key_points": (35, 0.03, 0.12),     # metres: the body key points' RMS distance from the exact fold's layout
    "compact": (20, 0.20, 0.42),        # share of the flat shirt's area still covered (the settled exact fold: 0.19)
    "rectangular": (15, 0.80, 0.55),    # footprint / its bounding rectangle (the settled exact fold: 0.81)
    "sleeves_in": (15, 0.95, 0.50),     # share of sleeve particles within the folded body's outline
    "settled": (15, 0.15, 0.25),        # metres: the cloth's highest point (the settled exact fold: 0.15 after 5 s)
}
