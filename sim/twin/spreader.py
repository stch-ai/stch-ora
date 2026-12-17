"""The scripted spreader: lays the jeans flat from any lie, one move at a time, each move chosen from the cloth as it is.

FoldNet++ (arXiv 2609.12433, appendix A.1) writes unfolding this way: a rule reads the cloth's true state in the
simulator, which a camera policy can't, and picks the next move; the cameras record what a policy would see. Where
FoldNet++ flings a T-shirt, this drags: 104 cm of denim is not flung by two Pipers, and the station's operators
spread on the table.

The rule, run again after every move:

  1. Every particle has a place: where it lies when the jeans are spread (the goal). Its error is how far it is from
     it. Spread is spread whichever way round, so the goal is the nearest of four: either end to the left, either
     face up. A drag can't turn the jeans over or end for end.
  2. Done when the jeans cover the table as the goal does and the mean error is small.
  3. Otherwise take the most misplaced particle that has no cloth over it and that an arm can reach (the mover). The
     waist counts for more until it is in place, so the garment is anchored at one end first.
  4. The other arm takes a partner: an uncovered particle far from the mover on the garment. Each arm carries its
     particle to its own place. A partner already in place just holds, so the pull opens the cloth between the two
     in place of sliding all of it.
  5. A place an arm can't reach is cut short at its reach, and each arm keeps to its own side of the rig; the next
     move, by the other arm, takes the cloth on.
  6. The jaws shut with the fingertips pressed into the cloth, as a real gripper must, so a grasp takes every layer
     under it. A grasp where the cloth is one layer deep (FoldNet++'s "manipulable" test) is chosen first.
  7. The rule chooses only once the cloth is at rest. On the way down each gripper follows its particle, so a
     springy fold that gives way under the fingers is still met where it now is.
  8. Both arms shut at the same moment. The pinned particles are then read back (FoldNet++'s "Grasped?"). A
     gripper that took nothing, or mostly another layer, lets go and lifts; if it was the mover, both do. The rule
     then chooses again from the cloth as it lies.

With the edge pinch on (keep=), a grasp within 2 to 4 cm of the garment's outline (hems, waist, the legs' sides) takes
the top layer alone: the other layer's particles are dropped from the pin as it shuts. That stands for a finger
slid under an edge, which the sim's pin can't do and which is not yet checked on the real gripper.

With the pin off (friction=True, twin.py --no-pin) the jaws hold cloth by contact alone, so there are no pinned
particles to read. "Grasped?" is then the cloth within BETWEEN of the pinch point as the jaws shut, and during the
carry the aimed particle has to stay within SLIP of the pinch point: a gripper it has slipped out of opens and lifts
where it is (both do if it was the mover), and the rule chooses again. The edge pinch needs the pin.

It never looks at a camera. The hand's angle is set here, not an operator's: the pinch points down and leans outward
with reach, and the arm stays in the upright plane through its base and the target (joints 4 and 6 at zero).
"""
import numpy as np

import master

OPEN, SHUT = 0.05, 1.0                 # the jeans station's gripper values: 0 open, 1 shut (rig_jeans.json)
READY_AT = [0.24, 0.0, 0.22]           # the waiting pinch point, in the arm's base frame
REACH = (0.16, 0.60)                   # how near and how far from its base an arm's pinch point works, on the table
BETWEEN = 0.015                        # pin off: cloth this near the pinch point as the jaws shut is between them (m)
SLIP = 0.04                            # pin off: the aimed particle further than this from the pinch point has slipped out (m)
ACROSS = 0.12                          # how far past the rig's middle line an arm works: the arms never cross
TURNING = [0, 1, 2, 4]                 # the joints that move: shoulder turn, shoulder, elbow, wrist pitch
LIMITS = np.array([master.CHAIN["joints"][i]["limit"] for i in TURNING])


def minjerk(s):
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def six(q4):
    q = np.zeros(6); q[TURNING] = q4
    return q


def hand(q4):
    """The pinch point (arm base frame) and how far the hand leans outward from straight down (rad)."""
    T = master.fk(six(q4))
    z = T[:3, 2]
    return np.array([*T[:3, 3], np.arctan2(z[0] * np.cos(q4[0]) + z[1] * np.sin(q4[0]), -z[2])])


def lean_at(reach):
    """The hand's lean for a pinch point this far from the base: 20 degrees close in, 60 at full stretch."""
    return np.radians(20.0) + np.radians(40.0) * float(np.clip((reach - 0.28) / 0.30, 0.0, 1.0))


def solve(p, lean, seed=None):
    """The four turning joints that put the pinch point at p (arm base frame), leaning 'lean'. The lean gives way
    to the position: a radian of it counts as 5 cm. Returns the joints and the position error (m)."""
    q = np.array([np.arctan2(p[1], p[0]), 1.0, -1.0, 1.2] if seed is None else seed, float)
    want, w = np.array([*p, lean]), np.array([1.0, 1.0, 1.0, 0.05])
    for _ in range(30):
        h = hand(q)
        e = (want - h) * w
        if np.linalg.norm(e) < 1e-4: break
        J = np.stack([(hand(q + d) - h) * w / 1e-5 for d in np.eye(4) * 1e-5], 1)
        on = np.ones(4, bool)
        for _ in range(3):                              # a joint the step would push past its limit sits the step out
            dq = np.zeros(4)
            dq[on] = np.clip(np.linalg.solve(J[:, on].T @ J[:, on] + 1e-6 * np.eye(on.sum()), J[:, on].T @ e), -0.25, 0.25)
            out = on & (((q + dq) < LIMITS[:, 0] - 1e-9) | ((q + dq) > LIMITS[:, 1] + 1e-9))
            if not out.any() or on.sum() == 1: break
            q[out] = np.clip(q + dq, LIMITS[:, 0], LIMITS[:, 1])[out]
            on &= ~out
            e = (want - hand(q)) * w
        q = np.clip(q + dq, LIMITS[:, 0], LIMITS[:, 1])
    return q, float(np.linalg.norm((want - hand(q))[:3]))


def ready_q():
    """Joint angles (6) of the waiting pose: the pinch point at READY_AT, pointing down and 20 degrees forward."""
    return six(solve(READY_AT, np.radians(20.0))[0])


def ready_row():
    """The 14 numbers of both arms waiting, jaws open."""
    row = np.zeros(14, np.float32)
    row[0:6] = row[7:13] = np.degrees(ready_q())
    row[[6, 13]] = OPEN
    return row


def covered(xy, cell=0.01):
    """Table area (m2) under the cloth: the 1 cm cells holding at least one particle (tools/spread_score.py)."""
    return len(np.unique(np.floor(xy / cell).astype(int), axis=0)) * cell * cell


class Jeans:
    """The jeans' own coordinates, and where every particle belongs when they lie spread."""

    def __init__(self, template_xyz, goal_xyz):
        t = np.asarray(template_xyz, float)
        self.u = t[:, 0] - t[:, 0].min()                                    # from the waist to the hems
        self.v = t[:, 1] - (t[:, 1].min() + t[:, 1].max()) / 2              # across
        self.uv = np.stack([self.u, self.v], 1)
        g = np.asarray(goal_xyz, float)[:, :2]
        c = (g.min(0) + g.max(0)) / 2
        long = int(np.ptp(g[:, 1]) > np.ptp(g[:, 0]))                       # the axis the jeans' length lies along
        over = g.copy(); over[:, 1 - long] = 2 * c[1 - long] - over[:, 1 - long]
        self.goals = {"as laid": g, "end for end": 2 * c - g, "other face up": over, "other face up, end for end": 2 * c - over}
        self.lie, self.goal = "as laid", g
        self.waist = self.u < 0.06
        # The rim: particles within 2 to 4 cm of the flat garment's outline, where a finger could slide under an edge
        from scipy.ndimage import binary_erosion
        ij = np.floor(self.uv / 0.02).astype(int); ij -= ij.min(0) - 4          # 2 cm cells: none empty inside
        occ = np.zeros(ij.max(0) + 5, bool); occ[ij[:, 0], ij[:, 1]] = True
        self.rim = ~binary_erosion(occ, iterations=2)[ij[:, 0], ij[:, 1]]
        self.flat_area = len(t) / 2 * 1e-4          # a 1 cm mesh on two panels: half the particles, one cell each

    def choose(self, cloth):
        """Take as the goal the spread lie the cloth is nearest now."""
        self.lie = min(self.goals, key=lambda k: np.linalg.norm(cloth[:, :2] - self.goals[k], axis=1).mean())
        self.goal = self.goals[self.lie]
        return self.lie

    def score(self, cloth):
        err = np.linalg.norm(cloth[:, :2] - self.goal, axis=1)
        return {"coverage": round(covered(cloth[:, :2]) / self.flat_area, 3), "mean_err_m": round(float(err.mean()), 3),
                "worst_err_m": round(float(np.percentile(err, 99)), 3),
                "waist_err_m": round(float(np.linalg.norm(cloth[self.waist, :2].mean(0) - self.goal[self.waist].mean(0))), 3)}


class Spreader:
    def __init__(self, jeans, first_row, table_z, bases=((0.0, 0.30, 0.0), (0.0, -0.30, 0.0)), fps=30, pace=1.0, press=0.004,
                 tol=0.04, done_coverage=0.95, done_err=0.03, max_moves=24, pins=None, state=None, keep=None, friction=False):
        """first_row: the 14 numbers the arms start at. bases: where each arm's base stands in the rig's frame, left
        then right: x, y (m) and its turn about the vertical (rad), and if given its height (m) and its tilt forward
        and to its right (rad), as twin.bases() gives them. press: how far below the top of the cloth the fingertips
        shut (the pinch point is the fingertips' end, 1 mm short of the finger meshes' tips). pins: a function
        returning the particle ids each gripper holds now (left, right), read after every grasp. state: a function
        returning the 14 numbers the arms are at now, to note how far each pinch point is from where it was sent.
        friction: the sim pins nothing (see the top of this file); pins and keep are then not used."""
        self.state, self.keep = state, None if friction else keep      # keep(side, ids): leave only these particles in a gripper's pin
        self.friction = friction
        self.j, self.table_z, self.fps, self.pace, self.press, self.tol = jeans, table_z, fps, pace, press, tol
        self.done_coverage, self.done_err, self.max_moves, self.pins = done_coverage, done_err, max_moves, pins
        rq = ready_q()
        self.arms = {}
        for name, o, b in (("left", 0, bases[0]), ("right", 7, bases[1])):
            x, y, yaw, z, pitch, roll = (*b, 0.0, 0.0, 0.0)[:6]
            base = np.array([x, y, z])
            about = lambda axis, t: np.roll(np.array([[1.0, 0.0, 0.0], [0.0, np.cos(t), -np.sin(t)], [0.0, np.sin(t), np.cos(t)]]), (axis, axis), (0, 1))
            turn = about(2, yaw) @ about(1, pitch) @ about(0, roll)          # the arm's frame in the rig's
            q = np.radians(np.asarray(first_row[o:o + 6], float))
            a = {"o": o, "base": base, "turn": turn, "q": q, "q4": rq[TURNING], "grip": float(first_row[o + 6]), "t": 0.0,
                 "p": base + turn @ READY_AT, "lean": np.radians(20.0), "segments": []}
            if np.abs(q - rq).max() > 1e-3: a["segments"] = [("joints", rq, OPEN, 1.5 / pace)]      # from wherever it starts
            self.arms[name] = a
        self.log, self.skip, self.done, self.flat, self.ik_err = [], [], False, False, 0.0
        self.wait, self.parked, self.checked = int(0.3 * fps), True, True
        self.last, self.unrest, self.best = None, 0, (np.inf, 0)     # best: the lowest mean error so far, and after which move

    # ---- reading the cloth ---------------------------------------------------------------------------------------

    @staticmethod
    def uncovered(cloth, cell=0.01, tube=0.007):
        """Per particle: no cloth lies over it. It is within a tube's thickness of the highest cloth in its 1 cm cell
        and the cells around it, so both panels of the top leg count and a leg beneath them doesn't."""
        ij = np.floor(cloth[:, :2] / cell).astype(int)
        ij -= ij.min(0) - 1
        top = np.full(ij.max(0) + 2, -np.inf)
        np.maximum.at(top, (ij[:, 0], ij[:, 1]), cloth[:, 2])
        around = np.max([np.roll(top, (dx, dy), (0, 1)) for dx in (-1, 0, 1) for dy in (-1, 0, 1)], 0)
        return cloth[:, 2] >= around[ij[:, 0], ij[:, 1]] - tube

    def one_layer(self, cloth, radius=0.02, same=0.08):
        """Per particle: a grasp here takes one layer. Every particle within the grasp's radius of it is also near it
        on the garment (FoldNet++'s manipulable test, with the sim's capture radius)."""
        from scipy.spatial import cKDTree
        d, near = cKDTree(cloth).query(cloth, k=64, distance_upper_bound=radius)
        uv = np.vstack([self.j.uv, [np.nan, np.nan]])[near]              # a missing neighbour is index n: NaN
        return ~(np.linalg.norm(uv - self.j.uv[:, None], axis=2) > same).any(1)

    def reaches(self, arm, xy):
        b = self.arms[arm]["base"]
        d = np.linalg.norm(np.asarray(xy)[..., :2] - b[:2], axis=-1)
        return (d > REACH[0]) & (d < REACH[1]) & (np.asarray(xy)[..., 1] * np.sign(b[1]) > -ACROSS)

    def within(self, arm, xy):
        """xy, pulled in to the arm's side of the rig and to its reach along the line from its base."""
        b = self.arms[arm]["base"][:2]
        xy = np.array(xy, float)
        if xy[1] * np.sign(b[1]) < -ACROSS + 0.01: xy[1] = (-ACROSS + 0.01) * np.sign(b[1])
        d = xy - b
        n = np.linalg.norm(d)
        return b + d * (np.clip(n, REACH[0] + 0.02, REACH[1] - 0.02) / max(n, 1e-6))

    # ---- choosing a move ------------------------------------------------------------------------------------------

    def plan(self, cloth):
        """Choose the next move from the cloth as it is, and queue both arms' motions. False when there is none."""
        j = self.j
        if not self.log: j.choose(cloth)
        err = np.linalg.norm(cloth[:, :2] - j.goal, axis=1)
        free = self.uncovered(cloth)
        for uv in self.skip:                                              # near a grasp that changed nothing: not again yet
            free &= np.linalg.norm(j.uv - uv, axis=1) > 0.06
        waist_off = np.linalg.norm(cloth[j.waist, :2].mean(0) - j.goal[j.waist].mean(0)) > 0.06
        worth = err * np.where(j.waist & waist_off, 3.0, 1.0)
        reach = {a: self.reaches(a, cloth) for a in self.arms}
        can = free & (err > self.tol) & (reach["left"] | reach["right"])
        if not can.any(): return False
        single = self.one_layer(cloth)
        if self.keep is not None: single = single | self.j.rim        # an edge pinch takes the top layer alone
        if (can & single).any(): can &= single
        A = int(np.nonzero(can)[0][np.argmax(worth[can])])
        best = None
        for arm, other in (("left", "right"), ("right", "left")):
            if not reach[arm][A]: continue
            to_a = self.within(arm, j.goal[A])
            left_over = np.linalg.norm(to_a - j.goal[A])
            # The partner: far from the mover on the garment, on the other arm's side of it, and within that arm's reach
            apart = np.linalg.norm(j.uv - j.uv[A], axis=1)
            side = (cloth[:, 1] - cloth[A, 1]) * (1 if other == "left" else -1) > -0.05
            ok = free & reach[other] & (apart > 0.25) & side
            if (ok & single).any(): ok &= single
            B = int(np.nonzero(ok)[0][np.argmax((apart + 0.5 * err)[ok])]) if ok.any() else None
            rank = (round(float(left_over), 2), 0 if B is not None else 1)
            if best is None or rank < best[0]: best = (rank, arm, other, to_a, B)
        _, arm, other, to_a, B = best
        entry = {"move": len(self.log) + 1, "goal": j.lie, "mover": arm, "before": j.score(cloth), "arms": {}}
        moves = {arm: (A, to_a)}
        if B is not None:
            to_b = self.within(other, j.goal[B])
            # Never further apart than the cloth between them is long
            gap, most = to_b - to_a, 0.98 * np.linalg.norm(j.uv[B] - j.uv[A])
            if np.linalg.norm(gap) > most: to_b = to_a + gap * most / np.linalg.norm(gap)
            moves[other] = (B, self.within(other, to_b))
        longest = max(np.linalg.norm(to - cloth[p, :2]) for p, to in moves.values())
        carry_s = float(np.clip(1.2 + 3.0 * longest, 1.5, 4.0)) / self.pace
        todo = {}
        for name, (p, to) in moves.items():
            stack = cloth[np.linalg.norm(cloth[:, :2] - cloth[p, :2], axis=1) < 0.015, 2]
            grasp = np.array([*cloth[p, :2], max(self.table_z + 0.004, stack.max() - self.press)])
            dist = float(np.linalg.norm(to - grasp[:2]))
            near = np.linalg.norm(cloth[:, :2] - to, axis=1) < 0.04
            lay_z = max(self.table_z + 0.006, (cloth[near, 2].max() if near.any() and dist > 0.03 else self.table_z) + 0.012)
            todo[name] = (grasp, np.array([*to, lay_z]), dist)
            self.arms[name].update(particle=p, to=to)
            entry["arms"][name] = {"particle": p, "uv": j.uv[p].round(3).tolist(), "from": grasp.round(3).tolist(),
                                   "to": [*to.round(3).tolist(), round(float(lay_z), 3)], "carry_m": round(dist, 3),
                                   "err_m": round(float(err[p]), 3), "one_layer": bool(single[p]), "rim": bool(j.rim[p]), "ik_mm": 0.0}
        # Both arms take the same time over every part, so they shut together and carry together
        travel = max(float(np.linalg.norm(g + [0, 0, 0.09] - self.arms[n]["p"])) for n, (g, _, _) in todo.items())
        reach_s = float(np.clip(0.8 + 2.4 * travel, 1.0, 2.4)) / self.pace
        for name, (grasp, lay, dist) in todo.items(): self._segments(name, grasp, lay, dist, reach_s, carry_s)
        self.log.append(entry)
        self.parked = self.checked = False
        return True

    def _segments(self, arm, grasp, lay, dist, reach_s, carry_s):
        """One arm's part of a move: over the grasp, down, shut, carry on a low arc, open, up. A segment is
        (where the pinch point goes in the rig's frame, the gripper, seconds, marks)."""
        p, seg = 1.0 / self.pace, []
        seg.append((grasp + [0, 0, 0.09], OPEN, reach_s))
        seg.append((grasp, OPEN, 0.6 * p, "follow"))
        seg.append((grasp, SHUT, 0.45 * p, "grasp"))
        rise = float(np.clip(0.35 * dist, 0.0, 0.14)) if dist > 0.03 else 0.0     # a partner already in place holds, on the table
        steps = 8
        for i in range(1, steps + 1):
            s = i / steps
            seg.append((grasp + (lay - grasp) * s + [0, 0, rise * np.sin(np.pi * s)], SHUT, carry_s / steps, "linear"))
        seg.append((lay, OPEN, 0.45 * p))
        seg.append((lay + [0, 0, 0.09], OPEN, 0.6 * p))
        self.arms[arm]["segments"], self.arms[arm]["t"] = seg, 0.0

    def _park(self):
        for a in self.arms.values():
            a["segments"], a["t"] = [(a["base"] + a["turn"] @ READY_AT, OPEN, 1.2 / self.pace)], 0.0
        self.parked = True

    def _check(self, cloth):
        """After a move: what it changed. A move that changed nothing puts its particles out of the next choices."""
        e = self.log[-1]
        e["after"] = self.j.score(cloth)
        for name, rec in e["arms"].items():
            rec["missed_m"] = round(float(np.linalg.norm(cloth[rec["particle"], :2] - self.arms[name]["to"])), 3)
        gained = e["before"]["mean_err_m"] - e["after"]["mean_err_m"]
        self.skip = self.skip[-2:] + ([] if gained > 0.004 else [self.j.uv[rec["particle"]] for rec in e["arms"].values() if rec["carry_m"] > 0.03])
        self.checked = True

    def _held(self, arm, cloth):
        """Right after a grasp: what the gripper took. Particles far from the aimed one on the garment are another layer."""
        if (self.pins is None and not self.friction) or not self.log: return
        rec, side = self.log[-1]["arms"].get(arm), 0 if arm == "left" else 1
        if rec is None: return
        a = self.arms[arm]
        at = a["p"]
        if self.state is not None:
            at = a["base"] + a["turn"] @ master.fk(np.radians(np.asarray(self.state(), float)[a["o"]:a["o"] + 6]))[:3, 3]
            rec["pinch_off_mm"] = round(float(np.linalg.norm(at - a["p"])) * 1000, 1)
            rec["pinch_up_mm"] = round(float(at[2] - self.table_z) * 1000, 1)
            rec["reach_m"] = round(float(np.linalg.norm((a["p"] - a["base"])[:2])), 2)
        ids = np.nonzero(np.linalg.norm(cloth - at, axis=1) < BETWEEN)[0] if self.friction else np.asarray(self.pins()[side], int)
        far = np.linalg.norm(self.j.uv[ids] - self.j.uv[rec["particle"]], axis=1) > 0.10
        if self.keep is not None and self.j.rim[rec["particle"]] and far.any() and not far.all():
            self.keep(side, ids[~far])
            rec["dropped"], ids, far = int(far.sum()), ids[~far], far[~far]
        rec["held"] = int(len(ids))
        rec["other_layer"] = int(far.sum())
        rec["bad"] = rec["held"] == 0 or rec["other_layer"] > rec["held"] / 2

    def _let_go(self):
        """After both have shut: a gripper with a bad grasp opens and lifts. If it is the mover, both do."""
        e = self.log[-1]
        bad = [n for n, rec in e["arms"].items() if rec.pop("bad", False)]
        self._release(bad, {n: "empty" if e["arms"][n]["held"] == 0 else "other layer" for n in bad})

    def _release(self, bad, why):
        """These grippers open where they are and lift; if the mover is one of them, both do."""
        e = self.log[-1]
        for name in (list(e["arms"]) if e["mover"] in bad else bad):
            a = self.arms[name]
            if e["arms"][name].get("let_go"): continue
            a["segments"], a["t"] = [(a["p"].copy(), OPEN, 0.3 / self.pace), (a["p"] + [0, 0, 0.09], OPEN, 0.6 / self.pace)], 0.0
            e["arms"][name]["let_go"] = why.get(name, "with the mover")

    def _slipped(self, cloth):
        """Pin off, during the carry: a gripper whose aimed particle is no longer at its pinch point has lost the cloth."""
        e = self.log[-1]
        out = {}
        for name, rec in e["arms"].items():
            a = self.arms[name]
            carrying = a["segments"] and not isinstance(a["segments"][0][0], str) and "linear" in a["segments"][0][3:]
            if not carrying or rec.get("let_go"): continue
            gap = float(np.linalg.norm(cloth[a["particle"]] - a["p"]))
            if gap > SLIP: out[name], rec["slipped_mm"] = "slipped", round(gap * 1000, 1)
        if out: self._release(list(out), out)

    # ---- stepping ---------------------------------------------------------------------------------------------------

    def step(self, cloth):
        """The next frame's 14-number command. cloth: the particles now, in the rig's frame."""
        moving = self.last is not None and np.abs(cloth - self.last).max() > 0.0015      # 4.5 cm/s at 30 fps
        self.last = cloth.copy()
        if not any(a["segments"] for a in self.arms.values()) and not self.done:
            if self.wait > 0:
                self.wait -= 1
            elif moving and self.unrest < 2 * self.fps:
                self.unrest += 1
            else:
                self.unrest = 0
                if not self.checked: self._check(cloth)
                if not self.log: self.j.choose(cloth)                # jeans that start spread are flat with no move
                s = self.j.score(cloth)
                self.flat = s["coverage"] >= self.done_coverage and s["mean_err_m"] <= self.done_err
                if s["mean_err_m"] < self.best[0] - 0.003: self.best = (s["mean_err_m"], len(self.log))
                stuck = len(self.log) - self.best[1] >= 6            # six moves with nothing gained: give up
                if self.flat or stuck or len(self.log) >= self.max_moves or not self.plan(cloth):
                    if self.parked: self.done = True
                    else: self._park()
                self.wait = int(0.5 * self.fps)
        if self.friction and self.log and not self.parked: self._slipped(cloth)
        row, worst, shut = np.zeros(14, np.float32), 0.0, False
        for name, a in self.arms.items():
            if a["segments"]:
                seg = a["segments"][0]
                joints = isinstance(seg[0], str)
                target, grip, dur, kind = (seg[1], seg[2], seg[3], ()) if joints else (seg[0], seg[1], seg[2], seg[3:])
                if a["t"] == 0.0: a["from"], a["from_grip"] = (a["q"].copy() if joints else a["p"].copy()), a["grip"]
                if "follow" in kind:                     # down onto the particle where it is now
                    c = cloth[a["particle"]]
                    stack = cloth[np.linalg.norm(cloth[:, :2] - c[:2], axis=1) < 0.015, 2]
                    target = np.array([*self.within(name, c[:2]), max(self.table_z + 0.004, stack.max() - self.press)])
                a["t"] += 1.0 / self.fps
                s = min(a["t"] / dur, 1.0)
                w = s if "linear" in kind else minjerk(s)
                a["grip"] = a["from_grip"] + (grip - a["from_grip"]) * min(s * 2.5, 1.0)
                if joints:
                    a["q"] = a["from"] * (1 - w) + target * w
                else:
                    a["p"] = a["from"] * (1 - w) + np.asarray(target, float) * w
                    local = a["turn"].T @ (a["p"] - a["base"])
                    a["q4"], e = solve(local, lean_at(np.hypot(local[0], local[1])), a["q4"])
                    a["q"] = six(a["q4"])
                    worst = max(worst, e)
                    rec = self.log[-1]["arms"].get(name) if self.log and not self.parked else None
                    if rec: rec["ik_mm"] = max(rec["ik_mm"], round(e * 1000, 1))
                if s >= 1.0:
                    a["segments"].pop(0); a["t"] = 0.0
                    if "follow" in kind: a["segments"][0] = (a["p"].copy(), *a["segments"][0][1:])     # shut where it got to
                    if "grasp" in kind: self._held(name, cloth); shut = True
            row[a["o"]:a["o"] + 6] = np.degrees(a["q"])
            row[a["o"] + 6] = a["grip"]
        if shut and (self.pins is not None or self.friction): self._let_go()
        self.ik_err = worst
        return row
