"""A pair of jeans for ClothDojo, whose garment library is T-shirts only: the mesh and its flat template.

Two flat panels, front and back, cut from one outline and joined along the outseams, the inseams and the crotch. The
waist and the two hems stay open. The legs part at the crotch (SLIT below). Written in the contract ClothDojo's converter produces (clothdojo.sim.cloth
load_garment_mesh): a triangle mesh at /root/Mesh in centimetres with face-varying st, the flat pattern each triangle
is cut from. The template is the garment lying flat, as ClothDojo's rgb-fold templates are, for twin.py's place_shirt.

Runs on the VM in ClothDojo's venv, from ClothDojo's repo root:
  .venv/bin/python ~/piper-clothdojo/sim/jeans.py [--id stch_jeans] [--length 100 --waist 40 --hip 48 --rise 27 --hem 18]
Sizes are centimetres across the jeans lying flat. The defaults are an adult pair, judged from the rig's cameras.
"""
import argparse
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--id", default="stch_jeans")
ap.add_argument("--assets", default="benchmark/assets")
ap.add_argument("--length", type=float, default=100.0)
ap.add_argument("--waist", type=float, default=40.0)
ap.add_argument("--hip", type=float, default=48.0)
ap.add_argument("--rise", type=float, default=27.0)
ap.add_argument("--hem", type=float, default=18.0)
ap.add_argument("--gap", type=float, default=6.0, help="between the two hems' inner edges")
ap.add_argument("--cell", type=float, default=1.0, help="mesh spacing")
ap.add_argument("--no-rips", action="store_true", help="leave out the two knee rips cut in the front panel")
ap.add_argument("--wash", type=float, nargs=3, default=(40, 42, 47), help="the denim's colour, RGB 0 to 255 (charcoal)")
ap.add_argument("--stitch", type=float, nargs=3, default=(120, 112, 98), help="the thread's colour, RGB 0 to 255")
ap.add_argument("--px", type=int, default=16, help="the picture's pixels per centimetre")
ap.add_argument("--paint-seed", type=int, default=7, help="the yarn noise and the rips' threads")
a = ap.parse_args()
if a.length > 128.0 or 1.5 * a.hip + 20.0 > 96.0:   # the picture's sheet (SHEET, SHIFT below): the back panel lies a.hip + 20 cm beside the front one
    raise SystemExit(f"{a.id}: {a.length:.0f} x {a.hip:.0f} cm does not fit the 128 cm pattern sheet (hip up to 50.6 cm)")

# The outline: x from the waist (0) to the hems (length), y across, symmetric about y = 0.
def inside(x, y):
    y = abs(y)
    if x < 0 or x > a.length: return False
    if x <= a.rise:
        return y <= a.waist / 2 + (a.hip - a.waist) / 2 * (x / a.rise)
    t = (x - a.rise) / (a.length - a.rise)                       # 0 at the crotch, 1 at the hem
    outer = a.hip / 2 + (a.gap / 2 + a.hem - a.hip / 2) * t
    inner = a.gap / 2 * t
    return inner <= y <= outer


c = a.cell
nx, ny = int(round(a.length / c)), int(round(a.hip / c)) + 4
ys = (np.arange(ny + 1) - ny / 2) * c
cells = np.array([[inside((i + 0.5) * c, ys[j] + 0.5 * c) for j in range(ny)] for i in range(nx)])

# The knee rips: holes in the front panel only, one on each leg, as on the rig's jeans. (x from, x to, y from, y to)
leg = a.hip / 4 + 1
k = a.length / 104.0            # the rips sit at the knees: these places are a 104 cm pair's
RIPS = [] if a.no_rips else [(41.0 * k, 47.0 * k, leg - 4.5, leg + 3.5), (55.0 * k, 60.0 * k, -leg - 4.0, -leg + 4.0)]


def ripped(x, y):
    return any(x0 <= x < x1 and y0 <= y < y1 for x0, x1, y0, y1 in RIPS)


front = np.array([[cells[i, j] and not ripped((i + 0.5) * c, ys[j] + 0.5 * c) for j in range(ny)] for i in range(nx)])
panel = (front, cells)          # the cells of each layer: front, back

# The legs part at the crotch. The gap between them opens from nothing, so for its first centimetres it is narrower
# than a cell, and both legs' innermost cells lie against the middle line and would share its nodes: one sheet, with
# the legs joined well below the crotch (19 cm on the rig's pair, until 2026-12-11). So below the crotch each node
# on the middle line is two vertices, one for each leg, and the line between them is the two inseams. With an odd
# number of cells across, a cell straddles the middle line and inside() already leaves it out below the crotch.
LEGS = next(i for i in range(nx) if (i + 0.5) * c > a.rise)     # the first row of cells below the crotch
MID = ny // 2 if ny % 2 == 0 else None                           # the middle line's column of nodes, if it has one
SLIT = 0.3                                                       # cm: each leg's inseam starts this far off the middle line


def leg_of(cell, node):
    """Which leg's copy of a node a cell uses: 1 or -1 on the slit, 0 for any other node."""
    return (1 if cell[1] >= MID else -1) if MID is not None and node[1] == MID and node[0] > LEGS else 0


# A node on a seam is one vertex for both panels; any other node is one vertex per panel. A boundary edge is a seam
# unless it lies on the waist (x = 0) or on the hems (x = length).
seam = np.zeros((nx + 1, ny + 1), bool)
for i in range(nx):
    for j in range(ny):
        if not cells[i, j]: continue
        for (di, dj), nodes in (((0, -1), ((i, j), (i + 1, j))), ((0, 1), ((i, j + 1), (i + 1, j + 1))),
                                ((-1, 0), ((i, j), (i, j + 1))), ((1, 0), ((i + 1, j), (i + 1, j + 1)))):
            ii, jj = i + di, j + dj
            outside = not (0 <= ii < nx and 0 <= jj < ny) or not cells[ii, jj]
            other_leg = MID is not None and i >= LEGS and di == 0 and (j, jj) in ((MID, MID - 1), (MID - 1, MID))
            if (outside or other_leg) and not (di == -1 and i == 0) and not (di == 1 and i == nx - 1):
                for n in nodes: seam[n] = True


def key(layer, cell, node):
    """The vertex a cell's corner is: a seam node is one vertex for both panels, and a node on the slit one a leg."""
    return (0 if seam[node] else layer, *node, leg_of(cell, node))


QUAD = ((0, 0), (1, 0), (1, 1), (0, 1))
need = {key(layer, (i, j), (i + di, j + dj)) for layer in (0, 1) for i in range(nx) for j in range(ny) if panel[layer][i, j] for di, dj in QUAD}
index, points = {}, []          # key -> vertex
HALF = 0.3          # cm: each panel this far from the middle plane
for k in sorted(need, key=lambda k: (k[0], k[1], k[2], -k[3])):
    layer, i, j, leg_side = k
    index[k] = len(points)
    points.append((i * c - a.length / 2, ys[j] + leg_side * SLIT, 0.0 if seam[i, j] else (HALF, -HALF)[layer]))

faces, st = [], []
for layer in (0, 1):
    off = 0.0 if layer == 0 else a.hip + 20.0                    # the back panel's place on the pattern sheet
    for i in range(nx):
        for j in range(ny):
            if not panel[layer][i, j]: continue
            quad = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
            tris = [(quad[0], quad[1], quad[2]), (quad[0], quad[2], quad[3])] if (i + j) % 2 == 0 else \
                   [(quad[0], quad[1], quad[3]), (quad[1], quad[2], quad[3])]
            for tri in tris:
                if layer == 1: tri = tri[::-1]
                faces.append([index[key(layer, (i, j), n)] for n in tri])
                # The back panel's triangles wind the other way in space, so its pattern is mirrored to keep each
                # triangle's area positive on the sheet (a negative one gets no mass: the panel hung in the air).
                st.extend([(n[0] * c, off + (ys[n[1]] if layer == 0 else -ys[n[1]])) for n in tri])

points = np.asarray(points, np.float32)
faces = np.asarray(faces, np.int32)
st = np.asarray(st, np.float32)
print(f"{a.id}: {len(points)} particles, {len(faces)} triangles, {int(seam.sum())} seam nodes, "
      f"{a.length:.0f} x {a.hip:.0f} cm, legs part {LEGS * c:.0f} cm below the waist")

from pxr import Gf, Sdf, Usd, UsdGeom, Vt   # noqa: E402

assets = Path(a.assets).resolve()
out = assets / "garments/converted" / a.id
out.mkdir(parents=True, exist_ok=True)
stage = Usd.Stage.CreateNew(str(out / f"{a.id}.usdc"))
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 0.01)
root = UsdGeom.Xform.Define(stage, "/root")
stage.SetDefaultPrim(root.GetPrim())
mesh = UsdGeom.Mesh.Define(stage, "/root/Mesh")
mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(faces)))
mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(faces.reshape(-1).tolist()))
mesh.CreateDoubleSidedAttr(True)
mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*points.min(0).tolist()), Gf.Vec3f(*points.max(0).tolist())]))
pv = UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
pv.Set(Vt.Vec2fArray.FromNumpy(st))
stage.GetRootLayer().Save()

# The flat template, in metres, at the height ClothDojo's own templates lie at (twin.py's place_shirt expects 0.80).
q = np.stack([points[:, 0] / 100 + 0.65, points[:, 1] / 100, 0.80 + 0.004 + points[:, 2] / 100], 1).astype(np.float32)
templates = assets.parent / "conditions/rgb-fold/templates"
np.savez(templates / f"{a.id}.npz", particle_q=q)
print("wrote", out / f"{a.id}.usdc", "and", templates / f"{a.id}.npz")


# ---- the look: one picture of both panels, which twin.py's material lays over the pattern coordinates ------------
# Pattern centimetres (u along the length, v across; the back panel at v = off - y) to the picture: SHEET cm square,
# v shifted up by SHIFT so the front panel's negative half is inside it.
import cv2   # noqa: E402

SHEET, SHIFT, PX = 128.0, 32.0, a.px       # cm, cm, pixels per cm
N = int(SHEET * PX)
rng = np.random.default_rng(a.paint_seed)
WASH = np.asarray(a.wash, np.float32)
img = np.full((N, N, 3), WASH, np.float32)                              # the denim, RGB
tone = lambda factor: tuple(float(v) for v in np.clip(WASH * factor, 0, 255))   # the wash, darker or lighter
rows, cols = np.mgrid[0:N, 0:N]
img += (3.5 * np.sin((rows + cols) * 2 * np.pi / (7.0 * PX / 16)))[..., None]   # the twill's diagonal
img += rng.normal(0, 5.0, (N, N, 1)).astype(np.float32)                 # yarn
OFF = a.hip + 20.0


def px(u, v):
    """Pattern cm to a pixel (column, row). The picture's first row is the top, v = SHEET."""
    return int(round(u * PX)), int(round((SHEET - (v + SHIFT)) * PX))


def at(layer, x, y):
    return px(x, y if layer == 0 else OFF - y)


def line(layer, pts, colour, width=2):
    cv2.polylines(img, [np.array([at(layer, x, y) for x, y in pts], np.int32)], False, colour, width, cv2.LINE_AA)


def box(layer, x0, x1, y0, y1, colour):
    (c0, r0), (c1, r1) = at(layer, x0, y0), at(layer, x1, y1)
    cv2.rectangle(img, (min(c0, c1), min(r0, r1)), (max(c0, c1), max(r0, r1)), colour, -1)


STITCH, DARK, half_w = tuple(a.stitch), tone(0.75), a.waist / 2
for layer in (0, 1):
    box(layer, 0, 4.0, -a.hip / 2, a.hip / 2, DARK)                                     # the waistband
    for x in (0.5, 3.6): line(layer, [(x, -a.hip / 2), (x, a.hip / 2)], STITCH)
    for x in (a.length - 2.0, a.length - 0.6): line(layer, [(x, -a.hip / 2 - 4), (x, a.hip / 2 + 4)], STITCH)   # the hems
    loops = (-half_w * 0.62, half_w * 0.62) if layer == 0 else (-half_w * 0.75, 0.0, half_w * 0.75)
    for y in loops:                                                                      # belt loops
        box(layer, -0.2, 5.2, y - 0.7, y + 0.7, tone(1.3))
        for x in (0.3, 4.7): line(layer, [(x, y - 0.6), (x, y + 0.6)], STITCH, 3)
    for side in (1, -1):                                                                 # the leg's worn middle
        for x in np.arange(8, a.length - 6, 0.5):
            t = (x - a.rise) / (a.length - a.rise)
            mid = side * (a.hip / 4 if x < a.rise else (a.hip / 4) * (1 - t) + (a.gap / 2 + a.hem / 2) * t)
            c, r = at(layer, x, mid)
            cv2.circle(img, (c, r), int(3.2 * PX), tone(1.15), -1)
img = cv2.GaussianBlur(img, (0, 0), 1.2 * PX / 16)
img += rng.normal(0, 4.0, (N, N, 1)).astype(np.float32)
# Front: the button, the fly, the two pocket openings
line(0, [(4.0, 1.6), (15.0, 1.6), (17.5, 0.6), (18.5, 0.0)], STITCH)
line(0, [(4.0, 0.0), (a.rise, 0.0)], DARK, 3)
for side in (1, -1):
    line(0, [(4.0, side * half_w * 0.45), (7.0, side * half_w * 0.62), (11.0, side * half_w * 0.85), (13.0, side * (a.hip / 2 - 0.5))], STITCH)
c, r = at(0, 2.0, 0.0)
cv2.circle(img, (c, r), int(0.95 * PX), (120, 96, 62), -1, cv2.LINE_AA); cv2.circle(img, (c, r), int(0.95 * PX), (60, 48, 34), 2, cv2.LINE_AA)
cv2.circle(img, (c - 3, r - 3), int(0.35 * PX), (190, 165, 120), -1, cv2.LINE_AA)
# Back: two patch pockets, the yoke, the leather label on the waistband
for side in (1, -1):
    ys_ = [side * v for v in (4.0, 17.0, 17.0, 10.5, 4.0, 4.0)]
    line(1, list(zip((9.0, 9.0, 21.0, 24.0, 21.0, 9.0), ys_)), STITCH)
line(1, [(7.5, -a.hip / 2), (9.0, 0.0), (7.5, a.hip / 2)], STITCH)
box(1, 0.3, 4.6, -half_w * 0.62, -half_w * 0.62 + 6.5, (176, 108, 52))
# The rips: loose white weft threads across each hole and a little past it
for x0, x1, y0, y1 in RIPS:
    for _ in range(260):
        x = rng.uniform(x0 - 0.8, x1 + 0.8); ya = rng.uniform(y0 - 1.5, y0 + 1.0); yb = rng.uniform(y1 - 1.0, y1 + 1.5)
        shade = rng.uniform(150, 215)
        line(0, [(x, ya), (x + rng.normal(0, 0.25), (ya + yb) / 2), (x + rng.normal(0, 0.3), yb)], (shade, shade, shade * 0.98), 1)
cv2.imwrite(str(out / f"{a.id}.png"), cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
print("wrote", out / f"{a.id}.png", f"(material: st x {1 / SHEET:.6f}, v + {SHIFT / SHEET:.4f})")
