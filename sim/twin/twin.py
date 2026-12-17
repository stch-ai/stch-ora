"""The Piper shirt-fold rig's twin in ClothDojo: Newton physics, Isaac Sim RGB cameras placed where the rig's are.

Runs on the VM in ClothDojo's venv, from ClothDojo's repo root (l4/run.sh does that):

  twin.py look    --out DIR                      one frame of each camera at the start pose
  twin.py replay  --out DIR --episode 7          drive the sim arms with a teleop episode's recorded actions
  twin.py policy  --out DIR --seconds 60         closed loop with the pi0.5 server (l4/policy.sh start) on localhost:8801
  twin.py script  --out DIR --episode 20         the scripted master (master.py): a teleop demo warped onto the sim's cloth
  twin.py ideal   --out DIR                      the fold plan laid out exactly and left to settle: the rubric's ceiling
  twin.py fold    --out DIR --shirt-xy 0.35 0 --yaw 5   the key-point master (folder.py), scored by garment.py's rubric
  twin.py ghost   --out DIR                      the five folds with no arms (ghost.py): held patches of cloth follow the
                                                 folder's arcs; judged by the fold check (rl/reward.py) into check.json
  twin.py ghost   --out DIR --solver vbd         the same on Newton's VBD cloth solver in place of Style3D (vbd_cloth.py)
  twin.py rerender --out DIR --source RUN        draw a traced run's cameras again, every frame, with no physics, in
                                                 the run's own rig and draws (its meta.json); --passes 1 is faster
  twin.py rerender --out DIR --source RUN [RUN ...] --every 150   stills instead: every 150th frame and the last
  twin.py rerender --out DIR --source RUN [RUN ...] --every 3 --film   a light film of each run: <run>.mp4 at 10 frames a second
  twin.py spread  --out DIR --rig rig_jeans.json --crumple 1   the scripted spreader (spreader.py) on the jeans

--save-trace on any stepping mode saves trace.npz (Trace): what scoring, re-rendering and restarting a run need. --sparse on
policy draws the cameras only when the policy looks, which is several times faster; rerender draws the rest later.

Everything measured about the rig is in rig.json beside this file. The policy sees what it saw on the rig: three
640x480 RGB frames (cam_high, cam_left_wrist, cam_right_wrist) and 14 numbers (per arm 6 joints in degrees and the
gripper value), and answers with a 50-step chunk at 30 fps.
"""
import argparse
import hashlib
import http.client
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# --fb-contact: FabricBench's cloth-on-finger contact, from a patched Newton kept outside this repo (FB_NEWTON). Its
# switches are read when Newton is imported, so they are set here, before anything imports it.
FB_CONTACT = "--fb-contact" in sys.argv
if FB_CONTACT:
    FB = Path(os.environ.get("FB_NEWTON", "~/fbport")).expanduser()
    sys.path.insert(0, str(FB / "newton_patched"))
    os.environ.setdefault("WARP_CACHE_PATH", str(FB / "warp_cache"))   # its kernels take 20 minutes to compile the first time
    os.environ.update({"R13F_SDF_FRICTION": "1", "R16_SDF_EXACT": "1", "T15_SDF_GRIDEXACT": "1",
                       "T15_SDF_GX_VOXEL": "0.00025", "T41_TRI_SDF_PROJECTION": "1", "T42_TRI_DEEP_ONLY_MM": "0.5",
                       "T52_TRI_SDF_EDGE_SEEDS": "14", "T59_SEED_CVALID_FIX": "1", "T59_SEED_PASS": "1",
                       "T14_SDF_BAKE_CACHE": str(FB / "sdf_cache/t14"), "T15_SDF_GX_CACHE": str(FB / "sdf_cache/t15")})

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
# --rig picks another rig file beside this one (rig_jeans.json: the jeans-spreading station of 2026-12-05). It is read
# before the arguments are parsed, because the constants below come from it.
RIG_FILE = next((sys.argv[i + 1] for i, v in enumerate(sys.argv[:-1]) if v == "--rig"), "rig.json")
RIG = json.loads((HERE / RIG_FILE).read_text())
ORIGIN = np.array(RIG["sim_origin"])
CAMS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
W, H = 640, 480
FINGER_OPEN_M = 0.04           # ClothDojo's Piper: each finger 0 (shut) .. 0.04 m (open)
ARM_COORDS = [0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13]
CLOTH = {k: tuple(v) if isinstance(v, list) else v for k, v in (RIG.get("cloth") or {}).get("spec", {}).items()}   # overrides of ClothDojo's cloth numbers (--cloth adds more)
SUBSTEPS = 10                  # physics steps per 1/30 s frame (--substeps; ClothDojo's CUDA graph needs an even number)
WRIST_TURN_DEG = -90.0         # URDF link6 -> ClothDojo link6, about the gripper's axis (--wrist-turn tries others)
FINGER_EFFORT = None            # --finger-effort: the most force a gripper motor may apply (N); ClothDojo's is 30, FabricBench's 6
FINGER_MU = None                # --finger-mu: cloth-on-finger friction (ClothDojo's is 0.6, FabricBench's 1.1); the table keeps its own
TWO_WAY = False                 # --two-way: cloth contact pushes back on the arms' bodies (ClothDojo's reaction, off in its shirt scene)
DROP_BOX = ((0.0, -0.72), (0.90, 0.72))    # hang_drop: where a heap may lie, rig frame, metres (x from the bases outwards)
DROP_TOP_M = 0.20                          # hang_drop: and how tall it may stand
DROP_OUT_M = 0.11                          # hang_drop: the jeans are let go this far beyond their spread place, clear of the bases
NO_PIN = False                 # --no-pin: nothing is pinned to a closing gripper; contact and friction hold the cloth
VARY = {}                      # this run's draws (--vary <seed>, draw_variation); empty: the rig as measured
STATION = "robots/piper"       # ClothDojo's Piper station, in its assets folder
STATION_HALF_M = 0.30          # how far each arm's base stands from the rig's centre line in that station's files
STATION_COPIES = []            # station() copies that only this run uses, removed as it ends (the run leaves through os._exit)
OWN_STATION = False            # a rerender: its station copy is this process's alone, since several can draw one run at once
JEANS_LIBRARY = "stch_jeans_lib_"   # sim/jeans_library.py's pairs, in the assets' garments/converted


# ---- one episode's variation ---------------------------------------------------------------------------------------

def draw_variation(seed):
    """What one episode varies, drawn from its seed, so that a policy trained on many of them does not learn one
    exact rig. The ranges are FoldNet++'s (arXiv 2609.12433, appendix B) where it gives one:
      cameras   lens +-16 px on its 320 px images (ours are 640 px wide, so 32), pose within 2 cm and 0.1 rad
      table     within 3 cm (ours runs past every view, so only its height shows)
      cloth     stretch, bending, table friction and self-friction each x 0.8 to 1.2
      arms      the start pose (theirs: the hand within 5 cm and 0.1 rad; ours: each joint +-3 degrees)
      bases     each arm's base within 2 cm along and across the table and 0.02 rad about the vertical (theirs: the
                same numbers, at evaluation), about the rig file's spacing (the jeans station: 0.57 m by tape).
                Ours as well: each base up or down within 1 cm, and tipped within 1.5 degrees forward and sideways. The
                real followers read the table 6 mm apart and each tilts about half a degree with reach
                (rig_jeans.json table_z_m, 2026-12-11), which one table height for both arms never shows
      table     its top's place within 3 cm and turn within 0.03 rad, as the paper's table. Ours runs past every view,
                so the draw moves the top's picture, and also turns it by a quarter turn or none (ours)
      garment   the paper has 1,000 T-shirts, each x 0.9 to 1.1; ours is one of sim/jeans_library.py's pairs, which
                differ in size by the same factor, and in cut and wash
      tops      for three episodes in four a table top in place of the rig's white one (table_material: which one,
                as a share of the list): ClothDojo's 17 and then sim/looks.json's Poly Haven ones. The paper swaps
                268 of Poly Haven's
      room      an indoor environment map (sim/looks.json; the paper has 976, 214 of them Poly Haven's) lights the
                scene from any side, at 0.6 to 1.5 of its brightness. The one lamp ClothDojo's scene has shines at
                0 to 1 of its strength, from any side (ours: the paper has no lamp). These are the only factors
                on the dome and the lamp: the look's "light" is still drawn, and no longer multiplied into them
    The heap's place, the jeans' shade and the lights' strength are ours. The paper drops its garment from a random
    point; our heaps are pleated by hand (crumple)."""
    r = np.random.default_rng([217, seed])
    u = lambda half, n=None: np.round(r.uniform(-half, half, n), 5).tolist()
    ball = lambda radius: (lambda v: np.round(v / np.linalg.norm(v) * r.uniform(0, radius), 5).tolist())(r.normal(size=3))
    f = lambda low=0.8, high=1.2: round(float(r.uniform(low, high)), 4)
    share = lambda: round(float(r.uniform(0, 1)), 4)          # which one of a list, as a share of its length
    d = {"seed": seed,
            "cameras": {c: {"focal_px": u(32), "centre_px": u(32, 2), "shift_m": ball(0.02), "turn_rad": ball(0.1)} for c in CAMS},
            "table_dz_m": u(0.03),
            "cloth": {"stretch": f(), "bend": f(), "table_friction": f(), "self_friction": f()},
            "arms_deg": u(3.0, 12),
            "heap_shift_m": u(0.03, 2),
            "look": {"jeans": f(0.6, 1.6), "jeans_tint": [f(0.9, 1.1) for _ in range(3)], "table": f(0.75, 1.1),
                     "table_tint": [f(0.95, 1.05) for _ in range(3)], "table_roughness": f(0.08, 0.45), "light": f(0.6, 1.5),
                     "table_material": None if r.uniform() < 0.25 else round(float(r.uniform(0, 1)), 4)},
            "bases": {side: {"shift_m": u(0.02, 2), "turn_rad": u(0.02)} for side in ("left", "right")},
            # Added 2026-12-10, after the draws above, so that a seed's earlier draws are what they were
            "garment": share(),
            "table": {"shift_m": u(0.03, 2), "turn_rad": u(0.03), "quarter_turns": int(r.integers(4))},
            "room": {"map": share(), "turn_rad": round(float(r.uniform(0, 2 * math.pi)), 4), "gain": f(0.6, 1.5),
                     "key": f(0.0, 1.0), "key_turn_rad": round(float(r.uniform(0, 2 * math.pi)), 4)}}
    # Added 2026-12-11, after every draw above: tilt_rad is forward (plus: the hand gets lower with reach), then to the arm's right
    for side in ("left", "right"): d["bases"][side].update(lift_m=u(0.01), tilt_rad=u(0.026, 2))
    return d


def nudged(matrix, shift_m, turn_rad):
    """A camera's pose moved by shift_m in its parent's frame and turned about itself by the rotation vector turn_rad."""
    t = np.asarray(turn_rad, float)
    angle = float(np.linalg.norm(t))
    k = t / angle if angle else np.array([1.0, 0.0, 0.0])
    cross = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    m = np.array(matrix, float)
    m[:3, :3] = m[:3, :3] @ (np.eye(3) + math.sin(angle) * cross + (1 - math.cos(angle)) * cross @ cross)
    m[:3, 3] += shift_m
    return m


# ---- the rig's numbers in ClothDojo's terms --------------------------------------------------------------------

def cloth_numbers(items):
    """--cloth's name=value items as ClothDojo takes them: a whole number for the ones it counts with
    (style3d_iterations=16), numbers with commas between as a tuple (bend_stiffness_uv=1e-5,5e-6,2e-6), else a float.
    A dict is taken as already parsed (a tasks file read back from JSON), with its lists made tuples."""
    if isinstance(items, dict):
        return {k: tuple(v) if isinstance(v, list) else v for k, v in items.items()}
    return {k: tuple(map(float, v.split(","))) if "," in v else int(v) if v.isdigit() else float(v)
            for k, v in (item.split("=", 1) for item in items)}


def opening(value):
    """Dataset gripper value -> jaw opening 0 (shut) .. 1 (open). Datasets since 2026-12-01 record 0 open, 1 shut
    (rig file: gripper.one_is_shut); older ones 0 shut and about open_value open."""
    v = np.asarray(value, float) / RIG["gripper"]["open_value"]
    return np.clip(1.0 - v if RIG["gripper"].get("one_is_shut") else v, 0.0, 1.0)


def to_sim(row14):
    """A dataset state/action row (deg, gripper value) -> 12 arm joints (rad), 2 jaw openings."""
    r = np.asarray(row14, float)
    return np.radians(np.concatenate([r[0:6], r[7:13]])), opening(r[[6, 13]])


def to_row(arm_q, opening2):
    """Sim arm joints (rad) and jaw openings -> the dataset's 14 numbers."""
    d = np.degrees(arm_q)
    g = np.asarray(opening2, float)
    g = (1.0 - g if RIG["gripper"].get("one_is_shut") else g) * RIG["gripper"]["open_value"]
    return np.concatenate([d[:6], g[:1], d[6:], g[1:]]).astype(np.float32)


def look_matrix(position, look, up):
    """A camera's pose as ClothDojo's parent_from_camera (USD axes: x right, y up, looking along -z)."""
    f = np.asarray(look, float); f /= np.linalg.norm(f)
    r = np.cross(f, up); r /= np.linalg.norm(r)
    u = np.cross(r, f)
    m = np.eye(4); m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = r, u, -f, position
    return m


def head_camera_matrix():
    """The solved head camera (tools/calib_head.py's convention) in ClothDojo's world."""
    c = RIG["head_camera"]
    yaw, pitch, roll = c["yaw_pitch_roll_rad"]
    cz, sz, cy, sy, cx, sx = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch), math.cos(roll), math.sin(roll)
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]); ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    base = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)
    cam_to_rig = (base @ (rz @ ry @ rx).T).T              # columns: the camera's x (right), y (down), z (forward)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2] = cam_to_rig[:, 0], -cam_to_rig[:, 1], -cam_to_rig[:, 2]
    m[:3, 3] = np.array(c["position_m"]) + ORIGIN
    return m


def camera_specs():
    """Our three cameras as ClothDojo CameraSpecs. Their names differ from the station's own cameras on purpose:
    ClothDojo keeps the authored pose of any camera whose name it finds in the robot's USD."""
    from clothdojo.rendering import CameraSpec

    def spec(name, parent, matrix, focal_px):
        v = VARY.get("cameras", {}).get("cam_" + name[4:])
        if v: matrix, focal_px = nudged(matrix, v["shift_m"], v["turn_rad"]), focal_px + v["focal_px"]
        # ClothDojo's Isaac path widens a 4:3 camera (it reads the horizontal aperture as the vertical one), so hand
        # it the aperture that comes out right after that.
        aperture = 20.955                      # Kit's default sensor width; the lens is set by the focal length
        return CameraSpec(name=name, parent_body=parent, parent_from_camera=tuple(map(tuple, matrix)),
                          focal_length=aperture * focal_px / W, horizontal_aperture=aperture * H / W,
                          vertical_aperture=aperture * H / W * H / W, near_clip=0.01)

    w = RIG["wrist_camera"]
    # rig.json's wrist cameras are in the official URDF's link6 frame (piper_description). ClothDojo's link6 (from
    # agx_arm_urdf) is that frame turned +90 degrees about its z, the gripper's axis.
    a = math.radians(WRIST_TURN_DEG)
    turn = np.array([[math.cos(a), -math.sin(a), 0, 0], [math.sin(a), math.cos(a), 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    wrist = {s: turn @ look_matrix(w[s]["position_m"], w[s]["look_dir"], w[s]["up_dir"]) for s in ("left", "right")}
    return (spec("rig_high", None, head_camera_matrix(), RIG["head_camera"]["focal_px"]),
            spec("rig_left_wrist", "left/" + w["parent"], wrist["left"], w["left"]["focal_px"]),
            spec("rig_right_wrist", "right/" + w["parent"], wrist["right"], w["right"]["focal_px"]))


# ---- physics -------------------------------------------------------------------------------------------------------

def bases():
    """Where each arm's base stands in the rig's frame, left then right: x, y (m), its turn about the vertical (rad),
    its height (m), and its tilt forward and to its right (rad). They are base_spacing_m.sim apart (rig file), each
    moved by this run's draw."""
    half, v = RIG["base_spacing_m"]["sim"] / 2, VARY.get("bases")
    return [(v[n]["shift_m"][0], s * half + v[n]["shift_m"][1], v[n]["turn_rad"], v[n].get("lift_m", 0.0), *v[n].get("tilt_rad", (0.0, 0.0))) if v
            else (0.0, s * half, 0.0, 0.0, 0.0, 0.0) for n, s in (("left", 1), ("right", -1))]


def base_quat(yaw, pitch, roll):
    """A base's turn as a quaternion (w, x, y, z): about the vertical, then forward about its own y, then about its own x."""
    q = np.array([1.0, 0.0, 0.0, 0.0])
    for angle, axis in ((yaw, 3), (pitch, 2), (roll, 1)):
        w, v = math.cos(angle / 2), np.eye(4)[axis][1:] * math.sin(angle / 2)
        q = np.array([q[0] * w - q[1:] @ v, *(q[0] * v + w * q[1:] + np.cross(q[1:], v))])
    return q


def station(assets):
    """ClothDojo's assets folder, or a copy of it in the temp folder whose Piper station has the arms' bases where
    bases() puts them. ClothDojo reads the physics and the pictures from the same station files, and they give each
    base's place four times: the arm's first body and its clamp, each as a body and as the joint that fixes it to
    the world. The copy rewrites those eight places as text, and build() checks where the bases came out."""
    want = bases()
    if np.allclose(want, [(0, STATION_HALF_M, 0, 0, 0, 0), (0, -STATION_HALF_M, 0, 0, 0, 0)]): return assets
    files = ("payloads/base.usda", "payloads/Physics/physics.usda")
    key = [RIG["sim_origin"], want, str(assets.resolve()), *[hashlib.sha1((assets / STATION / f).read_bytes()).hexdigest() for f in files],
           os.getpid() if OWN_STATION else None]
    root = Path(tempfile.gettempdir()) / "piper-station" / hashlib.sha1(json.dumps(key).encode()).hexdigest()[:12]
    if VARY.get("bases"): STATION_COPIES.append(root)   # a seed's own bases: no other run shares the copy, so main() removes it
    if root.exists(): return root

    def copy(src, dst):   # the text layers are copied, to be rewritten; the meshes (10 MB) are linked
        if not str(src).endswith(".usda"):
            try: return os.link(src, dst)
            except OSError: pass
        shutil.copy2(src, dst)

    tmp = Path(tempfile.mkdtemp(prefix="piper-station-"))
    shutil.copytree(assets / STATION, tmp / STATION, copy_function=copy)
    (tmp / "garments").symlink_to(assets / "garments")
    for (x, y, yaw, z, pitch, roll), side in zip(want, (1, -1)):
        old = re.escape("(%g, %g, %g)" % (ORIGIN[0], side * STATION_HALF_M, ORIGIN[2]))
        at, turn = "(%.6f, %.6f, %.6f)" % (ORIGIN[0] + x, y, ORIGIN[2] + z), "(%.8f, %.8f, %.8f, %.8f)" % tuple(base_quat(yaw, pitch, roll))
        for file, pattern, new in (
                ("payloads/base.usda", r"(xformOp:orient = )\(1, 0, 0, 0\)(\s+float3 xformOp:scale = \(1, 1, 1\)\s+double3 xformOp:translate = )" + old,
                 rf"\g<1>{turn}\g<2>{at}"),
                ("payloads/Physics/physics.usda", "(physics:localPos0 = )" + old + r"(\s+point3f physics:localPos1 = \(0, 0, 0\)\s+quatf physics:localRot0 = )\(1, 0, 0, 0\)",
                 rf"\g<1>{at}\g<2>{turn}")):
            text, n = re.subn(pattern, new, (tmp / STATION / file).read_text())
            if n != 2: raise RuntimeError(f"{file}: looked for an arm's base and its clamp at {old}, found {n} places")
            (tmp / STATION / file).write_text(text)
    root.parent.mkdir(exist_ok=True)
    try: tmp.rename(root)
    except OSError: shutil.rmtree(tmp)   # another run made the same station first
    return root


def build(assets, garment):
    import clothdojo.sim.grasp as grasp
    from clothdojo.sim.runtime import ShirtFlattenRuntime
    from clothdojo.sim.scene import ShirtFlattenSpec, build_scene

    grasp.ATTACH_OPENNESS_THRESHOLD = RIG["gripper"]["attach_below"]
    grasp.RELEASE_OPENNESS_THRESHOLD = RIG["gripper"]["release_above"]
    grasp._RELEASE_COLLISION_OFF_TIME_S = RIG["gripper"]["release_clear_s"]
    jaw_sized_grasp(grasp)
    if NO_PIN: grasp.ATTACH_OPENNESS_THRESHOLD = -1.0   # the jaws never cross it, so nothing is ever pinned: contact and friction hold the cloth
    drop = RIG["table_z_m"]["value"]
    t = RIG["table"]
    cloth = dict(CLOTH)
    if VARY:   # each of these numbers times its factor, from ClothDojo's own value where the rig file sets none
        import dataclasses
        own = {f.name: f.default for f in dataclasses.fields(ShirtFlattenSpec)}
        for key, factor in (("stretch_stiffness_uv", "stretch"), ("bend_stiffness_uv", "bend"), ("table_friction", "table_friction"),
                            ("self_contact_friction_mu", "self_friction")):
            v, k = cloth.get(key, own[key]), VARY["cloth"][factor]
            cloth[key] = tuple(x * k for x in v) if isinstance(v, tuple) else v * k
    spec = ShirtFlattenSpec(garment_id=garment, control_fps=RIG["fps"], sim_substeps=SUBSTEPS,   # 10: 1/300 s, as ClothDojo
                            garment_scale=1.0e-2 * RIG["shirt"]["scale"],
                            table_position=(t["centre_m"][0] + ORIGIN[0], t["centre_m"][1], 0.775 + drop),
                            table_half_extents=(*t["half_extents_m"], 0.025), **cloth)
    scene = build_scene(station(assets), task_name="shirt_fold", spec=spec, device="cuda:0")
    rt = ShirtFlattenRuntime(scene)
    real_fingers(rt, scene)
    names, body_q = scene.robot_profile.body_names, rt.state_0.body_q.numpy()
    for (x, y, yaw, z, pitch, roll), name in zip(bases(), ("left/base_link", "right/base_link")):
        px, py, pz, qx, qy, qz, qw = (float(v) for v in body_q[names.index(name)])
        want = base_quat(yaw, pitch, roll)
        got = np.array([qw, qx, qy, qz])
        off = 2 * float(np.abs(want - got * np.sign(want @ got)).max())           # about the angle between the two turns, rad (an arc cosine of their product is all rounding error this near 1)
        if max(abs(px - ORIGIN[0] - x), abs(py - y), abs(pz - ORIGIN[2] - z), off) > 1e-4:
            raise RuntimeError(f"{name} is at {px - ORIGIN[0]:.4f}, {py:.4f}, {pz - ORIGIN[2]:.4f} with the turn (w, x, y, z) {[round(v, 5) for v in (qw, qx, qy, qz)]}, "
                               f"not at {x:.4f}, {y:.4f}, {z:.4f} with {want.round(5).tolist()}")
    print("bases:", [[round(float(v), 4) for v in b] for b in bases()], flush=True)
    return rt


def real_fingers(rt, scene):
    """What a friction-only grasp needs from the gripper, after FabricBench: a motor that stalls at a set force,
    sticky finger pads, and cloth that pushes back on the fingers. Each is off unless its flag is given."""
    import newton
    m = rt.model
    fingers = [b for b, name in enumerate(m.body_label) if name.endswith(("link7", "link8"))]
    if FINGER_MU is not None:                                  # the solver uses sqrt(cloth mu x shape mu)
        mu, body, flags = m.shape_material_mu.numpy(), m.shape_body.numpy(), m.shape_flags.numpy()
        pads = [s for s in range(m.shape_count) if body[s] in fingers and flags[s] & int(newton.ShapeFlags.COLLIDE_PARTICLES)]
        mu[pads] = FINGER_MU ** 2 / rt.spec.soft_contact_mu
        m.shape_material_mu.assign(mu)
    if FINGER_EFFORT is not None:
        limit, start = m.joint_effort_limit.numpy(), m.joint_qd_start.numpy()
        for j, name in enumerate(m.joint_label):
            if name.endswith(("joint7", "joint8")): limit[start[j]] = FINGER_EFFORT
        m.joint_effort_limit.assign(limit)
        rt.rigid.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES | newton.ModelFlags.ACTUATOR_PROPERTIES)
    if FB_CONTACT:                                             # cloth triangles against the finger meshes' true shape
        body, flags = m.shape_body.numpy(), m.shape_flags.numpy()
        pads = [s for s in range(m.shape_count) if body[s] in fingers and flags[s] & int(newton.ShapeFlags.COLLIDE_PARTICLES)]
        radius = float(m.particle_radius.numpy()[0])
        col = rt.cloth.collision
        print("newton:", newton.__file__, "| FabricBench contact on shapes", pads, flush=True)
        col.enable_triangle_sdf_contacts(pads, half_thickness=radius, compliant=True, modulus=20.0e3,
                                         thickness=2.0 * radius, anchor_kt_ratio=3.0)
        col.set_shape_contact_stiffness(pads, 0.0)             # the new contact carries the fingers' load, not the old one
        rt.style3d_body_reaction = FabricBenchReaction(rt, fingers)
    elif TWO_WAY:
        from clothdojo.sim.runtime import _Style3DBodyReaction
        rt.style3d_body_reaction = _Style3DBodyReaction(scene, rt.contacts)
    if (FB_CONTACT or TWO_WAY or FINGER_EFFORT is not None) and rt._step_graph is not None:
        rt._capture_step_graph()                               # the recorded step has to include the changes


class FabricBenchReaction:
    """The push of FabricBench's contact back on the fingers, in the three calls ClothDojo's step makes: the force
    found after one cloth step is applied to the finger bodies in the next rigid step."""

    def __init__(self, rt, fingers):
        import warp as wp
        self.rt, m = rt, rt.model
        on = np.zeros(m.body_count, np.int32); on[fingers] = 1
        self.on = wp.array(on, dtype=int, device=m.device)
        self.force = wp.zeros(m.body_count, dtype=wp.spatial_vector, device=m.device)
        self.add_wrench = _add_wrench()

    def begin_rigid_step(self, state): pass

    def reset(self): self.force.zero_()

    def apply(self, state):
        import warp as wp
        wp.launch(self.add_wrench, dim=self.force.shape[0], inputs=[self.force], outputs=[state.body_f], device=self.force.device)

    def update(self, particle_q_prev, state, dt):
        self.force.zero_()
        self.rt.cloth.collision.accumulate_tri_sdf_reaction(particle_q=state.particle_q, body_q=state.body_q,
                                                            body_com=self.rt.model.body_com, body_enabled=self.on, body_f=self.force)


def _add_wrench():
    import warp as wp

    @wp.kernel
    def add_wrench(force: wp.array(dtype=wp.spatial_vector), body_f: wp.array(dtype=wp.spatial_vector)):
        i = wp.tid()
        body_f[i] = body_f[i] + force[i]
    return add_wrench


def jaw_sized_grasp(grasp):
    """Make ClothDojo's grasp hold what two jaw pads hold: every layer within capture_radius_m of the pinch point,
    up to 'patch' particles (rig.json). ClothDojo's own is 32 particles from within 1 cm, and that radius is written
    into its update call, so the call is repeated here with ours."""
    import warp as wp
    cfg = RIG["gripper"]
    grasp.ParticleGrasp.pin_capacity = cfg["patch"]
    grasp._ATTACH_PATCH_MAX = cfg["patch"]
    if not getattr(grasp, "_seeds_set", False): grasp._ATTACH_SEED_COUNT = cfg["seeds"]

    def update(self, particle_state, rigid_state):
        wp.launch(grasp._update_grasp, dim=(self.world_count, 2), device=self.device, inputs=[
            self.scene.grippers.get_attribute("joint_q", rigid_state), self._gripper_closed, self._gripper_opened,
            self._gripper_joints_per_articulation, self._gripper_joints_per_side, self._ee_body, rigid_state.body_q,
            particle_state.particle_q, self._particle_start, self._particle_end, self._neighbor_offsets,
            self._neighbor_indices, self.attached, self.previous_open, self.pin_count, self.pins, self.pin_local,
            self._frontier, self._next_frontier, self._local_offsets, self.release_collision_countdown,
            self.model.shape_flags, self._collision_shapes, self._collision_shape_count,
            grasp.ATTACH_OPENNESS_THRESHOLD, grasp.RELEASE_OPENNESS_THRESHOLD, self._release_collision_off_substeps,
            self._particle_collision_bit, cfg["capture_radius_m"] ** 2, grasp._ATTACH_SEED_COUNT,
            grasp._ATTACH_EXPAND_RINGS, grasp._ATTACH_PATCH_MAX, grasp._GRIPPER_JOINT_MARGIN])

    grasp.ParticleGrasp.update = update


def flat_shirt(assets, garment, centre_xy, quarter_turns=3, yaw_deg=0.0):
    """The garment's flat template on the table at centre_xy (rig frame), turned by quarter turns (3 puts the collar
    away from the arms) and then by yaw_deg more: (N, 3) in the sim's frame."""
    q = np.load(assets.parent / "conditions/rgb-fold/templates" / f"{garment}.npz")["particle_q"].astype(np.float64)
    c = (q[:, :2].min(0) + q[:, :2].max(0)) / 2
    k = RIG["shirt"]["scale"]
    xy = (q[:, :2] - c) * k
    q[:, 2] = (q[:, 2] - 0.80) * k + 0.80
    a = quarter_turns * math.pi / 2 + math.radians(yaw_deg)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    q[:, :2] = xy @ rot.T + np.asarray(centre_xy) + ORIGIN[:2]
    q[:, 2] += RIG["table_z_m"]["value"]
    return q


def place_shirt(rt, assets, garment, centre_xy, quarter_turns=3, yaw_deg=0.0):
    """Lay the flat shirt (flat_shirt) on the table."""
    q = flat_shirt(assets, garment, centre_xy, quarter_turns, yaw_deg).astype(np.float32)[None]
    rt.restore_particles(q, np.zeros_like(q))


def garment_mesh(assets, garment):
    """The garment's flat template and triangles, and the scale the sim builds it at: what garment.Garment takes."""
    from clothdojo.sim.cloth import load_garment_mesh
    template = np.load(assets.parent / "conditions/rgb-fold/templates" / f"{garment}.npz")["particle_q"]
    _, indices, _, _ = load_garment_mesh(assets / "garments/converted" / garment / f"{garment}.usdc")
    return {"template": np.asarray(template, np.float32), "triangles": np.asarray(indices, np.int32).reshape(-1, 3),
            "shirt_scale": RIG["shirt"]["scale"]}


def crumple(rt, seed, centre_xy, style="pleats"):
    """Start the garment bunched, as the jeans start on the rig, laid down by hand. The seed picks the details.

    pleats: pushed together along its length into standing pleats, which fall into a rumpled strip about a third of
      its length. (Stood on end and dropped, the garment leaned on an arm instead, 2026-12-05.)
    folded: the hem end thrown back over the waist end, askew, and the whole turned any way round: a loose, two-layer
      lie like the real starts, which the arms have to open before they can spread it."""
    rng = np.random.default_rng(seed)
    q = rt.state_0.particle_q.numpy().astype(np.float64)
    c = (q.min(0) + q.max(0)) / 2
    p = q - c
    long = int(np.ptp(p[:, 1]) > np.ptp(p[:, 0]))               # the garment's length runs along this axis
    s = p[:, long] - p[:, long].min()
    out = np.zeros_like(p)
    if style == "folded":
        at = s.max() * rng.uniform(0.38, 0.62)                   # the fold line, along the length
        over = s > at
        along, across = np.where(over, 2 * at - s, s), p[:, 1 - long].copy()
        skew, shift = math.radians(rng.uniform(-35, 35)), rng.uniform(-0.10, 0.10)
        da, dc = along[over] - at, across[over]                  # the thrown-back half, turned about the fold line's middle
        along[over] = at + da * math.cos(skew) - dc * math.sin(skew)
        across[over] = da * math.sin(skew) + dc * math.cos(skew) + shift
        out[:, long], out[:, 1 - long] = along - at / 2, across
        out[:, 2] = p[:, 2] + np.where(over, 0.02 + 0.10 * np.minimum(1.0, (s - at) / 0.15), 0.0)   # clear of the lower half
        turn = rng.uniform(-math.pi, math.pi)
    else:
        squeeze, period = rng.uniform(0.30, 0.42), rng.uniform(0.14, 0.22)
        wave = np.abs(((s + rng.uniform(0, period)) / period) % 1.0 - 0.5) * 2      # 0..1, a triangle along the length
        out[:, long] = (s - s.max() / 2) * squeeze
        out[:, 1 - long] = p[:, 1 - long] + 0.04 * np.sin(s / s.max() * math.pi * rng.uniform(1, 3))   # not a neat strip
        out[:, 2] = p[:, 2] + wave * period / 2 * math.sqrt(1 - squeeze ** 2)
        turn = math.radians(rng.uniform(-25, 25))
    rz = np.array([[math.cos(turn), -math.sin(turn), 0], [math.sin(turn), math.cos(turn), 0], [0, 0, 1]])
    out = out @ rz.T
    out[:, :2] += np.asarray(centre_xy) + ORIGIN[:2] - (out[:, :2].min(0) + out[:, :2].max(0)) / 2
    out[:, 2] += ORIGIN[2] + RIG["table_z_m"]["value"] + 0.012 - out[:, 2].min()
    q = out.astype(np.float32)[None]
    rt.restore_particles(q, np.zeros_like(q))


def hang_drop(rt, seed, centre_xy, hold_s=4.0, drop_s=3.0):
    """Start the garment as a heap dropped from a height, as ClothDojo makes its own crumpled starts
    (rollout/initial_states.py, hang_drop): turned any way round in space, held by the patch of cloth that is then
    highest, hung over centre_xy with that patch one garment diagonal and 5 cm above the table, and let go once it
    has hung for hold_s. ClothDojo holds for 1.5 s; jeans let go that soon are still swinging and land stretched
    out, so these hang until they are still and fall into a heap (2026-12-14). Only the cloth moves. Returns what
    was held."""
    from clothdojo.rollout.initial_states import _haar_rotation
    from clothdojo.sim.grasp import StaticParticlePatch
    q = rt.state_0.particle_q.numpy().astype(np.float64)
    p = (q - q.mean(0)) @ _haar_rotation(np.random.default_rng(seed)).T
    held = int(np.argmax(p[:, 2]))
    table = ORIGIN[2] + RIG["table_z_m"]["value"]
    anchor = np.array([*(np.asarray(centre_xy) + ORIGIN[:2]), table + float(np.linalg.norm(np.ptp(q, axis=0))) + 0.05])
    q = (p + anchor - p[held]).astype(np.float32)[None]
    rt.restore_particles(q, np.zeros_like(q))
    patch = StaticParticlePatch(rt.scene)
    patch.configure([rt.grasp.connected_patch(held)], rt.state_0.particle_q)
    graph = rt.advance_cloth(round(hold_s * RIG["fps"]), static_patch=patch)
    patch.disable()
    rt.cloth.rebuild_bvh(rt.state_0)
    rt.advance_cloth(round(drop_s * RIG["fps"]), graph=graph, static_patch=patch)
    return {"seed": seed, "held_particle": held, "anchor_above_table_m": round(float(anchor[2] - table), 3),
            "hold_s": hold_s, "drop_s": drop_s, "robot_contacts_arms_folded": int(rt.cloth_contact_counts()[1][0])}


def heap_check(rt, landed):
    """How a dropped heap lies once the arms are out and it has come to rest, and whether it is a fair start:
    touching no arm, lying inside DROP_BOX (104 cm jeans dropped from a point reach that far; the far end can lie
    past the head camera's view and an arm's 0.70 m reach) and no taller than DROP_TOP_M. Of the first 12 drops, 5
    passed (2026-12-14)."""
    q = rt.state_0.particle_q.numpy() - ORIGIN
    cells = len(np.unique(np.floor(q[:, :2] / 0.01).astype(int), axis=0))
    on_table, on_robot = rt.cloth_contact_counts()
    lo, hi, top = q[:, :2].min(0), q[:, :2].max(0), float(q[:, 2].max() - RIG["table_z_m"]["value"])
    out = {**landed, "robot_contacts": int(on_robot[0]), "table_contacts": int(on_table[0]), "top_m": round(top, 3),
           "box_m": [np.round(lo, 3).tolist(), np.round(hi, 3).tolist()],
           "covered": round(cells * 1e-4 / (len(q) / 2 * 1e-4), 3)}   # tools/spread_score.py's share of the flat area
    out["fair"] = bool(out["robot_contacts"] == 0 and top <= DROP_TOP_M and np.all(lo >= DROP_BOX[0]) and np.all(hi <= DROP_BOX[1]))
    return out


def staged(rt, assets, garment, spec):
    """Lay the garment as a start file (sim/starts/*.json) says: a lie copied from the rig's cameras, such as where a
    model's run ended and the operator took over. In garment coordinates (u from the waist to the hems, v across,
    metres), in order:
      back_up        the back panel faces up
      ops            {"splay_deg": a} opens the two legs by a degrees each about the crotch;
                     {"fold": {"at": [u, v], "dir_deg": d, "side": 1 or -1, "only": "all"|"legs"|"leg+"|"leg-",
                               "under": false}} turns the cloth on one side of a line over onto (or under) the rest
      waist_xy, hem_dir_deg   where the waist's middle lies in the rig's frame and which way the hems point"""
    t = np.load(assets.parent / "conditions/rgb-fold/templates" / f"{garment}.npz")["particle_q"].astype(np.float64)
    u = t[:, 0] - t[:, 0].min()
    v = t[:, 1] - (t[:, 1].min() + t[:, 1].max()) / 2
    h = t[:, 2] - np.median(t[:, 2])
    rise = spec.get("rise_m", 0.27)
    if spec.get("back_up"): v, h = -v, -h
    u0, v0 = u.copy(), v.copy()
    P, z, level = np.stack([u, v], 1), h.copy(), 0
    which = {"all": np.ones(len(u), bool), "legs": u0 > rise, "leg+": (u0 > rise) & (v0 > 0), "leg-": (u0 > rise) & (v0 < 0)}
    for op in spec.get("ops", []):
        if "splay_deg" in op:
            for side in (1, -1):
                m, a = which["leg+" if side > 0 else "leg-"], math.radians(op["splay_deg"]) * side
                rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
                pivot = np.array([rise, 0.0])
                P[m] = (P[m] - pivot) @ rot.T + pivot
        if "fold" in op:
            f = op["fold"]
            d = math.radians(f["dir_deg"])
            normal = np.array([-math.sin(d), math.cos(d)])
            dist = (P - np.asarray(f["at"], float)) @ normal
            m = which[f.get("only", "all")] & (dist * f.get("side", 1) > 0)
            P[m] = P[m] - 2 * dist[m, None] * normal
            level += 1
            z[m] = -z[m] + (-0.014 if f.get("under") else 0.014) * level
    a = math.radians(spec["hem_dir_deg"])
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    xy = P @ rot.T + np.asarray(spec["waist_xy"], float) + ORIGIN[:2]
    zz = z - z.min() + ORIGIN[2] + RIG["table_z_m"]["value"] + 0.008
    q = np.concatenate([xy, zz[:, None]], 1).astype(np.float32)[None]
    rt.restore_particles(q, np.zeros_like(q))


def make_garment(assets, garment, side_inset=0.04):
    """The shirt's key points and rubric (garment.py), for the garment as the sim builds it."""
    import garment as G
    m = garment_mesh(assets, garment)
    return G.Garment(m["template"], m["triangles"], scale=m["shirt_scale"], side_inset=side_inset)


def garment_to_rig(g, uvh, centre_xy, yaw_deg=0.0):
    """Garment coordinates (u hem to collar, v to the rig's left, height) to the rig's frame, for a shirt whose
    middle is at centre_xy with its collar away from the arms, turned yaw_deg."""
    a = math.radians(yaw_deg)
    du, dv = uvh[:, 0] - g.length / 2, uvh[:, 1]
    x = centre_xy[0] + math.cos(a) * du - math.sin(a) * dv
    y = centre_xy[1] + math.sin(a) * du + math.cos(a) * dv
    return np.stack([x, y, uvh[:, 2] + RIG["table_z_m"]["value"]], 1)


def set_arms(rt, row14):
    arm, op = to_sim(row14)
    n = int(rt.model.joint_coord_count)
    q = np.zeros(n, np.float32)
    q[ARM_COORDS] = arm
    q[[6, 14]], q[[7, 15]] = op * FINGER_OPEN_M, -op * FINGER_OPEN_M
    rt.restore_rigid_state(q, np.zeros(int(rt.model.joint_dof_count), np.float32))


class Stepper:
    def __init__(self, rt):
        import warp as wp
        self.rt = rt
        self.arm = wp.empty((1, 12), dtype=wp.float32, device=rt.model.device)
        self.grip = wp.empty((1, 2), dtype=wp.float32, device=rt.model.device)

    def step(self, row14):
        arm, op = to_sim(row14)
        self.arm.assign(arm[None].astype(np.float32)); self.grip.assign(op[None].astype(np.float32))
        self.rt.step(self.arm, self.grip)

    def state_row(self):
        s = self.rt.scene
        arm = s.arms.get_attribute("joint_q", self.rt.state_0).numpy().reshape(-1)
        fingers = s.grippers.get_attribute("joint_q", self.rt.state_0).numpy().reshape(-1)
        return to_row(arm, np.abs(fingers[[0, 2]]) / FINGER_OPEN_M)


# ---- cameras -------------------------------------------------------------------------------------------------------

def render_state(rt):
    from clothdojo.rollout.isaac import _capture_render_states
    return _capture_render_states(rt)[0]


def our_look(stage, layout, root, **_):
    """In place of ClothDojo's randomised materials: the rig's white table, green shirt, and no station hardware."""
    from pxr import Gf, Usd, UsdGeom, UsdShade

    def recolour(look, rgb, roughness=None):
        for prim in Usd.PrimRange(stage.GetPrimAtPath(look)):
            if prim.IsA(UsdShade.Shader):
                sh = UsdShade.Shader(prim)
                if sh.GetInput("diffuseColor"): sh.GetInput("diffuseColor").Set(Gf.Vec3f(*rgb))
                if roughness is not None and sh.GetInput("roughness"): sh.GetInput("roughness").Set(float(roughness))

    shade = VARY.get("look")   # this episode's draws for the look, or None
    recolour("/World/Looks/Cloth", RIG["shirt"]["rgb"] if not shade else [c * shade["jeans"] * k for c, k in zip(RIG["shirt"]["rgb"], shade["jeans_tint"])])
    if RIG["shirt"].get("texture"):   # a picture of the garment laid over its pattern coordinates (sim/jeans.py)
        from pxr import Sdf
        import clothdojo.data.isaac_render as ir
        tex = RIG["shirt"]["texture"]
        look = "/World/Looks/Garment"
        material = UsdShade.Material.Define(stage, look)
        shader = UsdShade.Shader.Define(stage, look + "/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.9)
        reader = UsdShade.Shader.Define(stage, look + "/PrimvarReader")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        transform = UsdShade.Shader.Define(stage, look + "/UvTransform")
        transform.CreateIdAttr("UsdTransform2d")
        transform.CreateInput("in", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        transform.CreateInput("scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(*tex["scale"]))
        transform.CreateInput("rotation", Sdf.ValueTypeNames.Float).Set(0.0)
        transform.CreateInput("translation", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(*tex["translation"]))
        transform.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        colour = ir._uv_texture(stage, look + "/BaseColor", root / "garments/converted" / RIG["shirt"]["garment_id"] / tex["file"],
                                transform, source_color_space="sRGB")
        if shade:   # the picture's colours times this episode's shade
            colour.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*[shade["jeans"] * k for k in shade["jeans_tint"]], 1.0))
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(colour.ConnectableAPI(), "rgb")
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        ir._bind(stage, "/World/Cloth", material)
    if shade: recolour("/World/Looks/Table", [min(1.0, c * shade["table"] * k) for c, k in zip(RIG["table"]["rgb"], shade["table_tint"])], shade["table_roughness"])
    else: recolour("/World/Looks/Table", RIG["table"]["rgb"], RIG["table"]["roughness"])
    if shade and shade["table_material"] is not None:   # a table top: ClothDojo's (clothdojo data prepare-isaac-assets fetches them), then ours (sim/looks.py fetch)
        import clothdojo.data.isaac_render as ir
        import looks
        from clothdojo.assets.materials import load_material_catalog
        from clothdojo.assets.scene_materials import bind_scene_material, table_material_pool
        catalog, visual = load_material_catalog(), Path(ir.__file__).resolve().parents[3] / "data/visual-assets"
        theirs = table_material_pool(catalog)
        ours = [m for m in looks.catalog().materials if m.id not in {p.id for p in theirs}]
        pool = [*theirs, *ours]
        if shade.get("table_material_id"):   # a rerender of a run that drew one: that top, whatever the pool holds now
            ids = [m.id for m in pool]
            if shade["table_material_id"] not in ids: raise FileNotFoundError(f"the run's table top {shade['table_material_id']} is not on this VM")
            n = ids.index(shade["table_material_id"])
        else: n = min(int(shade["table_material"] * len(pool)), len(pool) - 1)
        pick, top = pool[n], "/World/Looks/RandomizedTable"
        shade["table_material_id"] = pick.id
        if n >= len(theirs):
            ir._bind_polyhaven_material(stage, look=top, prim="/World/Table", material_root=looks.root(), catalog=looks.catalog(),
                                        appearance=ir.MaterialAppearance(pick.id, "Diffuse"))
        elif not bind_scene_material(stage, visual, pick.id, look=top, prim="/World/Table"):
            ir._bind_polyhaven_material(stage, look=top, prim="/World/Table", material_root=visual / "polyhaven",
                                        catalog=catalog, appearance=ir.MaterialAppearance(pick.id, pick.color_channels[0]))
        uv, place = UsdShade.Shader(stage.GetPrimAtPath(top + "/UvTransform")), VARY.get("table")
        if uv and place:   # the top's picture moved and turned on the table (the extracted tops have no such handle)
            per_m = uv.GetInput("scale").Get()
            uv.GetInput("rotation").Set(float(90 * place["quarter_turns"] + math.degrees(place["turn_rad"])))
            uv.GetInput("translation").Set(Gf.Vec2f(place["shift_m"][0] * per_m[0], place["shift_m"][1] * per_m[1]))
    t = RIG["table"]
    xf = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Table"))
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(t["centre_m"][0] + ORIGIN[0], t["centre_m"][1], 0.775 + RIG["table_z_m"]["value"]))
    xf.AddScaleOp().Set(Gf.Vec3d(*t["half_extents_m"], 0.025))
    hidden = []
    for prim in stage.Traverse():   # the station's camera column, clamps, table mount and wrist cameras are not on our rig
        if prim.GetName() in ("installation", "clamp", "camera") and prim.IsA(UsdGeom.Imageable) and not prim.IsA(UsdGeom.Camera):
            UsdGeom.Imageable(prim).MakeInvisible(); hidden.append(str(prim.GetPath()))
    lights, plain = {}, {}
    for prim in stage.Traverse():
        at = prim.GetAttribute("inputs:intensity") if "Light" in str(prim.GetTypeName()) else None
        if at and at.Get() is not None:
            plain[str(prim.GetPath())] = float(at.Get())       # as ClothDojo's scene has it
            if shade: at.Set(float(at.Get()) * shade["light"])
            lights[str(prim.GetPath())] = round(float(at.Get()), 1)
    room = VARY.get("room")
    if room:   # the room: an indoor environment map on ClothDojo's dome, and its one lamp dimmed and swung round.
        # Its gain and key are the only factors on these two lights: the look's "light" is not multiplied in as well.
        import looks
        from pxr import Sdf, UsdLux
        maps = looks.listed()["maps"]
        if room.get("map_id") and room["map_id"] not in maps: raise FileNotFoundError(f"the run's map {room['map_id']} is not in looks.json")
        room["map_id"] = room.get("map_id") or maps[min(int(room["map"] * len(maps)), len(maps) - 1)]   # a rerender keeps the run's
        dome, key = UsdLux.DomeLight(stage.GetPrimAtPath("/World/Lighting/Dome")), stage.GetPrimAtPath("/World/Lighting/Key")
        dome.CreateTextureFileAttr(Sdf.AssetPath(str(looks.root() / "lighting" / f"{room['map_id']}.hdr")))
        dome.CreateTextureFormatAttr(UsdLux.Tokens.latlong)
        dome.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))
        dome.GetIntensityAttr().Set(plain["/World/Lighting/Dome"] * room["gain"])
        xf = UsdGeom.Xformable(dome.GetPrim())   # a map's top is overhead as it comes (2026-12-10: a map bright only at its top lit the table from above)
        xf.ClearXformOpOrder()
        xf.AddRotateZOp().Set(math.degrees(room["turn_rad"]))
        key.GetAttribute("inputs:intensity").Set(plain["/World/Lighting/Key"] * room["key"])
        kx = UsdGeom.Xformable(key)
        swing = kx.AddRotateZOp(opSuffix="swing")              # about the vertical, outside the lamp's own tilt
        swing.Set(math.degrees(room["key_turn_rad"]))
        kx.SetXformOpOrder([swing, *[op for op in kx.GetOrderedXformOps() if op.GetName() != swing.GetName()]])
        lights.update({"/World/Lighting/Dome": round(float(dome.GetIntensityAttr().Get()), 1), "/World/Lighting/Key": round(plain["/World/Lighting/Key"] * room["key"], 1),
                       "map": room["map_id"]})
    print("look: hidden", hidden, "lights", lights, flush=True)


class Cameras:
    def __init__(self, app, rt, assets, garment, names=CAMS, passes=2):
        """names: which of the three cameras to render (fewer is faster). passes: 2 renders each frame twice and reads
        the second, as ClothDojo does; 1 renders it once, about 60 ms a frame instead of 85, and the pictures match
        the two-pass ones on the same frame (44 to 48 dB; neighbouring frames 24 to 28, #242)."""
        self.names = tuple(names)
        import clothdojo.data.isaac_render as ir
        ir._apply_layout = our_look
        class PerCamera(ir.IsaacRandomizedCamera):
            def _step_render(self, *, wait_for_render=True):
                # capture_batch's first pass is the one that does not wait; one pass skips it and keeps the read's
                if wait_for_render or passes == 2: super()._step_render(wait_for_render=wait_for_render)

            """One render product per camera. ClothDojo's single tiled product draws every tile with the first
            camera's lens (measured 2026-11-20: all three came out at about 650 px), which its own near-equal cameras
            hide and our 52 deg workspace and 100 deg wrist lenses do not."""

            def _create_render_outputs(self):
                for path in self._camera_paths:
                    product = self._rep.create.render_product(path, self._render_resolution, force_new=True)
                    annotator = self._rep.AnnotatorRegistry.get_annotator("rgb", device="cpu", do_array_copy=True)
                    annotator.attach(product)
                    self._render_outputs.append((product, annotator))
                for _ in range(4): self._app.update()

            def _read_tiled_rgb(self):
                self._step_render()
                images = []
                for _, annotator in self._render_outputs:
                    data = annotator.get_data(device="cpu", do_array_copy=True)
                    if isinstance(data, dict): data = data.get("data")
                    images.append(np.ascontiguousarray(np.asarray(data)[..., :3]))
                return images

        self.cam = PerCamera(
            app, render_state(rt), asset_path=assets / "garments/converted" / garment / f"{garment}.usdc",
            assets_root=station(assets), visual_assets_root=assets, device="cuda:0", base_seed=0, include_room=False,
            randomize=(), layouts=[], robot_profile=rt.scene.robot_profile,
            cameras=tuple(c for c in camera_specs() if "cam_" + c.name[4:] in self.names),
            render_resolution=(W, H), use_recorded_body_q=True, world_count=1)
        for name, path in zip(self.names, self.cam._camera_paths):   # the lens centre, which CameraSpec has no field for
            v = VARY.get("cameras", {}).get(name)
            if v:   # the picture moves by centre_px, right and down (measured 2026-12-10 on all three cameras: to within 0.05 px)
                from pxr import UsdGeom
                lens = UsdGeom.Camera(self.cam._stage.GetPrimAtPath(path))
                lens.CreateHorizontalApertureOffsetAttr(float(-v["centre_px"][0] / W * lens.GetHorizontalApertureAttr().Get()))
                lens.CreateVerticalApertureOffsetAttr(float(v["centre_px"][1] / H * lens.GetVerticalApertureAttr().Get()))
        plain = ir.MaterialAppearance("rig", "rig")
        self.cam.begin_episode(0, source_episode_id=None, layout=ir.VisualLayout(
            0, None, 0, plain, plain, plain, ir.LightingAppearance("rig", (0.6, 0.0, 2.6), 0.0, 5000.0), None))
        self.rt = rt

    def debug(self):
        """Where the stage really has each camera and its parent link, in world coordinates."""
        from pxr import UsdGeom
        cache, out = UsdGeom.XformCache(), {}
        for path in self.cam._camera_paths:
            prim = self.cam._stage.GetPrimAtPath(path)
            cam = UsdGeom.Camera(prim)
            out[path] = {"world": [list(r) for r in cache.GetLocalToWorldTransform(prim)],
                         "parent": str(prim.GetParent().GetParent().GetPath()),
                         "parent_world": [list(r) for r in cache.GetLocalToWorldTransform(prim.GetParent().GetParent())],
                         "focal": cam.GetFocalLengthAttr().Get(), "h_aperture": cam.GetHorizontalApertureAttr().Get(),
                         "v_aperture": cam.GetVerticalApertureAttr().Get()}
        return out

    def __call__(self, state=None):
        """The cameras' pictures of the sim as it is now, or of a recorded frame (Trace.frame)."""
        out = self.cam(state or render_state(self.rt))
        return {name: np.ascontiguousarray(out[f"observation.images.rig_{name[4:]}"][0][..., :3]) for name in self.names}

    def close(self):
        self.cam.close()


class Video:
    """The three cameras side by side as H.264."""
    def __init__(self, path, fps):
        self.p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{3 * W}x{H}",
                                   "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(path)],
                                  stdin=subprocess.PIPE)

    def add(self, images):
        self.p.stdin.write(np.hstack([images[c] for c in CAMS]).tobytes())

    def close(self):
        self.p.stdin.close(); self.p.wait()


class CameraFiles:
    """Each camera in its own file, lossless (x264 on RGB), so a dataset writer can encode the frames once, as the
    rig's recorder does."""
    def __init__(self, folder, fps):
        self.p = {c: subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                                       "-r", str(fps), "-i", "-", "-c:v", "libx264rgb", "-preset", "veryfast", "-crf", "0",
                                       str(Path(folder) / f"{c}.mkv")], stdin=subprocess.PIPE) for c in CAMS}

    def add(self, images):
        for c, p in self.p.items(): p.stdin.write(images[c].tobytes())

    def close(self):
        for p in self.p.values(): p.stdin.close(); p.wait()


class Trace:
    """A run, frame by frame, as the sim had it: enough to score it (rl/reward.py), draw it again (rerender) and
    start another run from any of its frames.

    Per frame: the cloth's particles, the robot's body poses (both as the renderer takes them), the joints, and how
    many particles each gripper holds. Before the first frame: the cloth's and joints' positions and velocities. The
    cloth is kept in 0.1 mm steps as the change from the frame before, which compresses about tenfold: a 60 s run is
    tens of MB, not hundreds. save() takes what else a reader needs (the garment's mesh, the table's height)."""
    UNIT = 1e-4

    def __init__(self, rt):
        s = rt.state_0
        self.rt = rt
        self.start = {"start_particle_q": s.particle_q.numpy().copy(), "start_particle_qd": s.particle_qd.numpy().copy(),
                      "start_joint_q": s.joint_q.numpy().copy(), "start_joint_qd": s.joint_qd.numpy().copy()}
        self.cloth, self.body, self.joint, self.pins = [], [], [], []

    def add(self):
        r = render_state(self.rt)
        self.cloth.append(np.clip(np.round(r.particle_q / self.UNIT), -32767, 32767).astype(np.int16))   # +-3.3 m
        self.body.append(np.asarray(r.body_q, np.float32))
        self.joint.append(self.rt.state_0.joint_q.numpy().copy())
        self.pins.append(self.rt.grasp.pin_count.numpy()[0].astype(np.int16))

    def save(self, path, **more):
        cloth = np.stack(self.cloth)
        np.savez_compressed(path, cloth_first=cloth[0], cloth_step=np.diff(cloth, axis=0), body_q=np.stack(self.body),
                            joint_q=np.stack(self.joint), pins=np.stack(self.pins), unit=self.UNIT, origin=ORIGIN,
                            fps=RIG["fps"], **self.start, **more)

    @staticmethod
    def cloth_xyz(t):
        """A saved trace's cloth, (frames, particles, 3) in metres, in the sim's world (subtract t['origin'] for the
        rig's frame)."""
        first = t["cloth_first"].astype(np.int32)
        steps = np.cumsum(t["cloth_step"].astype(np.int32), axis=0)
        return (np.concatenate([first[None], first[None] + steps]) * float(t["unit"])).astype(np.float32)

    @staticmethod
    def frame(t, cloth, i):
        """Frame i of a saved trace as the cameras take it."""
        from types import SimpleNamespace
        return SimpleNamespace(body_q=t["body_q"][i], particle_q=cloth[i])


# ---- the policy ----------------------------------------------------------------------------------------------------

class Pi05:
    """piper/scripts/xvla/pi05_serve.py's wire format: three JPEGs and 14 numbers in, a chunk out."""
    def __init__(self, port=8801, steps=10):
        self.conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
        self.info = json.loads(self._call("GET", "/info"))
        self.steps, self.first = steps, True
        print("policy:", self.info, flush=True)

    def _call(self, method, path, body=None):
        self.conn.request(method, path, body=body, headers={"Content-Type": "application/octet-stream"} if body else {})
        r = self.conn.getresponse(); data = r.read()
        if r.status != 200: raise RuntimeError(f"pi0.5 server: {data[:300]!r}")
        return data

    def chunk(self, images, state, task):
        import cv2
        keys = self.info["cam_keys"]
        jpegs = [cv2.imencode(".jpg", cv2.cvtColor(images[k.rsplit(".", 1)[-1]], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes() for k in keys]   # 95 as the station sends
        head = json.dumps({"state": [float(v) for v in state], "task": task, "steps": self.steps, "reset": self.first,
                           "fingerprint": self.info["fingerprint"], "images": [[k, len(j)] for k, j in zip(keys, jpegs)]}).encode()
        out = json.loads(self._call("POST", "/chunk", struct.pack(">I", len(head)) + head + b"".join(jpegs)))
        self.first, self.jpegs = False, dict(zip(keys, jpegs))   # what was sent, for --record-decisions
        return np.asarray(out["chunk"], np.float32), out["infer_ms"]


def smooth(chunk, fps, hz=3.0):
    """The station's 3 Hz zero-phase low-pass on the joints (grippers untouched)."""
    from scipy.signal import butter, filtfilt
    b, a = butter(2, hz / (fps / 2))
    out = chunk.copy()
    joints = [i for i in range(14) if i not in (6, 13)]
    out[:, joints] = filtfilt(b, a, chunk[:, joints], axis=0, padtype="odd", padlen=min(15, len(chunk) - 1))
    return out


# ---- modes ---------------------------------------------------------------------------------------------------------

def load_episode(data, episode):
    import glob
    import pandas as pd
    df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{data}/data/chunk-*/*.parquet"))], ignore_index=True)
    e = df[df.episode_index == episode].sort_values("frame_index")
    return np.stack(e["observation.state"].values), np.stack(e["action"].values)


def start_row(data):
    """The mean first action of the training episodes: where the station's Move to start pose goes."""
    import glob
    import pandas as pd
    df = pd.concat([pd.read_parquet(f, columns=["frame_index", "action"]) for f in sorted(glob.glob(f"{data}/data/chunk-*/*.parquet"))])
    return np.stack(df[df.frame_index == 0]["action"].values).mean(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["look", "replay", "policy", "script", "ideal", "fold", "ghost", "rerender", "spread"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default=str(HERE.parent / "dataset"), help="the teleop dataset's data/ and meta/ (l4/sync.sh)")
    ap.add_argument("--assets", default="benchmark/assets")
    ap.add_argument("--garment", default=RIG["shirt"]["garment_id"])
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--exec", type=int, default=25, help="steps of each 50-step chunk to run before asking again")
    ap.add_argument("--steps", type=int, default=10, help="pi0.5's flow-matching steps (10 as trained)")
    ap.add_argument("--no-smooth", action="store_true")
    ap.add_argument("--shirt-xy", type=float, nargs=2, default=RIG["shirt"]["centre_m"])
    ap.add_argument("--turns", type=int, default=3, help="quarter turns of the garment's template")
    ap.add_argument("--no-render", action="store_true", help="physics only: no Isaac, no video")
    ap.add_argument("--gpu", type=int, help="on a VM with several GPUs, the one this run takes for physics and cameras (nvidia-smi's number)")
    ap.add_argument("--yaw", type=float, default=0.0, help="turn the shirt this many degrees more, about its centre")
    ap.add_argument("--program", help="script: a fold program (a script run's program.json) naming the particles to take and lay onto")
    ap.add_argument("--pace", type=float, default=1.0, help="fold: 1 is the operator's speed")
    ap.add_argument("--lift", type=float, default=0.9, help="fold: how high the carry arcs, as a share of the carried distance")
    ap.add_argument("--folds", type=int, nargs="*", default=[0, 1, 2, 3, 4], help="fold: which folds of the plan to do")
    ap.add_argument("--side-inset", type=float, default=0.04, help="fold: how far inside the body's edge the side folds' lines run (m)")
    ap.add_argument("--slack", type=float, default=0.025, help="fold: lay each fold this far short of its mirror image (m)")
    ap.add_argument("--edge-pct", type=float, default=95, help="fold: the carried side's far edge is its particles beyond this percentile of distance from the line")
    ap.add_argument("--patch", type=float, default=0.02, help="ghost: the radius of cloth a hold takes (m)")
    ap.add_argument("--ghost-settle", type=float, default=4.0, help="ghost: seconds to let the cloth lie after the last fold")
    ap.add_argument("--holds", type=int, nargs=5, default=[2, 1, 1, 2, 1], help="ghost: how many holds make each of the five folds (the rig: 2 1 1 2 1)")
    ap.add_argument("--solver", choices=["style3d", "vbd"], default="style3d", help="ghost: the cloth solver (vbd: vbd_cloth.py)")
    ap.add_argument("--vbd", nargs="*", default=[], help="ghost --solver vbd: its numbers to override, as name=value (vbd_cloth.DEFAULTS)")
    ap.add_argument("--trace", type=int, help="fold: sketch this fold (0-4) every 8 frames into trace.jpg")
    ap.add_argument("--seeds", type=int, help="fold: how many particles a closing gripper may seed its hold from (ClothDojo: 4)")
    ap.add_argument("--cloth", nargs="*", default=[], help="ClothDojo cloth numbers to override, as name=value (e.g. self_contact_radius=0.001)")
    ap.add_argument("--substeps", type=int, help="physics steps per frame (10)")
    ap.add_argument("--wrist-turn", type=float)
    ap.add_argument("--save-trace", action="store_true", help="save trace.npz: every frame's cloth, bodies, joints and holds")
    ap.add_argument("--sparse", action="store_true", help="policy: draw the cameras only when the policy looks; no video")
    ap.add_argument("--record-decisions", action="store_true", help="policy: save what the policy saw and answered at each "
                    "decision (decisions/: its JPEGs, and decisions.npz: the step it looked at, its joints, the chunk), "
                    "for RL. With --save-trace, the cloth at that step is the trace's frame k")
    ap.add_argument("--task-suffix", default="", help="policy: text added to the task the policy is given")
    ap.add_argument("--source", nargs="+", help="rerender: the folder of a run made with --save-trace (stills take several)")
    ap.add_argument("--every", type=int, default=1, help="rerender: above 1, draw only every this-many-th frame, as JPEG stills")
    ap.add_argument("--film", action="store_true", help="rerender with --every: one <run>.mp4 per source in place of the stills, the three cameras side by side")
    ap.add_argument("--no-lossless", action="store_true", help="rerender: write only rerender.mp4, not each camera's lossless file")
    ap.add_argument("--passes", type=int, choices=[1, 2], default=2, help="render passes a frame: 2 as ClothDojo; 1 is about 30%% faster with the same pictures (#242)")
    ap.add_argument("--rig", default="rig.json", help="the rig file beside twin.py (rig_jeans.json: the jeans station)")
    ap.add_argument("--port", type=int, default=8801, help="policy: the model server on localhost (8802: Pi's bridge, tunnelled from the Mac)")
    ap.add_argument("--latency-steps", type=int, default=0, help="policy: ask for the next chunk this many steps before the running one ends and skip that many of the new one, as the station's continuous run does (4 for Pi's 0.12 s)")
    ap.add_argument("--crumple", type=int, help="start the garment as a heap: stood on end and dropped, with this seed")
    ap.add_argument("--crumple-style", choices=["pleats", "folded"], default="pleats", help="pleats: a rumpled strip; folded: the hem end thrown back over the waist end, askew")
    ap.add_argument("--drop", type=int, help="start the garment as a heap dropped from a height with this seed (hang_drop); drop.json says how it landed")
    ap.add_argument("--start-state", help="start the garment as another run left it: that run's log.npz (a --drop run made with look, so that every model starts from the same heap)")
    ap.add_argument("--start", help="a start file in sim/starts (without .json): the garment's lie and the arms' pose, copied from the rig (overrides --crumple)")
    ap.add_argument("--press", type=float, default=0.004, help="spread: how far below the cloth's top the fingertips shut (m)")
    ap.add_argument("--edge-pinch", action="store_true", help="spread: a grasp at the garment's edge takes the top layer alone (a finger slid under the edge)")
    ap.add_argument("--tol", type=float, default=0.04, help="spread: a particle this near its place is left alone (m)")
    ap.add_argument("--save-cloth", type=int, default=0, help="spread: keep the cloth's particles every this many frames, in cloth.npz (0.1 mm), for another renderer")
    ap.add_argument("--no-pin", action="store_true", help="never pin cloth to a closing gripper: the jaws hold it by Newton's contact and friction alone, and can miss or slip")
    ap.add_argument("--vary", type=int, help="draw this episode's cameras, table height, cloth, start pose, look and arm bases from this seed (draw_variation)")
    ap.add_argument("--finger-effort", type=float, help="the most force a gripper motor may apply, N (ClothDojo's is 30; FabricBench uses 6)")
    ap.add_argument("--finger-mu", type=float, help="cloth-on-finger friction (ClothDojo's is 0.6; FabricBench uses 1.1)")
    ap.add_argument("--fb-contact", action="store_true", help="FabricBench's cloth-on-finger contact (needs its patched Newton in $FB_NEWTON, default ~/fbport; not in this repo)")
    ap.add_argument("--two-way", action="store_true", help="cloth contact pushes back on the arms, so a force-limited gripper can be held open by what it squeezes")
    ap.add_argument("--settle", type=float, default=1.0, help="seconds for the cloth to come to rest before the run (4 with --crumple)")
    a = ap.parse_args()
    if a.wrist_turn is not None: globals()["WRIST_TURN_DEG"] = a.wrist_turn
    if a.substeps: globals()["SUBSTEPS"] = a.substeps
    if a.no_pin and a.edge_pinch: ap.error("--edge-pinch drops particles from the pin, so it can't go with --no-pin")
    globals().update(NO_PIN=a.no_pin, FINGER_EFFORT=a.finger_effort, FINGER_MU=a.finger_mu, TWO_WAY=a.two_way)
    CLOTH.update(cloth_numbers(a.cloth))
    source = Path(a.source[0]) / "meta.json" if a.mode == "rerender" and a.source else None
    if source and source.exists() and "rig" in (run := json.loads(source.read_text())):
        # The run's own rig and draws, as it had them (table height, jeans, lenses, look, bases), so that a rerender
        # of a varied episode draws that episode. With several sources, the first one's.
        if run["args"].get("rig", "rig.json") != RIG_FILE: sys.exit(f"{source} ran with --rig {run['args'].get('rig')}: rerender it with the same")
        if a.vary is not None: sys.exit("rerender takes the source's own draws: leave out --vary")
        RIG.update(run["rig"]); VARY.update(run.get("vary") or {}); a.garment = run["args"]["garment"]
        globals()["OWN_STATION"] = True
        print("rerender: the rig and draws of", source.parent, "| vary seed", VARY.get("seed"), "| garment", a.garment, flush=True)
    if a.vary is not None:
        VARY.update(draw_variation(a.vary))
        if a.mode != "spread": del VARY["bases"]   # only the spreader's rule is told where the bases stand
        RIG["table_z_m"]["value"] += VARY["table_dz_m"]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    assets = Path(a.assets).resolve()
    fps = RIG["fps"]
    if "garment" in VARY and "garment_id" not in VARY and a.garment == RIG["shirt"]["garment_id"] and RIG["shirt"].get("texture"):   # this episode's pair of jeans
        pairs = sorted(p.parent.name for p in (assets / "garments/converted").glob(JEANS_LIBRARY + "*/variant.json"))   # jeans_library.py writes it last
        if not pairs: raise FileNotFoundError(f"--vary draws a pair of jeans and {assets} has none: run sim/jeans_library.py once, from ClothDojo's root")
        VARY["garment_id"] = a.garment = pairs[min(int(VARY["garment"] * len(pairs)), len(pairs) - 1)]
        VARY["garment_pool"] = len(pairs)   # a seed's pair depends on how many the VM has
        RIG["shirt"]["garment_id"], RIG["shirt"]["texture"]["file"] = a.garment, a.garment + ".png"

    # Isaac 5 works only on CUDA's first device, so a run on another GPU hides the rest from CUDA, as ClothDojo's own
    # export does. Warp and Newton then call it cuda:0. Isaac's renderer still counts the GPUs as nvidia-smi does.
    if a.gpu is not None: os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    app = None
    if not a.no_render:   # Isaac first: it must own the process before Warp and Newton load
        from clothdojo.rollout.isaac import isaac_application
        ctx = isaac_application(str(a.gpu or 0)); app = ctx.__enter__()
    if a.seeds:
        import clothdojo.sim.grasp as grasp_module
        grasp_module._ATTACH_SEED_COUNT, grasp_module._seeds_set = a.seeds, True
    rt = build(assets, a.garment)
    if a.mode in ("replay", "script") or a.mode == "look" and a.episode >= 0:
        states, actions = load_episode(a.data, max(a.episode, 0))
        first = states[0]
    elif a.mode == "spread":
        import spreader
        first = spreader.ready_row()
    elif a.mode == "rerender" and a.source:   # where the run's arms were in its first frame; the trace moves them after
        first = np.load(Path(a.source[0]) / "trace.npz")["state"][0]
    else:
        first = start_row(a.data)
    start = json.loads((HERE / "starts" / f"{a.start}.json").read_text()) if a.start else None
    if start and start.get("arms"): first = np.asarray(start["arms"], float)
    if VARY and a.mode != "rerender":   # a rerender's first row is the run's, already drawn
        first = np.array(first, float)
        first[[0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]] += VARY["arms_deg"]
    set_arms(rt, first)
    place_shirt(rt, assets, a.garment, a.shirt_xy, a.turns, a.yaw)
    goal = rt.state_0.particle_q.numpy() - ORIGIN          # the garment lying spread in its place, in the rig's frame
    if start: staged(rt, assets, a.garment, start)
    sim = Stepper(rt)
    if a.crumple is not None and not start: crumple(rt, a.crumple, np.add(a.shirt_xy, VARY.get("heap_shift_m", (0, 0))), a.crumple_style)
    if a.start_state:
        q = np.load(a.start_state)["particle_q"].astype(np.float32)[None]
        rt.restore_particles(q, np.zeros_like(q))
    elif a.drop is not None:
        # The arms wait above the table, where a falling garment drapes over them. They are folded back at their
        # bases while it falls, as an operator throws the jeans down before the arms come out, then take 2 s to reach
        # their first pose. A heap they touch on the way is pushed, as it would be.
        parked = np.array(first, float)
        parked[[0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]] = 0.0
        set_arms(rt, parked)
        landed = hang_drop(rt, a.drop, np.add(a.shirt_xy, VARY.get("heap_shift_m", (0, 0))) + (DROP_OUT_M, 0))
        for i in range(2 * fps): sim.step(parked + (np.asarray(first, float) - parked) * (i + 1) / (2 * fps))
    top = lambda: float(rt.state_0.particle_q.numpy()[:, 2].max() - ORIGIN[2] - RIG["table_z_m"]["value"]) * 100
    print(f"cloth top before settling {top():.1f} cm", flush=True)
    if a.mode != "rerender":   # a rerender draws a trace's cloth, not this one
        for _ in range(int((4.0 if (a.crumple is not None or a.drop is not None or start) and a.settle == 1.0 else a.settle) * fps)): sim.step(first)   # the cloth comes to rest
        print(f"cloth top after settling {top():.1f} cm", flush=True)
        if a.drop is not None and not a.start_state:
            (out / "drop.json").write_text(json.dumps(landed := heap_check(rt, landed), indent=1))
            print("drop:", landed, flush=True)
    cams = None if a.no_render else Cameras(app, rt, assets, a.garment, passes=a.passes)
    log = {"state": [], "action": [], "cloth_z_max": []}
    tracer = Trace(rt) if a.save_trace else None

    def record(action, video=None, images=None):
        log["state"].append(sim.state_row()); log["action"].append(np.asarray(action, np.float32))
        if tracer: tracer.add()
        log["cloth_z_max"].append(float(rt.state_0.particle_q.numpy()[:, 2].max() - ORIGIN[2] - RIG["table_z_m"]["value"]))
        if video is not None: video.add(images)

    t0 = time.time()
    if a.mode == "look":
        import cv2
        if cams is None: sys.exit("look needs the cameras")
        bq = rt.scene.robot.get_attribute("body_q", rt.state_0).numpy()[0, 0]
        (out / "bodies.json").write_text(json.dumps({"names": list(rt.scene.robot_profile.body_names), "body_q_xyz_quat_xyzw": bq.tolist(),
                                                      "state_row": sim.state_row().tolist()}))
        images = cams()
        (out / "cameras.json").write_text(json.dumps(cams.debug(), indent=1))
        for k, im in images.items(): cv2.imwrite(str(out / f"{k}.png"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(out / "look.jpg"), cv2.cvtColor(np.hstack([images[c] for c in CAMS]), cv2.COLOR_RGB2BGR))
    elif a.mode == "replay":
        video = None if a.no_render else Video(out / "replay.mp4", fps)
        for i, act in enumerate(actions):
            sim.step(act)
            record(act, video, cams() if cams else None)
            if i % 150 == 0: print(f"replay {i}/{len(actions)}  {time.time() - t0:.0f} s  cloth top {log['cloth_z_max'][-1] * 100:.1f} cm", flush=True)
        if video: video.close()
        err = np.abs(np.stack(log["state"]) - states[:len(log["state"])])
        print("replay: mean |sim state - real state| per column:", err.mean(0).round(2), flush=True)
    elif a.mode == "ideal":
        g = make_garment(assets, a.garment)
        q = (garment_to_rig(g, g.ideal_fold(), a.shirt_xy, a.yaw) + ORIGIN).astype(np.float32)[None]
        rt.restore_particles(q, np.zeros_like(q))
        table = RIG["table_z_m"]["value"]
        scores = {"placed": g.score(rt.state_0.particle_q.numpy() - ORIGIN, table)}
        video = None if a.no_render else Video(out / "ideal.mp4", fps)
        for i in range(5 * fps):
            sim.step(first)
            record(first, video, cams() if cams else None)
            if (i + 1) % fps == 0:
                scores[f"{(i + 1) // fps} s"] = g.score(rt.state_0.particle_q.numpy() - ORIGIN, table)
                print("ideal", (i + 1) // fps, "s", scores[f"{(i + 1) // fps} s"], flush=True)
        if video: video.close()
        (out / "ideal.json").write_text(json.dumps(scores, indent=1))
    elif a.mode == "fold":
        import cv2
        import folder
        import master
        table = RIG["table_z_m"]["value"]
        g = make_garment(assets, a.garment, a.side_inset)
        _, demo = load_episode(a.data, 20)          # the hand's angle at a grasp on the table, from the operator
        rot = {}
        for name, o in (("left", 0), ("right", 7)):
            f = [f for f, kind in master.events(demo[:, o + 6]) if kind == "close"][0]
            rot[name] = master.fk(np.radians(demo[f, o:o + 6]))
        m = folder.FoldMaster(g, first, rot, table, fps=fps, pace=a.pace, lift=a.lift, folds=tuple(a.folds), slack=a.slack, edge_pct=a.edge_pct)

        def cloth():
            return rt.state_0.particle_q.numpy() - ORIGIN

        def sketch(label):
            c, im = cloth(), np.full((360, 360, 3), 255, np.uint8)
            px = lambda p: (int(330 - (p[1] + 0.55) * 300), int(340 - (p[0] + 0.1) * 300))
            for p in c[::3]: cv2.circle(im, px(p), 1, (int(60 + 600 * max(p[2] - table, 0)),) * 2 + (90,), -1)
            for key, colour in (("collar", (0, 0, 255)), ("hem_left", (255, 0, 0)), ("hem_right", (255, 0, 0)),
                                ("armpit_left", (0, 160, 0)), ("armpit_right", (0, 160, 0))):
                cv2.circle(im, px(g.where(c, key)), 4, colour, -1)
            row = sim.state_row()
            for name, colour in (("left", (255, 0, 255)), ("right", (0, 140, 255))):       # the pinch points: filled when shut
                arm = m.arms[name]
                tip = master.fk(np.radians(row[arm["o"]:arm["o"] + 6]))[:3, 3] + arm["base"]
                cv2.circle(im, px(tip), 7, colour, 2 if row[arm["o"] + 6] > 0.08 else -1)
                cv2.putText(im, f"{(tip[2] - table) * 100:.0f}", (px(tip)[0] + 9, px(tip)[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.4, colour, 1)
            cv2.putText(im, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            return im

        trace = []
        video = None if a.no_render else Video(out / "fold.mp4", fps)
        tiles, k, worst_ik, i = [sketch("start")], -1, 0.0, 0
        while not m.done and i < 90 * fps:
            act = m.step(cloth())
            if m.done: break
            if m.k != k:
                if k >= 0: tiles.append(sketch(f"after {m.log[k]['fold']}"))
                k = m.k
            sim.step(act)
            if a.trace is not None and m.k == a.trace and i % 8 == 0 and len(trace) < 40:
                trace.append(sketch(f"{i / fps:.1f}s pins {rt.grasp.pin_count.numpy()[0].tolist()}"))
            m.note_pins(rt.grasp.pin_count.numpy()[0])
            worst_ik = max(worst_ik, m.ik_err)
            record(act, video, cams() if cams else None)
            i += 1
            if i % 150 == 0: print(f"fold {i}  {time.time() - t0:.0f} s  fold {m.k + 1}  cloth top {log['cloth_z_max'][-1] * 100:.1f} cm  ik {m.ik_err * 1000:.1f} mm", flush=True)
        for _ in range(2 * fps):                       # let the cloth come to rest
            sim.step(act)
            record(act, video, cams() if cams else None)
        if video: video.close()
        tiles.append(sketch("end"))
        score = g.score(cloth(), table)
        if trace:
            while len(trace) % 8: trace.append(np.full((360, 360, 3), 255, np.uint8))
            cv2.imwrite(str(out / "trace.jpg"), np.vstack([np.hstack(trace[j:j + 8]) for j in range(0, len(trace), 8)]))
        while len(tiles) % 7: tiles.append(np.full((360, 360, 3), 255, np.uint8))
        cv2.imwrite(str(out / "events.jpg"), np.vstack([np.hstack(tiles[j:j + 7]) for j in range(0, len(tiles), 7)]))
        (out / "fold.json").write_text(json.dumps({"shirt_xy": list(a.shirt_xy), "yaw_deg": a.yaw, "seconds": round(i / fps, 1),
                                                    "worst_ik_mm": round(worst_ik * 1000, 1), "score": score, "plan": m.log}, indent=1))
        for e in m.log:
            print("  ", e["fold"], {arm: {k: r[k] for k in ("carry_m", "particles", "held", "missed_m", "ik_mm") if k in r} for arm, r in e["arms"].items()}, flush=True)
        print(f"fold: {i / fps:.1f} s, worst ik {worst_ik * 1000:.1f} mm, score", score, flush=True)
    elif a.mode == "ghost":
        # The five folds with no arms (ghost.py): the arms stay at the start pose, the cloth steps alone, and the held
        # patches follow the folder's arcs through ClothDojo's own kinematic patch, moved at every physics step.
        import clothdojo.sim.grasp as grasp_module
        import ghost
        sys.path.insert(0, str(HERE.parent / "rl"))
        import reward
        table = RIG["table_z_m"]["value"]
        g = make_garment(assets, a.garment, a.side_inset)
        m = ghost.GhostFolder(g, table, pace=a.pace, lift=a.lift, slack=a.slack, edge_pct=a.edge_pct, patch_m=a.patch, folds=tuple(a.folds), holds=a.holds)
        cap = grasp_module.StaticParticlePatch.capacity = 4096
        patch = grasp_module.StaticParticlePatch(rt.scene)
        check = reward.FoldCheck(g, table, fps=fps)
        vbd = None
        if a.solver == "vbd":           # the same cloth, from where Style3D left it lying, in a model of its own
            import vbd_cloth
            from clothdojo.sim.cloth import load_garment_mesh
            mesh = garment_mesh(assets, a.garment)
            worn_cm = load_garment_mesh(assets / "garments/converted" / a.garment / f"{a.garment}.usdc")[0]
            vbd = vbd_cloth.VbdCloth(worn_cm * 0.01 * mesh["shirt_scale"], mesh["triangles"], rt.state_0.particle_q.numpy() - ORIGIN,
                                     table, fps, SUBSTEPS, **{k: float(v) for k, v in (item.split("=") for item in a.vbd)})
            for _ in range(2 * fps): vbd.step(lambda s: None)

        def cloth():
            return vbd.cloth() if vbd else rt.state_0.particle_q.numpy() - ORIGIN

        def hold(t):
            held = m.pins(t)
            if held is None: return patch.disable()
            n = len(held[0])
            pins, targets = np.full((1, cap), -1, np.int32), np.zeros((1, cap, 3), np.float32)
            pins[0, :n], targets[0, :n] = held[0], held[1] + ORIGIN
            patch.pin_count.assign(np.array([n], np.int32)); patch.pins.assign(pins); patch.targets.assign(targets)
            patch.enabled.assign(np.ones(1, np.int32))

        def frame(i, pins):
            if vbd:
                vbd.step(lambda s: m.pins((i + (s + 1) / SUBSTEPS) / fps))
                if cams or tracer:                             # the cameras and the trace read ClothDojo's state
                    q = (vbd.cloth() + ORIGIN).astype(np.float32)[None]
                    rt.restore_particles(q, np.zeros_like(q))
            else:
                rt.cloth.rebuild_bvh(rt.state_0)
                for s in range(SUBSTEPS):
                    hold((i + (s + 1) / SUBSTEPS) / fps)
                    rt._step_cloth(1 / fps / SUBSTEPS, static_patch=patch)
            record(first, video, cams() if cams else None)
            c = cloth()
            check.step(c, pins, [0.0 if n else 1.0 for n in pins])
            return c

        video = None if a.no_render else Video(out / "ghost.mp4", fps)
        c, i, k = cloth(), 0, -1
        report = {"shirt_xy": list(a.shirt_xy), "yaw_deg": a.yaw, "cloth": CLOTH, "substeps": SUBSTEPS, "solver": a.solver, "holds": a.holds,
                  "vbd": vbd.options if vbd else None, "start": check.final_measures(c)}
        print(f"at rest: top of the cloth {1000 * (c[:, 2].max() - table):.0f} mm above the table, {report['start']}", flush=True)
        def burst(c):
            if np.isfinite(c).all(): return False
            print(f"burst: the cloth is not finite at {i / fps:.2f} s, in fold {m.k + 1}, {int((~np.isfinite(c).all(1)).sum())} particles", flush=True)
            return True

        while not m.done and i < 120 * fps:
            pins = m.update(i / fps, c)
            last, c = c, frame(i, pins); i += 1
            if burst(c): break
            if m.k != k:
                k = m.k
                print(f"fold {k + 1}: {m.log[-1]}  top {1000 * (c[:, 2].max() - table):.0f} mm  ({time.time() - t0:.0f} s)", flush=True)
        for j in range(int(a.ghost_settle * fps) if np.isfinite(c).all() else 0):
            last, c = c, frame(i, [0, 0]); i += 1
            if burst(c): break
            if (j + 1) % (5 * fps) == 0:
                print(f"settling {(j + 1) // fps} s: top {1000 * (c[:, 2].max() - table):.0f} mm", flush=True)
        if video: video.close()
        if not np.isfinite(c).all():
            (out / "check.json").write_text(json.dumps({**report, "plan": m.log, "burst_s": round(i / fps, 2), "success": False}, indent=1))
            np.save(out / "before_burst.npy", last.astype(np.float32))
            for p in STATION_COPIES: shutil.rmtree(p, ignore_errors=True)
            print("end: burst", flush=True); print("TWIN_DONE", flush=True); os._exit(1)
        if vbd:     # log.npz saves ClothDojo's state, which frame() fills only for the cameras or a trace
            q = (c + ORIGIN).astype(np.float32)[None]
            rt.restore_particles(q, np.zeros_like(q))
        report.update(plan=m.log, top_mm=round(1000 * float(c[:, 2].max() - table), 1), **check.summary(c))
        (out / "check.json").write_text(json.dumps(report, indent=1))
        print(f"end: folded {report['success']}, {report['folds_done']} of {report['of']} folds, passes final {report['passes_final']}, "
              f"top {report['top_mm']} mm, {report['measured_end']}", flush=True)
    elif a.mode == "spread":
        import cv2
        table = RIG["table_z_m"]["value"]
        template = np.load(assets.parent / "conditions/rgb-fold/templates" / f"{a.garment}.npz")["particle_q"]

        def cloth():
            return rt.state_0.particle_q.numpy() - ORIGIN

        def pins():   # the particles each gripper holds now: left, right
            n, ids = rt.grasp.pin_count.numpy()[0], rt.grasp.pins.numpy()[0]
            return [ids[s, :n[s]] for s in (0, 1)]

        def keep(side, want):   # leave only these particles in a gripper's pin
            n, ids, loc = rt.grasp.pin_count.numpy(), rt.grasp.pins.numpy(), rt.grasp.pin_local.numpy()
            k = int(n[0, side]); m = np.isin(ids[0, side, :k], want); j = int(m.sum())
            ids[0, side, :j], loc[0, side, :j] = ids[0, side, :k][m], loc[0, side, :k][m]
            ids[0, side, j:] = -1; n[0, side] = j
            rt.grasp.pins.assign(ids); rt.grasp.pin_local.assign(loc); rt.grasp.pin_count.assign(n)

        jeans = spreader.Jeans(template, goal)
        m = spreader.Spreader(jeans, first, table, bases=bases(), fps=fps, pace=a.pace, press=a.press, tol=a.tol, pins=pins, state=sim.state_row, keep=keep if a.edge_pinch else None, friction=NO_PIN)

        def sketch(label):   # from above: the goal in grey, the cloth by height, each arm's grasp and where it carries to
            c, im = cloth(), np.full((360, 420, 3), 255, np.uint8)
            px = lambda p: (int(210 - p[1] * 300), int(340 - (p[0] + 0.1) * 300))
            for p in goal[::4]: cv2.circle(im, px(p), 1, (215, 215, 215), -1)
            for p in c[::3]: cv2.circle(im, px(p), 1, (int(60 + 600 * max(p[2] - table, 0)),) * 2 + (90,), -1)
            if m.log and "after" not in m.log[-1]:
                for name, colour in (("left", (255, 0, 255)), ("right", (0, 140, 255))):
                    rec = m.log[-1]["arms"].get(name)
                    if rec: cv2.arrowedLine(im, px(rec["from"]), px(rec["to"]), colour, 2, tipLength=0.15)
            cv2.putText(im, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
            return im

        kept, start_score = [], jeans.score(cloth())
        video = None if a.no_render else Video(out / "spread.mp4", fps)
        tiles, k, worst_ik, i, act = [sketch(f"start {start_score['coverage']:.0%}")], 0, 0.0, 0, first
        while not m.done and i < a.seconds * fps:
            act = m.step(cloth())
            if m.done: break
            if len(m.log) != k:
                k = len(m.log)
                tiles.append(sketch(f"move {k}: {m.log[-1]['before']['coverage']:.0%}"))
            sim.step(act)
            worst_ik = max(worst_ik, m.ik_err)
            record(act, video, cams() if cams else None)
            if a.save_cloth and i % a.save_cloth == 0: kept.append(np.round(cloth() * 1e4).astype(np.int16))
            i += 1
            if i % 150 == 0: print(f"spread {i}  {time.time() - t0:.0f} s  move {len(m.log)}  {jeans.score(cloth())}  ik {m.ik_err * 1000:.1f} mm", flush=True)
        for _ in range(fps):                           # let the cloth come to rest
            sim.step(act)
            record(act, video, cams() if cams else None)
        if video: video.close()
        score = jeans.score(cloth())
        tiles.append(sketch(f"end {score['coverage']:.0%}"))
        while len(tiles) % 6: tiles.append(np.full((360, 420, 3), 255, np.uint8))
        cv2.imwrite(str(out / "events.jpg"), np.vstack([np.hstack(tiles[n:n + 6]) for n in range(0, len(tiles), 6)]))
        if kept: np.savez_compressed(out / "cloth.npz", particle_q_rig_0p1mm=np.stack(kept), every=a.save_cloth, fps=fps)
        (out / "spread.json").write_text(json.dumps({"seconds": round(i / fps, 1), "finished": bool(m.flat), "worst_ik_mm": round(worst_ik * 1000, 1),
                                                      "start": start_score, "end": score, "moves": m.log}, indent=1, default=float))
        for e in m.log:
            print("  move", e["move"], e["before"]["coverage"], "->", e.get("after", {}).get("coverage"),
                  {arm: {x: r[x] for x in ("uv", "carry_m", "rim", "held", "dropped", "other_layer", "let_go", "slipped_mm", "reach_m", "pinch_off_mm", "pinch_up_mm", "missed_m", "ik_mm") if x in r} for arm, r in e["arms"].items()}, flush=True)
        print(f"spread: {i / fps:.1f} s, {len(m.log)} moves, finished {m.flat}, worst ik {worst_ik * 1000:.1f} mm, start {start_score} end {score}", flush=True)
    elif a.mode == "script":
        import cv2
        import master
        table = RIG["table_z_m"]["value"]

        def cloth():   # the cloth's particles in the rig's frame
            return rt.state_0.particle_q.numpy() - ORIGIN

        boxes = json.loads((HERE / "demo_shirts.json").read_text())["episodes"]
        program = json.loads(Path(a.program).read_text()) if a.program else None
        m = master.Master(actions, boxes[str(a.episode)], sim_half_spacing=bases()[0][1], table_z=table, program=program)
        c0 = cloth(); m.start(c0)
        flat = master.fold_score(c0, 1.0, table)["coverage"]
        video = None if a.no_render else Video(out / "script.mp4", fps)
        marks, tiles = {f for arm in m.arms for f, _ in arm["events"]}, []
        for i in range(len(actions)):
            act = m.step(i, cloth())
            sim.step(act)
            record(act, video, cams() if cams else None)
            if i in marks and len(tiles) < 32:   # a top-down sketch at every gripper event: cloth, and both pinch points
                c, im = cloth(), np.full((360, 360, 3), 255, np.uint8)
                px = lambda p: (int(330 - (p[1] + 0.55) * 300), int(340 - (p[0] + 0.1) * 300))
                for p in c[::3]: cv2.circle(im, px(p), 1, (int(60 + 600 * max(p[2] - table, 0)),) * 2 + (90,), -1)
                row = sim.state_row()
                for arm, colour in zip(m.arms, ((255, 0, 255), (0, 140, 255))):
                    tip = master.fk(np.radians(row[arm["o"]:arm["o"] + 6]))[:3, 3] + arm["base_sim"]
                    cv2.circle(im, px(tip), 6, colour, 2 if row[arm["o"] + 6] > master.SHUT else -1)
                cv2.putText(im, f"{i / fps:.1f}s", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1); tiles.append(im)
            if i % 150 == 0: print(f"script {i}/{len(actions)}  {time.time() - t0:.0f} s  cloth top {log['cloth_z_max'][-1] * 100:.1f} cm  ik {m.ik_err * 1000:.1f} mm", flush=True)
        if video: video.close()
        for _ in range(fps): sim.step(act)   # let the cloth come to rest
        score = master.fold_score(cloth(), flat, table)
        while len(tiles) % 8: tiles.append(np.full((360, 360, 3), 255, np.uint8))
        cv2.imwrite(str(out / "events.jpg"), np.vstack([np.hstack(tiles[k:k + 8]) for k in range(0, len(tiles), 8)]))
        (out / "program.json").write_text(json.dumps(m.learned()))
        (out / "script.json").write_text(json.dumps({"episode": a.episode, "score": score, "plans": m.report()}, indent=1))
        print("script: fold score", score, flush=True)
    elif a.mode == "rerender":
        if cams is None or not a.source: sys.exit("rerender needs the cameras and --source")
        if a.every > 1:      # stills: every a.every-th frame of each camera and the last, as <run>_<frame>_<camera>.jpg
            import cv2
            for src in a.source:
                t = np.load(Path(src) / "trace.npz")
                cloth = Trace.cloth_xyz(t)
                film = Video(out / f"{Path(src).name}.mp4", fps / a.every) if a.film else None   # plays in real time
                for i in sorted({*range(0, len(cloth), a.every), len(cloth) - 1}):
                    images = cams(Trace.frame(t, cloth, i))
                    if film: film.add(images); continue
                    for name, im in images.items():
                        cv2.imwrite(str(out / f"{Path(src).name}_{i:05d}_{name}.jpg"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
                if film: film.close()
                print("film of" if film else "stills of", src, f"{time.time() - t0:.0f} s", flush=True)
        else:
            t = np.load(Path(a.source[0]) / "trace.npz")
            cloth = Trace.cloth_xyz(t)
            video, files = Video(out / "rerender.mp4", fps), None if a.no_lossless else CameraFiles(out, fps)
            for i in range(len(cloth)):
                images = cams(Trace.frame(t, cloth, i))
                video.add(images)
                if files: files.add(images)
                if i % 150 == 0: print(f"rerender {i}/{len(cloth)}  {time.time() - t0:.0f} s", flush=True)
            video.close()
            if files: files.close()
            print(f"rerender: {len(cloth)} frames in {time.time() - t0:.1f} s, {1000 * (time.time() - t0) / len(cloth):.0f} ms a frame", flush=True)
    else:
        policy = Pi05(port=a.port, steps=a.steps)
        video = None if a.sparse else Video(out / "policy.mp4", fps)
        n, infer = int(a.seconds * fps), []
        images = cams()
        seen, skip, seen_k, decisions = (images, sim.state_row()), 0, 0, []
        while len(log["state"]) < n:
            chunk, ms = policy.chunk(*seen, RIG["task"] + a.task_suffix)
            infer.append(ms)
            if a.record_decisions:   # k: frames recorded before the policy looked, so the trace's frame k is what it saw
                decisions.append({"k": seen_k, "state": np.asarray(seen[1], np.float32), "chunk": chunk.copy(),
                                  "skip": skip, "jpegs": policy.jpegs})
            if not a.no_smooth: chunk = smooth(chunk, fps)
            steps = chunk[skip:a.exec]
            for i, act in enumerate(steps):
                sim.step(act)
                look = i == len(steps) - 1 - a.latency_steps    # the frame the next chunk is predicted from
                if video or look: images = cams()                # --sparse: the cameras only when the policy looks
                record(act, video, images)
                if look: seen, seen_k = (images, sim.state_row()), len(log["state"])
            skip = a.latency_steps
            k = len(log["state"])
            print(f"policy {k}/{n}  {time.time() - t0:.0f} s  infer {ms} ms  cloth top {log['cloth_z_max'][-1] * 100:.1f} cm  "
                  f"grip {log['action'][-1][[6, 13]].round(2)}", flush=True)
        if video: video.close()
        print(f"policy: median inference {np.median(infer):.0f} ms", flush=True)
        if decisions:
            folder = out / "decisions"; folder.mkdir(exist_ok=True)
            for i, d in enumerate(decisions):
                for key, jpeg in d["jpegs"].items(): (folder / f"{i:03d}_{key.rsplit('.', 1)[-1]}.jpg").write_bytes(jpeg)
            np.savez_compressed(out / "decisions.npz", k=np.array([d["k"] for d in decisions]),
                                state=np.stack([d["state"] for d in decisions]), chunk=np.stack([d["chunk"] for d in decisions]),
                                skip=np.array([d["skip"] for d in decisions]), infer_ms=np.asarray(infer),
                                cam_keys=np.array(policy.info["cam_keys"]))
    np.savez_compressed(out / "log.npz", **{k: np.asarray(v) for k, v in log.items()},
                        particle_q=rt.state_0.particle_q.numpy())
    if tracer and tracer.cloth:
        tracer.save(out / "trace.npz", state=np.asarray(log["state"]), action=np.asarray(log["action"]),
                    table_z=RIG["table_z_m"]["value"], open_value=RIG["gripper"]["open_value"], **garment_mesh(assets, a.garment))
    (out / "meta.json").write_text(json.dumps({"mode": a.mode, "args": vars(a), "vary": VARY, "rig": RIG, "wall_s": round(time.time() - t0, 1),
                                               "steps": len(log["state"])}, indent=1))
    for p in STATION_COPIES: shutil.rmtree(p, ignore_errors=True)
    print("TWIN_DONE", flush=True)
    sys.stdout.flush()
    os._exit(0)   # Isaac 5.0's own shutdown can hang (ClothDojo does the same)


if __name__ == "__main__":
    main()
