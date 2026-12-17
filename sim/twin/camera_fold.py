"""Compare a scripted suffix and #188's RGB policy from one released A1 trace frame.

Run from the ClothDojo checkout with #188's llm/ on PYTHONPATH. The handoff is
reconstructed at the trace's 0.1 mm precision. Both controllers start with zero
velocities. Select a frame at rest with open jaws and no pins.

script replays the saved actions. replan, inner-hem and match-hem plan fold four anew.
camera gives Astra 40 decisions per fold. After a claimed clean fourth fold,
inspect after-4.jpg and write "continue" to stage4-review.txt within five minutes
to run fold five. Any other decision ends the rollout and saves the suffix.

Example (from the VM's ClothDojo checkout, with this script beside twin.py):
    PYTHONPATH=. .venv/bin/python /path/to/sim/camera_fold.py camera \
        --source /path/to/astra-sleeves-A1 --out /path/to/new-run
"""
import argparse
import hashlib
import importlib.util
import json
import os
import time
from pathlib import Path

import numpy as np
import twin

FPS = twin.RIG["fps"]
ARM = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
JAW = [6, 13]


def agent_state(row):
    joints, openings = twin.to_sim(row)
    state = np.empty(14, dtype=np.float32)
    state[ARM], state[JAW] = joints, openings
    return state


def camera_policy(assets, out, bridge, stage):
    from llm import agent, pose
    from llm.kinematics import Piper

    cfg = twin.RIG
    table = float(twin.ORIGIN[2] + cfg["table_z_m"]["value"])
    pose.MIN_Z = table - 0.005
    agent.CONTROL_HZ = FPS
    agent.GRIPPER_DWELL_STEP = 1 / (0.4 * FPS)
    policy = agent.Agent(dict(model="gpt-6.2-astra", bridge=bridge, max_calls=40,
                              episode_steps=1800, log_dir=str(out / f"calls-{stage}"),
                              done_tool=True, max_joint_step=1/FPS, release_joint_step=2.5/FPS), Piper(assets))
    # The benchmark's stock prompt describes a different camera, garment, table,
    # release window and fold order. Supply this twin's calibration instead.
    camera = twin.head_camera_matrix()
    focal = cfg["head_camera"]["focal_px"]
    refs = []
    for x in (0.26, 0.40, 0.54, 0.68):
        for y in (-0.18, 0., 0.18):
            p = camera[:3, :3].T @ (np.array([x, y, table]) - camera[:3, 3])
            refs.append(f"({x:.2f},{y:.2f}):({320-focal*p[0]/p[2]:.0f},{240+focal*p[1]/p[2]:.0f})")
    policy.system = (
        "You control two SIMULATED Pipers through move_eef, using three RGB cameras. "
        "Respond with exactly one tool call per turn. World +x is away from the bases, +y toward "
        f"the left base. Bases are (0.25,+/-0.30,0.80), tabletop z={table:.3f} m. "
        "Positions are world-frame pinch points in metres. Unspecified pose angles are flexible. "
        "Jaws 0=shut, 1=open. A gripper pins nearby material within 2 cm on closure and "
        "releases at 0.25 opening. A move with a wider gripper releases on departure. "
        "Clear the cloth after release and inspect it at rest. You may regrasp and repair. "
        "Call done only after visually verifying the requested fold with both grippers open and clear. "
        "Give up if you cannot achieve it. Fixed overhead calibration, world (x,y) at tabletop "
        "to pixel (u,v) in the 640x480 image: " + " ".join(refs))
    policy.scoring = "The entire carried edge must lie aligned and flat, including the middle. Bunching or an open flap is a failure."
    policy.reset(0)
    return policy


def main():
    import cv2
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("controller", choices=["script", "camera", "replan", "inner-hem", "match-hem"])
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--handoff", type=int, default=698)
    ap.add_argument("--stage4-end", type=int, default=920)
    ap.add_argument("--bridge", default="http://127.0.0.1:18376")
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    source = np.load(args.source / "trace.npz")
    idx = args.handoff
    if np.any(source["pins"][idx]) or min(twin.opening(source["state"][idx,JAW])) < 0.5:
        raise ValueError("handoff must be released with both grippers open")
    q = source["cloth_first"].astype(np.int32) + source["cloth_step"][:idx].sum(axis=0, dtype=np.int32)
    q = (q * float(source["unit"])).astype(np.float32)
    joint = source["joint_q"][idx]
    del source  # the prefix is archived separately
    params = json.loads((args.source / "meta.json").read_text())["args"]
    twin.SUBSTEPS = params["substeps"]
    twin.CLOTH.update(twin.cloth_numbers(params["cloth"]))
    from clothdojo.rollout.isaac import isaac_application
    ctx = isaac_application("0")
    app = ctx.__enter__()
    assets = Path(params["assets"]).resolve()
    garment = params["garment"]
    rt = twin.build(assets, garment)
    rt.restore_rigid_state(joint, np.zeros(rt.model.joint_dof_count, dtype=np.float32))
    rt.restore_particles(q[None], np.zeros_like(q)[None])
    sim = twin.Stepper(rt)
    cams = twin.Cameras(app, rt, assets, garment)
    tracer = twin.Trace(rt)
    states, actions = [], []
    handoff = hashlib.sha256(rt.state_0.particle_q.numpy().tobytes() + rt.state_0.joint_q.numpy().tobytes()).hexdigest()
    record = dict(source=str(args.source), frame=idx, handoff_sha256=handoff,
                  controller=args.controller, substeps=twin.SUBSTEPS, cloth=params["cloth"], stages={})
    def report():
        (out / "result.json").write_text(json.dumps(record, indent=2))
    report()
    def still(label):
        images = cams()
        cv2.imwrite(str(out / f"{label}.jpg"), cv2.cvtColor(images["cam_high"], cv2.COLOR_RGB2BGR))
        return images
    still("handoff")
    def step(row):
        sim.step(row)
        states.append(sim.state_row())
        actions.append(row.copy())
        tracer.add()
    instructions = {4: "Fold 4 only: with the sleeves already tucked, fold the edge nearest the bases (+x is away) forward over the far half. Use both ends of the near edge, keep the middle straight and lay the hem along the far edge. Leave a long strip running left-right.",
                    5: "Fold 5 only: bring the right half of the strip over its left half. Align corners and edges and leave a compact flat packet."}
    saved = np.load(args.source / "trace.npz")["action"]
    stages = (4,) if args.controller in {"replan", "inner-hem", "match-hem"} else (4, 5)
    for stage in stages:
        before = len(actions)
        if args.controller == "script":
            start, end = (idx + 1, args.stage4_end + 1) if stage == 4 else (args.stage4_end + 1, len(saved))
            for row in saved[start:end]:
                step(row)
            outcome = "scripted actions completed"
        elif args.controller in {"replan", "inner-hem", "match-hem"}:
            # Isaac changes sys.path. Load the controller staged with this runner,
            # even when the archived source also includes a crease_fold.py.
            controller_path = Path(__file__).resolve().with_name("crease_fold.py")
            spec = importlib.util.spec_from_file_location("trial_crease_fold", controller_path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            CreaseFolder = module.CreaseFolder
            record["controller_sha256"] = hashlib.sha256(controller_path.read_bytes()).hexdigest()
            if not hasattr(CreaseFolder, "match_hem_landing"):
                raise RuntimeError(f"incorrect scripted controller at {controller_path}")
            import master
            _, demo = twin.load_episode(params["data"], 20)
            rot = {}
            for arm, offset in (("left", 0), ("right", 7)):
                close = next(i for i, event in master.events(demo[:, offset+6]) if event == "close")
                rot[arm] = master.fk(np.radians(demo[close, offset:offset+6]))
            folder = CreaseFolder(twin.make_garment(assets, garment), saved[0], rot,
                                  twin.RIG["table_z_m"]["value"], folds=(3,))
            folder.inner_hem_grasps = args.controller == "inner-hem"
            folder.match_hem_landing = args.controller == "match-hem"
            # The archive hands over with the jaws already open.
            for arm in folder.arms.values():
                arm["grip"] = saved[idx, arm["o"]+6]
            for _ in range(30 * FPS):
                row = folder.step(rt.state_0.particle_q.numpy() - twin.ORIGIN)
                if folder.done:
                    break
                step(row)
                folder.note_pins(rt.grasp.pin_count.numpy()[0])
            if not folder.done:
                raise RuntimeError("script exceeded 30 seconds on fold four")
            record["plan"] = folder.log
            outcome = "scripted fold complete"
        else:
            policy = camera_policy(assets, out, args.bridge, stage)
            while policy.ended is None:
                rows = policy.step(agent_state(sim.state_row()), cams(), instructions[stage])
                for row in rows:
                    step(twin.to_row(row[ARM], row[JAW]))
            outcome = policy.ended
        for _ in range(2 * FPS):
            step(actions[-1])
        still(f"after-{stage}")
        pins = rt.grasp.pin_count.numpy()[0].tolist()
        record["stages"][stage] = dict(start=before, end=len(actions), outcome=outcome,
                                      pins=pins, jaw_openings=twin.opening(states[-1][JAW]).tolist())
        report()
        print(f"stage {stage}: {record['stages'][stage]}", flush=True)
        if args.controller == "camera" and (outcome != "done" or any(pins) or min(twin.opening(states[-1][JAW])) < 0.25):
            break
        if stage == 4 and args.controller == "camera":
            # Physics remains paused during review. An explicit continue is required.
            decision = out / "stage4-review.txt"
            for _ in range(300):
                if decision.is_file():
                    break
                time.sleep(1)
            review = decision.read_text().strip() if decision.is_file() else "review timed out"
            record["stage4_review"] = review
            report()
            if review != "continue":
                break
    tracer.save(out / "trace.npz", state=np.asarray(states), action=np.asarray(actions),
                table_z=twin.RIG["table_z_m"]["value"], open_value=twin.RIG["gripper"]["open_value"],
                **twin.garment_mesh(assets, garment))
    # Render from the recorded states, with no additional physics.
    t = np.load(out / "trace.npz")
    cloth = twin.Trace.cloth_xyz(t)
    video = twin.Video(out / "fold.mp4", FPS / 6)
    for i in sorted({*range(0, len(actions), 6), len(actions)-1}):
        video.add(cams(twin.Trace.frame(t, cloth, i)))
    video.close()
    print("CAMERA_FOLD_DONE", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
