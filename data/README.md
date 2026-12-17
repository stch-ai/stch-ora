# The dataset

[`stch-ai/piper_spread_jeans_94`](https://huggingface.co/datasets/stch-ai/piper_spread_jeans_94) on Hugging Face
(private for now: we plan to make it public shortly; ask us for access meanwhile).

LeRobot v3 format, 94 episodes, 184,789 frames, 30 fps, about 1.7 hours. One task: `Spread the jeans`.

| Feature | Shape | Notes |
| --- | --- | --- |
| `observation.images.cam_high` | 480 × 640 × 3 | overhead, looking down at the table |
| `observation.images.cam_left_wrist` | 480 × 640 × 3 | on the left gripper |
| `observation.images.cam_right_wrist` | 480 × 640 × 3 | on the right gripper |
| `observation.state` | 14 | `left_joint_1..6`, `left_gripper_closed`, `right_joint_1..6`, `right_gripper_closed` (radians; gripper in the recording's units) |
| `action` | 14 | the leader arms' joint targets, same layout |

## Where the episodes come from

Recorded by teleoperation with leader arms on two AgileX Piper arms, then merged in this order:

| Episodes | Session |
| --- | --- |
| 0–19 | first recording session |
| 20–50 | second session |
| 51–72 | third session |
| 73–93 | two rounds of DAgger corrections: the operator took over from a fine-tuned π0.7 when it failed and finished the spread by hand; only the corrections are recorded |

## Split

All models in our comparison trained on the same **88 episodes** and held out **42, 44, 48, 52, 81 and 83**.
