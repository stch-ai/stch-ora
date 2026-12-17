# Ora fine-tuned on a two-Piper jeans-spreading task

We fine-tuned Amazon FAR's [Ora](https://ora-omni.github.io/) (9B, `lerobot/ora`) on 88 teleoperated episodes of two
AgileX Piper arms spreading a pair of jeans flat, with LeRobot's draft
[PR #5763](https://github.com/huggingface/lerobot/pull/5763). We then scored it in a simulated twin of the station on
the same frozen start states we used for π0.5, DM0.5 and a hosted π0.7. This repository has our code, the exact
settings, the results and our reading notes, so others can reproduce the run or tell us what we got wrong.

**Status, 17 December 2026: Ora does not spread the jeans in our twin.** It raises coverage a little from every start
(by 2 to 10 points) but finishes none, and more training did not help: checkpoints 500, 1,500 and 2,500 end within
a few points of each other. π0.5 fine-tuned on the same episodes spreads 3 of 9, and a hosted π0.7 4 of 9. See [Results](#results) and
[What we'd like reviewed](#what-wed-like-reviewed).

## The task

Two Piper arms (6 joints + gripper each) face a table with a pair of jeans dropped in a heap. The goal is to spread
them flat. Each episode is 30 fps with three 640 × 480 cameras: an overhead `cam_high` and one camera on each wrist.
State and action are 14 numbers: per arm, 6 joint angles and a gripper value (`left_joint_1..6`,
`left_gripper_closed`, then the right arm). The task string is `Spread the jeans`.

## The data

94 episodes, 184,789 frames, recorded by teleoperation in four sessions (including two rounds of DAgger corrections)
and merged in that order. We train on 88 and hold out 6 (episodes 42, 44, 48, 52, 81, 83), the same split as every
other model below. Details in [data/README.md](data/README.md).

## What we did

| Step | Settings |
| --- | --- |
| Environment | LeRobot at PR #5763's head commit `f108a4ca16bc3085812de153309af2cdb0d50e0f`, Python 3.12, `.[training,ora,peft]` + `flash-linear-attention` ([train/setup.sh](train/setup.sh)) |
| Action codec | a new `ora_fsq` codec for the 14 joints: chunk 5, joints relative to the step's state, grippers absolute (`bash train/train.sh codec`, ~4 min on one GPU). Normalised MAE 0.036, max error 2.05, 12.5% of the 4,096 codes used |
| Fine-tune | LoRA r 32 / alpha 32 from `lerobot/ora`, bf16, gradient checkpointing, `action_start_offset=5` (Ora's native contract), relative actions, lr 1e-5 (default schedule), 8 × H100 data parallel with batch 4 per GPU (32), 2,500 steps = 80k samples, about 0.45 epoch (`GPUS=8 STEPS=2500 SAVE=500 bash train/train.sh train <run>`) |
| Serving | [serve/ora_serve.py](serve/ora_serve.py): loads the adapter onto its base and merges it; keeps one Ora conversation per trial; plays each chunk one call late, so the arm acts on chunk t+5..t+9 predicted at t, as Ora's contract intends |
| Evaluation | our ClothDojo twin of the station ([sim/README.md](sim/README.md)): frozen start heaps, 120 s per trial, coverage of the jeans' flat area scored from the exact cloth state; "spread" = 95% or more |

### Speeds we measured (batch 4 per GPU, 20-step runs)

| Hardware | Seconds per step | Samples per second |
| --- | --- | --- |
| A100 40 GB | 7.5 | 0.53 |
| H100 80 GB | 3.1 | 1.3 |
| 8 × H100 (accelerate DDP) | 3.2 | 10 |

PyTorch built for CUDA 13.0 and for 13.2 ran at the same speed (7.51 and 7.52 s per step on the A100). Training is
compute-bound. Memory was about 29 GB per GPU.

### Changes we needed

- **Loading a LoRA checkpoint for inference:** `make_policy(cfg, ds_meta=...)` with `cfg.use_peft=True`, then
  `merge_and_unload()`. The serving code shows how.
- **The tokenizer is fetched lazily:** the policy loads `Qwen/Qwen3.5-9B`'s tokenizer on its first reasoning turn,
  so an offline server (`HF_HUB_OFFLINE=1`) fails mid-trial unless that tokenizer is already in the cache.
- **Multi-GPU on Google Cloud's Deep Learning VM image (A3 High, 8 × H100):** the image's login profile sets
  InfiniBand NCCL variables (`NCCL_NET=gIB` …) and puts its own libnccl on `LD_LIBRARY_PATH`. Every launch then
  failed: first "Failed to initialize NCCL communicator: invalid usage", then a worker exiting 1 with no traceback.
  [train/train.sh](train/train.sh) clears both.
- **Logging:** this LeRobot logs with Trackio rather than W&B. Pass `--trackio.push_to_hub=false` to keep runs off
  Hugging Face Spaces.

## Results

End coverage of the jeans after 120 s, by start. The `start` row is coverage before the policy acts. **Bold** = spread.

| Model | Checkpoint | drop-101 | drop-103 | drop-106 | drop-107 | drop-111 | drop-115 | drop-121 | pleats-1 | pleats-2 | Spread | Median |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| *start* | | 63 | 55 | 61 | 42 | 61 | 54 | 55 | 62 | 70 | – | 61% |
| π0.7 (hosted, Physical Intelligence) | 94 episodes, at Pi | 73 | **97** | **97** | 80 | 69 | 78 | 66 | **98** | **98** | 4/9 | 80% |
| π0.5, full fine-tune | step 6,000 | 64 | **98** | 76 | 70 | 65 | 62 | 74 | **98** | **98** | 3/9 | 74% |
| π0.5, full fine-tune | step 4,000 | 76 | 80 | 81 | 65 | 68 | 76 | 63 | **98** | **98** | 2/9 | 76% |
| DM0.5, LoRA | step 10,000 | 68 | 42 | 80 | 53 | 53 | 47 | 81 | **98** | **97** | 2/9 | 68% |
| DM0.5, LoRA | step 7,500 | 72 | 81 | 80 | 71 | 68 | 73 | 71 | 81 | **96** | 1/9 | 73% |
| ABC-VLA, full fine-tune | step 24,000 | 67 | 62 | 66 | – | – | – | – | – | – | 0/3 | 66% |
| **Ora, LoRA r 32** | step 500 | 70 | 57 | 65 | 52 | 64 | 58 | – | – | – | 0/6 | 61% |
| **Ora, LoRA r 32** | step 1,500 | 67 | 62 | 65 | – | – | – | – | – | – | 0/3 | 65% |
| **Ora, LoRA r 32** | step 2,500 | 66 | 62 | 65 | – | – | – | – | – | – | 0/3 | 65% |



Every model ran the same nine starts, except where marked –. For time, Ora's later checkpoints ran on the first
three starts only (drop-103 is the start π0.5 and π0.7 both spread), and ABC-VLA on three. Each start was run once,
and repeats of one trial in this twin can differ by up to 35 points, so a few points between checkpoints is noise.

Training curve (8 × H100, batch 32). The loss levels off after about 1,500 steps:

| Step | Samples | Loss | Action loss | Action accuracy |
| --- | --- | --- | --- | --- |
| 50 | 1.6k | 6.94 | 8.33 | 1.1% |
| 500 | 16k | 3.71 | 4.45 | 8.3% |
| 1,000 | 32k | 3.56 | 4.27 | 8.8% |
| 1,500 | 48k | 3.43 | 4.12 | 9.6% |
| 2,000 | 64k | 3.42 | 4.10 | 9.9% |
| 2,500 | 80k | 3.33 | 3.99 | 10.9% |



`action_accuracy` is exact-match accuracy of the next action token over 4,096 codes, teacher-forced on training
windows. Our codec uses about 510 codes, so chance is about 0.2%.

Film: one video with every model side by side on `drop-103` (overhead camera, 120 s): link to follow.

## What we'd like reviewed

1. **Is a 14-joint codec the problem?** Ora was pretrained on a 20-number end-effector action space (relative
   translation, 6D rotation, gripper) with its own codec. We trained a new codec on joint angles, so the 4,096 action
   tokens take on new meanings and the pretrained action knowledge may not carry over. Would converting our data to
   Ora's 20-number end-effector layout and **keeping the released codec** be the better fine-tune? Our recordings
   have the kinematics to do that.
2. **Is LoRA r 32 for 80k samples (under half an epoch) enough** for a new embodiment, or does Ora need a full
   fine-tune or many more steps?
3. **`action_start_offset=5` vs `0`:** the PR's example uses 0. Is 5 right for fine-tuning on another robot?
4. **Missing augmentations** (JPEG and state noise): do they matter for a model evaluated on rendered images?
5. **Anything in our serving loop** ([serve/ora_serve.py](serve/ora_serve.py)) that departs from how Ora expects to
   be run: one conversation per trial, chunk lag, sampling defaults (`action_temperature=0.05`, `top_k=25`).

Further reading: [notes/reading-notes.md](notes/reading-notes.md), what we learnt about Ora's design, training and RL.

## Layout

```
train/setup.sh       environment: LeRobot at the PR commit, the release weights
train/train.sh       codec | train: the exact commands we ran
serve/ora_serve.py   an Ora checkpoint behind a small HTTP protocol, for a simulator client
sim/README.md        the twin, the start states, the protocol and how trials are scored
data/README.md       the dataset
results/             per-trial scores and the training log
notes/               reading notes on Ora
```

Code here is MIT-licensed. Ora's weights are Apache-2.0 (Amazon FAR); LeRobot is Apache-2.0.
