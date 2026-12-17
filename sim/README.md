# The twin and how trials are scored

## The simulator

A twin of our two-Piper jeans station in [ClothDojo](https://github.com/clothdojo/clothdojo.github.io)
([arXiv 2611.01190](https://arxiv.org/abs/2611.01190)). ClothDojo ships a two-Piper station with the same 14-number
joint contract and camera names as our teleop data.

- **Physics:** Newton (Style3D cloth, MuJoCo-Warp arms) at 1/300 s.
- **Grasp:** pin off. The gripper never attaches cloth: grasping is by contact and friction only. ClothDojo's
  default pins a patch of cloth to a closing gripper; we turned that off because a pinned grasp is not a real one.
- **Images:** Isaac Sim 5.0's RTX renderer, fed Newton's state every step, three cameras placed from our real rig's
  calibration. It needs an RTX-class GPU: we ran on an RTX PRO 6000. Policies are trained on real images and
  evaluated on rendered ones, so every model faces the same sim-to-real gap.

The twin code is in [`twin/`](twin) and the batch scripts in [`scripts/`](scripts), as we ran them:

```
twin/twin.py            the sim: look, replay (a teleop episode), policy (a policy server closed loop), spread
                        (a scripted spreader), rerender (a traced run's cameras again, no physics; --film for an mp4)
twin/rig_jeans.json     the jeans station: arm bases, cameras, table, the jeans, measured from the real rig
twin/rig.json           the same for an earlier shirt-folding rig, which rig_jeans.json builds on
twin/jeans.py, jeans_library.py, garment.py, looks.py, spreader.py ...   the garment and helpers twin.py imports
scripts/install.sh      ClothDojo at a pinned commit, its Python 3.11 venv (Newton, Warp, MuJoCo-Warp, Isaac Sim 5.0)
                        and its assets, into ~/piper-clothdojo; about 35 min
scripts/run.sh          one twin.py run with its GPU sampled beside the log
scripts/eval_batch.sh   the nine starts against a policy server: eval_batch.sh <name> <starts file> <port> [s] [at once]
scripts/eval_sum.py     the table of start and end coverage by start
scripts/drop_batch.sh, drop_pick.py   making new dropped starts and picking the most unlike heaps
scripts/films_eval_batch.sh          a film of every finished trial of a batch
starts/                 the nine start states (*.npz) and the list (starts_inference9.txt)
```

### Reproduce a trial

On an Ubuntu machine with an RTX GPU, after `bash scripts/install.sh`:

```bash
R=~/piper-clothdojo; cp -r twin $R/sim; cp scripts/* $R/; mkdir -p $R/runs
for s in starts/*.npz; do n=$(basename $s .npz); mkdir -p $R/runs/$n; cp $s $R/runs/$n/log.npz; done
cp starts/starts_inference9.txt $R/runs/
# a policy server on port 8806 (for Ora, serve/ora_serve.py), then:
cd $R && EXTRA="--exec 5 --latency-steps 0 --no-smooth" bash eval_batch.sh ora-2500 runs/starts_inference9.txt 8806 120 3
ClothDojo/.venv/bin/python eval_sum.py runs/ora-2500
```

`EXTRA` holds the Ora-specific playback flags. The other models ran with the defaults
(`--exec 50 --latency-steps 4`).

## The start states

Nine frozen starts, the same for every model:

| Start | Coverage at the start |
| --- | --- |
| drop-101 | 63% |
| drop-103 | 55% |
| drop-106 | 61% |
| drop-107 | 42% |
| drop-111 | 61% |
| drop-115 | 54% |
| drop-121 | 55% |
| pleats-1 | 62% |
| pleats-2 | 70% |

A **dropped** start (`drop-<seed>`) hangs the jeans from a random patch at a random rotation, holds them 4 s, lets go
and lets them settle, with the arms folded back. A heap is kept only if it touches neither arm, lies within reach
and stands no taller than 20 cm (about 4 drops in 10 pass). The two **pleated** starts are laid nearly flat with
pleats. Each start is saved as the full cloth state and loaded exactly, so every model starts from the same heap.

## A trial

- 120 s of simulated time at 30 Hz (3,600 steps), the policy closing the loop on rendered images.
- π0.5, π0.7, DM0.5 and ABC-VLA return 50-step chunks, played open loop with 4 steps of latency and smoothed at the
  chunk seams.
- Ora returns 5-step chunks, played back to back with no smoothing. The server plays each chunk one call late, so
  the arm acts 5 frames behind what Ora saw, as its contract (`action_start_offset=5`) intends.

## The score

**Coverage** is the share of the jeans' flat area that is visible on the table from above: the cloth is projected on
a 1 cm grid, and the covered cells are divided by the area of the jeans laid flat. It is computed from the exact
cloth state, not from images. A trial **spreads** the jeans if it ends at 95% or more. We report end coverage by
start, the number spread out of 9, the median end coverage, and on how many starts coverage went up or down.

## The protocol between twin and policy server

HTTP on localhost, one keep-alive connection per trial.

- `GET /info` returns JSON: checkpoint name, camera keys, chunk length.
- `POST /chunk` sends a body made of:
  - a 4-byte big-endian length;
  - a JSON header: `state` (14 numbers), `task`, `reset` (true on a trial's first call), and `images` as a list of
    `[camera key, byte length]`;
  - the three JPEGs, back to back.

  It returns JSON: `chunk` (a list of steps, 14 absolute numbers each, in the recording's units) and `infer_ms`.

[serve/ora_serve.py](../serve/ora_serve.py) implements the server side for Ora.
