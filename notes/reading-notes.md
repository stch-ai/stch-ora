# Reading notes on Ora

Notes from reading Ora's [project page](https://ora-omni.github.io/), its [repository](https://github.com/amazon-far/Ora),
the [`lerobot/ora`](https://huggingface.co/lerobot/ora) weights and LeRobot's draft
[PR #5763](https://github.com/huggingface/lerobot/pull/5763), written while we fine-tuned it (17 December 2026).
The technical report was not out yet, so everything here comes from those pages. Corrections are welcome.

## What Ora is

- **A vision-language model whose vocabulary includes actions.** Ora is Qwen3.5-9B with 4,098 added tokens: 4,096
  action codes, `<|robot_task_done|>` and `<|action_mask|>`. A frozen 12.6M-parameter transformer autoencoder with
  finite scalar quantization (FSQ), the *action codec*, turns a chunk of 5 frames × 20 numbers into 5 tokens of 12
  bits and back. There is no action expert and no diffusion or flow-matching head: one next-token loss.
- **One episode is one conversation.** Each 167 ms step (6 Hz) adds a user turn: three camera images at native
  aspect ratio plus the 20-number state written as text in 256 bins (about 1,000 tokens). The model answers with 5
  action tokens, a `<think>` reasoning turn, or task-done. Its first token decides which.
- **Long context through cache eviction.** The backbone has 24 Gated DeltaNet (linear-attention) layers and 8
  full-attention layers. Routine action steps are evicted from the full-attention KV cache once the next step
  arrives, while instructions, interruptions and reasoning turns stay. Training applies the same mask. An episode
  can run 5 to 10 minutes, up to 1M tokens.
- **Delay-compensated execution.** From the observation at frame t it predicts frames t+5 to t+9
  (`action_start_offset=5`), so the next chunk is computed while the current one plays. Chunks play back to back with
  no blending.
- **Latency:** on a B200 with TensorRT BF16 and speculative decoding, the median is 58.6 ms per action chunk and
  78.8 ms per mid-episode reasoning turn.

## How it was trained

| Stage | What | Compute |
| --- | --- | --- |
| Pretraining | Qwen3.5-9B by the Qwen team (internet text, images, video) | not Amazon's |
| Mid-training | ~13k robot hours (96% real bimanual teleop across ~2,000 tasks, 3% sim teleop, 1% synthetic) as 808k documents, co-trained with general VLM data. All weights trained, vision encoder included | 256 H200s, Megatron, 1.5M-token sequences, 64-way context parallelism |
| RL | 200 Dr. GRPO updates on 104 simulated tasks (29 ABC + 75 tabletop reasoning), group size 16, binary terminal reward, frozen vision encoder | Miles + SGLang; GPUs not stated |

- **Documents by type:** plain chain of thought 44%, steering 21%, video QA 12%, VQA 10%, reflection 7%, QA + DAgger
  3%, resume 2%. An automated pipeline writes the reasoning from subtask boundaries, kinematics and object
  tracking. Operator mistakes stay in context but are masked from the action loss.
- **Agentic DAgger:** a frontier VLM with privileged simulator state watches rollouts, rewinds failures and steers
  Ora in words. Ora produces the recovery actions itself, and those rollouts become training data.
- **RL made a large difference.** Across the 104 tasks, success went from 20.2% (mid-trained) to 46.3%; on the 29
  ABC tasks from 45.3% to 72.6%. Before RL the model often looped on the same plan until timeout. All of this was in
  simulation; no real-arm RL is reported.
- **General ability retained:** −4.8 points against stock Qwen3.5-9B on average over nine VLM benchmarks
  (RoboSpatial −19.4, OCRBench −9.6, MMMU +4.7).

## The release and fine-tuning

- **The release drives one embodiment:** a bimanual YAM station with three RealSense cameras. Its state and action
  are 20 numbers: per arm, relative 3D translation, 6D rotation and gripper. A new robot needs a new codec and a
  fine-tune.
- **Fine-tuning lives in LeRobot PR #5763 (draft):** the `ora` policy, `lerobot-train-tokenizer
  --tokenizer.type=ora_fsq` for a new codec, and LoRA through `--peft.*`. LoRA adapts the language model's
  projections, its token embedding and its output head, so the action tokens can take the new codec's meaning.
- **The PR is a reconstruction.** Amazon released no training code, and the PR lists its differences:
  - windows of `n_history_steps=4` steps instead of whole packed episodes;
  - its own codec objective and optimiser settings;
  - images resized in floating point;
  - no JPEG or state-noise augmentation.
- **The PR's example** fine-tunes a single OMX arm with `action_start_offset=0`, batch 4 and 10,000 steps. It
  reports no success rates.

## Compared with other robot foundation models

| | Ora | π0 / π0.5 / π0.7 | GR00T |
| --- | --- | --- | --- |
| Backbone | Qwen3.5-9B, all weights trained | PaliGemma-class VLM | Eagle VLM |
| Actions | discrete tokens in the LLM's vocabulary (FSQ codec) | continuous, a flow-matching action expert | continuous, a diffusion-transformer head |
| Loss | one next-token loss | next-token + flow matching | flow matching |
| Memory | the whole episode in context (1M tokens) | a window of recent frames | a window of recent frames |
| RL | standard LLM policy gradient: each action token has an exact log-probability | needs workarounds; no exact action likelihood | same |

We could not verify claims about π1 at the time of writing, so it is left out.
