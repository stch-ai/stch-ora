#!/usr/bin/env bash
# Ora on the Piper jeans data, on a GPU VM, from the LeRobot checkout at PR #5763 (ora_setup.sh).
#   bash train.sh codec            the action codec for the Piper pair's 14 joints (minutes)
#   bash train.sh train <run> ...  LoRA from lerobot/ora; extra arguments go to lerobot-train (e.g. logging flags)
#   env: GPUS (default 1), BATCH per GPU (4), STEPS (10000), SAVE (2000), ORA ($HOME/ora)
# The same 88 training episodes as π0.5, DM0.5 and ABC-VLA: the merged 94 less 42, 44, 48, 52, 81 and 83.
set -euo pipefail
ORA=${ORA:-$HOME/ora}   # holds lerobot/ (setup.sh), data/, codec/, runs/
export HF_HOME=$ORA/hf PYTHONUNBUFFERED=1
DATA=$ORA/data/piper_spread_jeans_94
CODEC=$ORA/codec/piper_jeans_fsq
LR=$ORA/lerobot/.venv/bin
HELD="42 44 48 52 81 83"
TRAIN=$(python3 -c "h={int(x) for x in '$HELD'.split()}; print('[' + ','.join(str(i) for i in range(94) if i not in h) + ']')")

case ${1:-} in
codec)
  # Joints relative to the step's state, grippers absolute (dims 6 and 13, which the codec finds by name).
  # action_horizon is the policy's chunk_size, 5.
  "$LR/lerobot-train-tokenizer" --repo_id=local/piper_spread_jeans_94 --root="$DATA" \
    --action_horizon=5 --encoded_dims=0:14 --use_relative_transform=true \
    --relative_dims=0,1,2,3,4,5,7,8,9,10,11,12 --sample_fraction=1.0 \
    --tokenizer.type=ora_fsq --push_to_hub=false --output_dir="$CODEC"
  ;;
train)
  RUN=$2; shift 2
  # Ora's own contract: 5-step chunks predicted 5 frames ahead (action_start_offset=5), so the checkpoint runs on
  # the arms as it runs in the twin. Relative joints, absolute grippers (relative_exclude_joints=gripper).
  # GPUS=8 runs one process a GPU through accelerate (data parallel): batch_size is per GPU.
  # The Deep Learning VM image's /etc/profile.d/nccl_env.sh sets NCCL_NET=gIB and friends for A3 Ultra's
  # InfiniBand; on an A3 High (8 x H100, NVLink only) every login shell then fails with "Failed to initialize
  # NCCL communicator: invalid usage". It also puts /usr/local/gib/lib64 on LD_LIBRARY_PATH, whose own libnccl
  # replaces PyTorch's and makes a worker exit 1 with no traceback. NCCL's defaults are right for one machine.
  for v in $(env | grep -o '^NCCL_[A-Z_]*'); do unset "$v"; done
  LD_LIBRARY_PATH=$(tr ':' '\n' <<< "${LD_LIBRARY_PATH:-}" | grep -v /usr/local/gib | paste -sd: -); export LD_LIBRARY_PATH
  LAUNCH=("$LR/lerobot-train")
  [ "${GPUS:-1}" -gt 1 ] && LAUNCH=("$LR/accelerate" launch --multi_gpu --num_processes="$GPUS" --mixed_precision=bf16 "$LR/lerobot-train")
  "${LAUNCH[@]}" --dataset.repo_id=local/piper_spread_jeans_94 --dataset.root="$DATA" \
    --dataset.episodes="$TRAIN" \
    --policy.type=ora --policy.pretrained_path=lerobot/ora --policy.action_codec="$CODEC" \
    --policy.action_start_offset=5 --policy.use_relative_actions=true \
    --policy.dtype=bfloat16 --policy.gradient_checkpointing=true --accelerator.mixed_precision=bf16 \
    --peft.r=32 --peft.lora_alpha=32 --policy.push_to_hub=false --trackio.push_to_hub=false \
    --batch_size=${BATCH:-4} --steps=${STEPS:-10000} --save_freq=${SAVE:-2000} --log_freq=50 \
    --output_dir="$ORA/runs/$RUN" "$@"
  ;;
*) sed -n 2,5p "$0"; exit 1 ;;
esac
