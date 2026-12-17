#!/usr/bin/env bash
# Runs on the VM: one dropped start per seed (twin.py look --drop), several at a time, each in runs/<prefix><seed>/.
# A start's drop.json says how the heap landed and whether it is a fair one; its log.npz is what --start-state takes.
# Usage: drop_batch.sh <prefix> <first seed> <last seed> [at once, default 8]
set -uo pipefail
R=$(cd "$(dirname "$0")" && pwd)
PREFIX=$1; FIRST=$2; LAST=$3; AT_ONCE=${4:-8}
for seed in $(seq "$FIRST" "$LAST"); do
  D="$R/runs/$PREFIX$seed"
  [ -f "$D/drop.json" ] && continue
  mkdir -p "$D"
  bash "$R/run.sh" "$D" look --rig rig_jeans.json --episode -1 --drop "$seed" > "$D/run.log" 2>&1 &
  while [ "$(jobs -rp | wc -l)" -ge "$AT_ONCE" ]; do sleep 2; done
done
wait
echo "$(grep -l '"fair": true' "$R"/runs/"$PREFIX"*/drop.json 2>/dev/null | wc -l) fair of $(ls -d "$R"/runs/"$PREFIX"*/ | wc -l)"
echo DROP_BATCH_DONE
