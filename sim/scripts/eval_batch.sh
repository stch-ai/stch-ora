#!/usr/bin/env bash
# Runs on the VM: one model on a list of saved starts, pin off, each trial in runs/<name>/<start>/.
# Usage: eval_batch.sh <name> <starts file> <port> [seconds, default 120] [at once, default 1]
# The starts file has one run folder a line (a twin.py look --drop run: its log.npz is the heap). Every model gets the
# same file, the same time limit and the same way of playing a chunk, so their scores compare. A trial that has its
# log.npz is skipped, so a stopped batch carries on. eval_sum.py prints the table.
# TRIES=n runs each start n times, as <start>-t1 .. <start>-tn (for RL, where a policy's tries differ). EXTRA adds
# twin.py arguments to every trial (e.g. EXTRA=--record-decisions).
set -uo pipefail
R=$(cd "$(dirname "$0")" && pwd)
NAME=$1; STARTS=$2; PORT=$3; SECONDS_EACH=${4:-120}; AT_ONCE=${5:-1}
TRIES=${TRIES:-1}
while read -r start; do
  [ -n "$start" ] || continue
  for t in $(seq "$TRIES"); do
    D="$R/runs/$NAME/$(basename "$start")"; [ "$TRIES" -gt 1 ] && D="$D-t$t"
    [ -f "$D/log.npz" ] && continue
    rm -rf "$D"; mkdir -p "$D"
    # shellcheck disable=SC2086  # EXTRA is a list of arguments
    bash "$R/run.sh" "$D" policy --rig rig_jeans.json --start-state "$R/runs/$start/log.npz" --no-pin --sparse --save-trace \
      --seconds "$SECONDS_EACH" --exec 50 --latency-steps 4 --port "$PORT" ${EXTRA:-} > "$D/run.log" 2>&1 &
    while [ "$(jobs -rp | wc -l)" -ge "$AT_ONCE" ]; do sleep 2; done
  done
done < "$STARTS"
wait
echo EVAL_BATCH_DONE
