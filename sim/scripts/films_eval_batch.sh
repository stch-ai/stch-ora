#!/bin/bash
# films_eval_batch.sh <batch>: once the batch has no trial running, a three-camera film of each finished trial.
R=$HOME/piper-clothdojo; B=$1
[ -n "${NOWAIT:-}" ] || while pgrep -u "$USER" -f "sim/twin[.]py policy" >/dev/null; do sleep 20; done
for d in $R/runs/$B/*/; do n=$(basename $d)
  [ -f $d/log.npz ] && [ -f $d/trace.npz ] || continue
  grep -qs "RUN_EXIT 0" $R/runs/$B-films/$n/run.log && continue   # a film counts once its render finished
  mkdir -p $R/runs/$B-films/$n
  bash $R/run.sh $R/runs/$B-films/$n rerender --rig rig_jeans.json --source $d --every 3 --film > $R/runs/$B-films/$n/run.log 2>&1
done
echo FILMS_DONE
