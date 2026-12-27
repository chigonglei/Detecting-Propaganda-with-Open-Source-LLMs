#!/bin/bash
# Run a list of models one after another on one GPU.
# Usage:  bash run_queue.sh <gpu_number> <model_list_file> [extra options for run_model.py]
# Each line of the list: <model name> <download size in GB>
# Before each model the queue waits until the Hugging Face cache disk has (size + 3) GB free, so two queues
# never fill the disk. Weights are deleted after each model, which frees space again.
# A model that fails is logged and skipped; the queue goes on with the next one.
GPU=$1; LIST=$2; shift 2
cd "$(dirname "$0")"
mkdir -p logs
while read -r MODEL SIZE; do
  [ -z "$MODEL" ] && continue
  case "$MODEL" in \#*) continue;; esac
  SLUG=$(basename "$MODEL")
  NEED=$(( ${SIZE:-20} + 3 ))
  while true; do
    FREE=$(df -BG --output=avail "${HF_HOME:-$HOME}" | tail -1 | tr -dc '0-9')
    [ "$FREE" -ge "$NEED" ] && break
    echo "$(date '+%H:%M')  GPU $GPU  waiting for disk: $MODEL needs ${NEED} GB, ${FREE} GB free (checking again in 5 min)"
    sleep 300
  done
  echo "===== $(date '+%d %b %H:%M')  GPU $GPU  starting $MODEL  (${FREE} GB free)"
  if HF_HUB_DISABLE_XET=1 CUDA_VISIBLE_DEVICES=$GPU python run_model.py --model "$MODEL" "$@" 2>&1 | tee "logs/$SLUG.log"; then
    echo "===== $(date '+%d %b %H:%M')  GPU $GPU  finished $MODEL"
  else
    echo "===== $(date '+%d %b %H:%M')  GPU $GPU  FAILED $MODEL (see logs/$SLUG.log)"
  fi
done < "$LIST"
echo "===== $(date '+%d %b %H:%M')  GPU $GPU  queue done"
