#!/usr/bin/env bash
# Step 1 (GPU0): public EyePACS pretraining  |  meanwhile (GPU1): DP-lr sweep from ImageNet
# Step 2 (both): DP / no-DP / centralized starting from the EyePACS checkpoint
# All monitoring on the VALIDATION split. Compare: python main.py report --val --runs results/sw2_*
set -u
ROUNDS=${ROUNDS:-6}
CK=checkpoints/eyepacs_pretrained.pt
C="output.save_every_round=false train.rounds=$ROUNDS train.local_init=global fedkd.aggregate_space=probs fedkd.node_weighting=class_counts fedlc.enabled=false"
PRE="model.init_checkpoint=$CK"

run() {  # gpu name cmd overrides...
  local gpu=$1 name=$2 cmd=$3; shift 3
  echo "[$(date +%T)] GPU$gpu start $name"
  CUDA_VISIBLE_DEVICES=$gpu python main.py $cmd --set $C "$@" --name "$name" > "results/$name.log" 2>&1 \
    || echo "!! $name failed (see results/$name.log)"
  echo "[$(date +%T)] GPU$gpu done  $name"
}
mkdir -p results checkpoints

( run 0 sw2_pretrain pretrain pretrain.out=$CK ) &
(  # GPU1 while pretraining runs: does a larger DP lr alone fix it? (ImageNet start)
  run 1 sw2_imnet_dp_final_lr3e-3 fl model.trainable=final dp.lr=3e-3
  run 1 sw2_imnet_dp_head_lr1e-2  fl model.trainable=head  dp.lr=1e-2
) &
wait
grep -E "eyepacs|saved" results/sw2_pretrain.log | tail -12

if [ -f "$CK" ]; then
  (
    run 0 sw2_pre_dp_final_lr3e-3 fl $PRE model.trainable=final dp.lr=3e-3
    run 0 sw2_pre_dp_final_lr1e-3 fl $PRE model.trainable=final dp.lr=1e-3
    run 0 sw2_pre_dp_head_lr1e-2  fl $PRE model.trainable=head  dp.lr=1e-2
  ) &
  (
    run 1 sw2_pre_central centralized $PRE baselines.centralized_epochs=10
    run 1 sw2_pre_nodp    fl $PRE dp.enabled=false
    run 1 sw2_pre_dp_last_stage_lr1e-3 fl $PRE model.trainable=last_stage dp.lr=1e-3
  ) &
  wait
else
  echo "!! pretraining produced no checkpoint, skipping step 2"
fi
python main.py report --val --runs results/sw2_*
