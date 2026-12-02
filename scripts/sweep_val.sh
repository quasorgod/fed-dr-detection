#!/usr/bin/env bash
# Tuning sweep on the VALIDATION split, both T4s in parallel (one queue per GPU).
# Each run is short (ROUNDS rounds); compare with:  python main.py report --val --runs results/sw_*
set -u
ROUNDS=${ROUNDS:-6}
C="output.save_every_round=false train.rounds=$ROUNDS"
NODP="dp.enabled=false"
# rebalancing variants
CC_NOLC="fedkd.aggregate_space=probs fedkd.node_weighting=class_counts fedlc.enabled=false"
SAMP_LC="fedkd.aggregate_space=probs fedkd.node_weighting=samples fedlc.enabled=true fedlc.tau=0.5"
GLOBAL="train.local_init=global"
DIGEST="train.local_init=digest"

run() {  # gpu name overrides...
  local gpu=$1 name=$2; shift 2
  echo "[$(date +%T)] GPU$gpu start $name"
  CUDA_VISIBLE_DEVICES=$gpu python main.py fl --set $C "$@" --name "$name" > "results/$name.log" 2>&1 \
    || echo "!! $name failed (see results/$name.log)"
  echo "[$(date +%T)] GPU$gpu done  $name"
}

mkdir -p results
(  # GPU 0: with DP
  run 0 sw_dp_global_cc_final   $GLOBAL $CC_NOLC model.trainable=final
  run 0 sw_dp_global_cc_head    $GLOBAL $CC_NOLC model.trainable=head
  run 0 sw_dp_digest_cc_final   $DIGEST $CC_NOLC model.trainable=final
  run 0 sw_dp_global_lc_final   $GLOBAL $SAMP_LC model.trainable=final
) &
(  # GPU 1: without DP (fixes the FL mechanism first) + fixed centralized ceiling
  CUDA_VISIBLE_DEVICES=1 python main.py centralized --set output.save_every_round=false \
      baselines.centralized_epochs=10 --name sw_central > results/sw_central.log 2>&1
  run 1 sw_nodp_global_cc  $NODP $GLOBAL $CC_NOLC
  run 1 sw_nodp_global_lc  $NODP $GLOBAL $SAMP_LC
  run 1 sw_nodp_digest_cc  $NODP $DIGEST $CC_NOLC
) &
wait
python main.py report --val --runs results/sw_*
