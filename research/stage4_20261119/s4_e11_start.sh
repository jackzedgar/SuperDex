#!/usr/bin/env bash
# E11 (object-trajectory-only interface) at 200 trajectories, once E2's 200-trajectory SuperDex seed 1 has a final checkpoint
# (the teacher and the decoder's source): RL (BPTT through the world model, object-only goal and task) and distillation
# (student matches the teacher's mean actions), each with the decoder frozen or anchored (x0.1 + EMA pull), 3 seeds = 12.
# Scored on object tracking SR (s4_eval.py object_sr, object-only goal and termination).  Usage (pro5000-2, tmux): s4_e11_start.sh
cd ~/superdex
S=runs/stage4_20261119
CK=runs/stage012_20261103/s2/s4_e2_200_superdex_s1/checkpoint_final.pt
until [ -f $CK ]; do sleep 600; done
J="python3 stage4_20261119/s4_jobs.py"
E="--goal-object --object-only-task"
for rule in freeze anchor; do
  $J superdex --set e11_rl_$rule --tasks $S/sets/e2_200.json --seeds 1,2,3 --prio 43 --iterations 6000 --offline $S/manifests/e2_200_refreplay.json --eval-extra "$E" \
     --extra "$E --init-from $CK --reinit-encoder --decoder-rule $rule --wm-pretrain 0"
  $J superdex --set e11_distill_$rule --tasks $S/sets/e2_200.json --seeds 1,2,3 --prio 43 --iterations 6000 --eval-extra "$E" \
     --extra "$E --init-from $CK --reinit-encoder --distill-from $CK --decoder-rule $rule --freeze-wm --wm-pretrain 0"
done
echo "E11 queued $(date)"
