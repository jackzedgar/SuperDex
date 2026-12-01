#!/usr/bin/env bash
# E7 (object amortization, policy side): SuperDex on the object axis (10 / 35 / 70 / max objects, k trajectories each) with
# the W0 world model (v27) and with W1, 3 seeds each; scored on the training trajectories and on L3 (held-out objects).
# E4 (fine-tuning to 20 unseen trajectories, the E4 set from L2), once E2's all-trajectory run has a final checkpoint:
# WM + policy fine-tuning (--init-from), policy-only (--init-from --freeze-wm) and from scratch, 5 seeds each, 6000 iterations.
# Usage (on pro5000-2, in tmux): s4_e47_start.sh
cd ~/superdex
S=runs/stage4_20261119
until grep -q "E1 / E2 queued" $S/e_start.log 2>/dev/null; do sleep 300; done
J="python3 stage4_20261119/s4_jobs.py"
for f in $S/sets/e7_*.json; do n=$(basename $f .json)
  $J superdex --set ${n}_w0 --tasks $f --seeds 1,2,3 --prio 42 --offline $S/manifests/${n}_refreplay.json --eval-sets L3=$S/sets/l3.json
  $J superdex --set ${n}_w1 --tasks $f --seeds 1,2,3 --prio 42 --offline $S/manifests/${n}_refreplay.json --eval-sets L3=$S/sets/l3.json --extra "--wm W1"
done
echo "E7 queued $(date)"
CK=runs/stage012_20261103/s2/s4_e2_all_superdex_s1/checkpoint_final.pt
until [ -f $CK ]; do sleep 600; done
$J superdex --set e4_ft --tasks $S/sets/e4.json --seeds 1,2,3,4,5 --prio 39 --iterations 6000 --extra "--init-from $CK --wm-pretrain 0"
$J superdex --set e4_pol --tasks $S/sets/e4.json --seeds 1,2,3,4,5 --prio 39 --iterations 6000 --extra "--init-from $CK --freeze-wm --wm-pretrain 0"
$J superdex --set e4_scratch --tasks $S/sets/e4.json --seeds 1,2,3,4,5 --prio 39 --iterations 6000
echo "E4 queued $(date)"
