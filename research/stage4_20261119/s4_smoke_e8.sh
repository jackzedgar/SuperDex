# E8 smoke (2026-11-20 11:50): the whole E8 path on Allegro before the prio-45 runs: s2_superdex.py on e8_allegro (hand
# switch, E8 anchors and offline manifest) 40 iterations, s4_eval.py 1 rollout per task, s4_ppo.py (B3) 3 updates.
cd ~/superdex
source stage012_20261103/activate_pro.sh
unset A1_PORTABLE_MODEL_MANIFEST
S=runs/stage4_20261119; O=$S/flagsmoke; mkdir -p $O
rm -rf runs/stage012_20261103/s2/s4_e8smoke $S/ppo/s4_e8smoke_b3
timeout 1800 python -u stage012_20261103/s2_superdex.py --run s4_e8smoke --seed 1 --wm W0 --chi inf --wm-batch 2048 --wm-micro 4 --wm-steps 4 --horizon 16 --iterations 40 --wm-pretrain 15 --eval-every 0 --max-seconds 1500 --policy-ema 0.998 --tasks $S/sets/e8_allegro.json --anchors $S/anchors_e8 --worlds-per-task 64 --wm-offline $S/manifests/e8_allegro_refreplay.json --wm-offline-steps 2 --wm-graph-step > $O/smoke_e8.log 2>&1; rc1=$?
last=$(grep "\"event\": \"end\"" $O/smoke_e8.log | grep -o "\"iteration\": [0-9]*")
S4_STREAMS=32 CUDA_DEVICE_MAX_CONNECTIONS=32 timeout 900 python -u stage4_20261119/s4_eval.py runs/stage012_20261103/s2/s4_e8smoke/checkpoint_final.pt $S/sets/e8_allegro.json $O/eval_e8.json --rollouts 1 > $O/smoke_e8_eval.log 2>&1; rc2=$?
timeout 1200 python -u stage4_20261119/s4_ppo.py --tasks $S/sets/e8_allegro.json --run s4_e8smoke_b3 --rank 0 --world 1 --port 29890 --seed 1 --worlds-per-task 64 --updates 3 --max-updates 3 --eval-every 1000 --reset value_guided > $O/smoke_e8_ppo.log 2>&1; rc3=$?
echo "e8 train rc=$rc1 $last | eval rc=$rc2 $(tail -1 $O/smoke_e8_eval.log | cut -c1-300) | ppo rc=$rc3 $(grep -c '"update"' $O/smoke_e8_ppo.log) updates $(grep -m1 -o 'Error.*' $O/smoke_e8.log $O/smoke_e8_ppo.log | head -c 200)" > $O/summary_e8.txt
cat $O/summary_e8.txt
[ $rc1 -eq 0 ] && [ $rc2 -eq 0 ] && [ $rc3 -eq 0 ]
