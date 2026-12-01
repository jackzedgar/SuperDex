# Smoke test of E6's 10-frame observation history (--obs-history 10, s4_hist.py): 40 iterations on Probe-12, eager and
# compiled; then s4_eval.py (T detected from the checkpoint) on 4 Probe-40 tasks x 2 rollouts. Pass = all rc 0.
cd ~/superdex
source stage012_20261103/activate_pro.sh
unset A1_PORTABLE_MODEL_MANIFEST  # Probe-40 evaluations: the local scenes (as the queued jobs)
O=runs/stage4_20261119/flagsmoke; mkdir -p $O
B="--wm W0 --chi inf --wm-batch 2048 --wm-micro 4 --wm-steps 4 --horizon 16 --iterations 40 --wm-pretrain 15 --eval-every 0 --max-seconds 1500 --policy-ema 0.998 --obs-history 10"
C="--compile --compile-imagine --wm-graph-step --compile-mode max-autotune-no-cudagraphs"
ok=1
for c in "h10_eager:" "h10_compiled:$C"; do
  n=${c%%:*}
  timeout 1500 python -u stage012_20261103/s2_superdex.py --run s4_flagsmoke_$n --seed 1 $B ${c#*:} > $O/smoke_$n.log 2>&1; rc=$?
  last=$(grep "\"event\": \"iteration\"" $O/smoke_$n.log | tail -1 | grep -o "\"iteration\": [0-9]*" | grep -o "[0-9]*$")
  echo "$n rc=$rc last=$last $(grep -m1 -o "Error.*" $O/smoke_$n.log | head -c 200)" >> $O/summary_hist10.txt
  [ $rc -eq 0 ] && [ $last -eq 40 ] || ok=0
done
CK=$(ls runs/stage012_20261103/s2/s4_flagsmoke_h10_eager/checkpoint_*.pt | head -1)
python3 -c "import json; t=json.load(open('configs/a1_probe40_v1.json'))['tasks']; json.dump([r['task_id'] for r in t[:4]], open('$O/p4.json','w'))"
S4_STREAMS=32 CUDA_DEVICE_MAX_CONNECTIONS=32 timeout 900 python -u stage4_20261119/s4_eval.py $CK $O/p4.json $O/eval_h10.json --rollouts 2 > $O/smoke_h10_eval.log 2>&1; rc=$?
echo "h10_eval rc=$rc $(tail -1 $O/smoke_h10_eval.log | cut -c1-250)" >> $O/summary_hist10.txt
[ $rc -eq 0 ] || ok=0
rm -rf runs/stage012_20261103/s2/s4_flagsmoke_h10_*
cat $O/summary_hist10.txt
[ $ok -eq 1 ]
