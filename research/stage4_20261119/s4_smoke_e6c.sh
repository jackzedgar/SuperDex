# Smoke test of the E6 reward ablation (--reward dexmimic; eager and compiled, the E6 jobs' --compile --compile-imagine
# --wm-graph-step path) and E12's --perception nolatency: 40 iterations on Probe-12; pass = rc 0, 40 iterations.
cd ~/superdex
source stage012_20261103/activate_pro.sh
unset A1_PORTABLE_MODEL_MANIFEST  # Probe-40 evaluations: the local scenes (as the queued jobs)
O=runs/stage4_20261119/flagsmoke; mkdir -p $O
B="--wm W0 --chi inf --wm-batch 2048 --wm-micro 4 --wm-steps 4 --horizon 16 --iterations 40 --wm-pretrain 15 --eval-every 0 --max-seconds 1500 --policy-ema 0.998"
C="--compile --compile-imagine --wm-graph-step --compile-mode max-autotune-no-cudagraphs"
for c in "dm_eager:--reward dexmimic --object-weight 1" "dm_compiled:--reward dexmimic --object-weight 1 $C" "nolat:--perception nolatency"; do
  n=${c%%:*}
  timeout 1500 python -u stage012_20261103/s2_superdex.py --run s4_flagsmoke_$n --seed 1 $B ${c#*:} > $O/smoke_$n.log 2>&1
  echo "$n [${c#*:}] rc=$? last=$(grep "\"event\": \"iteration\"" $O/smoke_$n.log | tail -1 | grep -o "\"iteration\": [0-9]*" | grep -o "[0-9]*$") $(grep -m1 -o "Error.*" $O/smoke_$n.log | head -c 200)" >> $O/summary_e6c.txt
  grep "\"event\": \"iteration\"" $O/smoke_$n.log | tail -1 | cut -c1-400 >> $O/summary_e6c.txt
  rm -rf runs/stage012_20261103/s2/s4_flagsmoke_$n
done
CK=$(ls runs/stage012_20261103/s2/s4_g2_v27_p40_s1/checkpoint_final.pt)
S4_STREAMS=32 CUDA_DEVICE_MAX_CONNECTIONS=32 timeout 1200 python -u stage4_20261119/s4_eval_nominal.py $CK configs/a1_probe40_v1.json $O/nominal_g2_s1.json > $O/smoke_nominal.log 2>&1
echo "nominal-xi eval rc=$? $(tail -1 $O/smoke_nominal.log | cut -c1-300)" >> $O/summary_e6c.txt
cat $O/summary_e6c.txt
[ $(grep -c "rc=0 last=40" $O/summary_e6c.txt) -ge 3 ]
