# Re-run of the two smoke evaluations that failed on the environment, not on the code (2026-11-20 09:45): activate_pro.sh
# exports A1_PORTABLE_MODEL_MANIFEST (the Probe-12 pro manifest), which has no Probe-40 rows; the queued s4_jobs scripts
# unset it (--manifest local), the smoke scripts did not. Writes ok_nominal / ok_h10eval markers on success.
cd ~/superdex
source stage012_20261103/activate_pro.sh
unset A1_PORTABLE_MODEL_MANIFEST
O=runs/stage4_20261119/flagsmoke
CK=runs/stage012_20261103/s2/s4_g2_v27_p40_s1/checkpoint_final.pt
S4_STREAMS=32 CUDA_DEVICE_MAX_CONNECTIONS=32 timeout 1500 python -u stage4_20261119/s4_eval_nominal.py $CK configs/a1_probe40_v1.json $O/nominal_g2_s1.json > $O/smoke_nominal.log 2>&1; rc1=$?
echo "nominal-xi eval rc=$rc1 $(tail -1 $O/smoke_nominal.log | cut -c1-300)" >> $O/summary_fix.txt
[ $rc1 -eq 0 ] && touch $O/ok_nominal
S4_STREAMS=32 CUDA_DEVICE_MAX_CONNECTIONS=32 timeout 900 python -u stage4_20261119/s4_eval.py $O/keep/checkpoint_final.pt $O/p4.json $O/eval_h10.json --rollouts 2 > $O/smoke_h10_eval.log 2>&1; rc2=$?
echo "h10_eval rc=$rc2 $(tail -1 $O/smoke_h10_eval.log | cut -c1-250)" >> $O/summary_fix.txt
[ $rc2 -eq 0 ] && touch $O/ok_h10eval
cat $O/summary_fix.txt
[ $rc1 -eq 0 ] && [ $rc2 -eq 0 ]
