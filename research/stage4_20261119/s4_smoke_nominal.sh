# Nominal-xi evaluation smoke (2026-11-20 10:00): s4_eval_nominal.py on G2 v27 seed 1 over Probe-40, 1 rollout per
# trajectory. Probe-40 scenes load through the s4 portable manifest (as the G2 jobs); the s4_* task scenes load locally.
cd ~/superdex
source stage012_20261103/activate_pro.sh
export A1_PORTABLE_MODEL_MANIFEST=runs/a1_full_20261028/portable_models_s4/manifest.json
O=runs/stage4_20261119/flagsmoke
CK=runs/stage012_20261103/s2/s4_g2_v27_p40_s1/checkpoint_final.pt
S4_STREAMS=32 CUDA_DEVICE_MAX_CONNECTIONS=32 timeout 1500 python -u stage4_20261119/s4_eval_nominal.py $CK configs/a1_probe40_v1.json $O/nominal_g2_s1.json > $O/smoke_nominal.log 2>&1; rc=$?
echo "nominal-xi eval rc=$rc $(tail -1 $O/smoke_nominal.log | cut -c1-400)" >> $O/summary_fix.txt
[ $rc -eq 0 ] && touch $O/ok_nominal
exit $rc
