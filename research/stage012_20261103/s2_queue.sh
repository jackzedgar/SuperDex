#!/usr/bin/env bash
# On 1202a, after s2_scheduler.sh: the remaining stage-2 runs from s2_jobs.txt, top to bottom ("solo|pair NAME ARGS").
# At most two training clients share the A100 (MPS); a solo job (smoke test, calibration) runs alone. Pending lines may be
# edited. A failed smoke_* job comments out the --alpha-mix lines.
cd /export/sun1245/superdex
R=runs/stage012_20261103; X=stage012_20261103; J=$X/s2_jobs.txt; D=$R/s2_jobs_started.txt
touch $D
log() { echo "$(date -Is) $*" >> $R/s2_queue.log; }
nrun() { pgrep -fc "python -u stage012_20261103/s2_superdex.py"; }
until grep -q "waiting for a decision" $R/s2_scheduler.log 2>/dev/null; do sleep 60; done
log "queue start"
while true; do
  line=$(grep -v -e '^#' -e '^$' $J | grep -v -x -F -f $D | head -1)
  if [ -z "$line" ]; then
    while [ "$(nrun)" -gt 0 ]; do sleep 60; done
    log "queue empty, all runs finished"; break
  fi
  mode=${line%% *}; rest=${line#* }; name=${rest%% *}; args=${rest#"$name"}
  if [ "$mode" = solo ]; then
    while [ "$(nrun)" -gt 0 ]; do sleep 60; done
    echo "$line" >> $D; log "start solo $name"; rm -rf $R/s2/$name
    bash $X/run_1202a.sh $name $X/s2_superdex.py --run $name $args
    status=$(tail -n1 $R/logs_1202a/$name.log); log "done $name: $status"
    if [[ $name == smoke_* && $status != "exit 0"* ]]; then  # the alpha path failed its solo smoke test: drop its runs
      sed -i '/--alpha-mix/s/^/#/' $J; log "alpha-mix jobs disabled after the failed smoke test"
    fi
    source $X/activate_1202a.sh >/dev/null 2>&1; python $X/s2_calibrate.py $R/s2_calibration.json >> $R/s2_queue.log 2>&1
  else
    while [ "$(nrun)" -ge 2 ]; do sleep 60; done
    echo "$line" >> $D; log "start $name"
    bash $X/s2_launch.sh $name $args
    sleep 300  # the next client starts after this one has captured its graphs
  fi
done
