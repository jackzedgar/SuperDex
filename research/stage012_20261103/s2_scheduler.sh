#!/usr/bin/env bash
# On 1202a, stage-2 queue (revised): the NaN-diverged superdex_W1_s1 process (OLD_PID) ignored SIGINT during a very slow
# final evaluation; it is paused now and killed only when no other MPS client is running (an abrupt exit can fault the
# others). Then seed 1 of the full method (with NaN guards) and of the no-shaping ablation run together, followed by
# solo calibration for GPU-hour accounting. Seeds 2-3 wait for a decision (~16 A100-h).
cd /export/sun1245/superdex
R=runs/stage012_20261103; X=stage012_20261103; OLD_PID=$1
running() { pgrep -f "python -u stage012_20261103/s2_superdex.py --run $1( |$)" >/dev/null; }
log() { echo "$(date -Is) $*" >> $R/s2_scheduler.log; }
kill -STOP $OLD_PID && log "paused stuck process $OLD_PID"
while running chiinf_W1_s1 || pgrep -f "s2_ppo.py --run ppo_s1" >/dev/null; do sleep 60; done
kill -KILL $OLD_PID; log "killed $OLD_PID with no other client running"
while kill -0 $OLD_PID 2>/dev/null || tmux has-session -t s2_superdex_W1_s1 2>/dev/null; do sleep 10; done
sleep 30
bash $X/s2_launch.sh superdex_W1_s1 --seed 1 --wm W1; log "started superdex_W1_s1 (NaN guards)"
sleep 240
bash $X/s2_launch.sh noshape_W1_s1 --seed 1 --wm W1 --no-shaping; log "started noshape_W1_s1"
sleep 120
while running superdex_W1_s1 || running noshape_W1_s1; do sleep 60; done
log "seed-1 runs done; solo calibration"
for v in "superdex:" "chiinf:--chi inf" "noshape:--no-shaping"; do
  name=calib_${v%%:*}; extra=${v#*:}
  rm -rf $R/s2/$name
  bash $X/run_1202a.sh $name $X/s2_superdex.py --run $name --seed 99 --wm W1 --worlds-per-task 341 --imagine 2048 --buffer 300 --njmax 256 --warmup 40 --wm-micro 10 --wm-batch 1024 --iterations 60 --eval-every 0 $extra
  log "calibration $name done"
done
python3 - <<'PY' >> runs/stage012_20261103/s2_scheduler.log
import json, statistics
out = {}
for k in ["superdex", "chiinf", "noshape"]:
    rows = [json.loads(l) for l in open(f"runs/stage012_20261103/s2/calib_{k}/log.jsonl")]
    t = [r["wait_s"] + r["wm_s"] + r["policy_s"] for r in rows if r["event"] == "iteration" and r["iteration"] >= 20]
    out[{"noshape": "no_shaping", "chiinf": "chi_inf"}.get(k, k)] = statistics.median(t)
out["ppo"] = 23.1  # solo A100 seconds per update measured before the runs (rollout 20.9 s + update 2.2 s)
json.dump(out, open("runs/stage012_20261103/s2_calibration.json", "w"), indent=1)
print("calibration", out)
PY
log "waiting for a decision on seeds 2-3 / alpha mixing"
