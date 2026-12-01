#!/usr/bin/env bash
# E5 (start distributions) and E6 (mechanism ablations) as queue jobs, after s4_e_start.sh queued E1 / E2.
# E5: 4 alternative schemes x 4 scales (20 / 50 / 200 / 500) x 3 seeds = 48 new runs; "ours" is E2's runs.
# E6 at 200 trajectories, 3 seeds per configuration, relative to v27 (W0, chi inf, H 16 are v27's defaults, so the plan's
# "W0", "no takeover" and "H = 16" rows become W1, chi 3 and H 32 here). Implemented: 17 of 20 (observation history 1 / 10
# and DexMimic's 19-term reward are not yet).  Usage (on pro5000-2, in tmux): s4_e56_start.sh
cd ~/superdex
S=runs/stage4_20261119
until grep -q "E1 / E2 queued" $S/e_start.log 2>/dev/null; do sleep 300; done
J="python3 stage4_20261119/s4_jobs.py"
for scheme in uniform nocap failure_rate value_guided; do for n in 20 50 200 500; do
  $J superdex --set e5_${scheme}_$n --tasks $S/sets/e2_$n.json --seeds 1,2,3 --prio 40 --offline $S/manifests/e2_${n}_refreplay.json --extra "--start-scheme $scheme"
done; done
i=0
while IFS="|" read name flags; do
  [ -z "$name" ] && continue
  $J superdex --set e6_$name --tasks $S/sets/e2_200.json --seeds 1,2,3 --prio 41 --offline $S/manifests/e2_200_refreplay.json --extra "$flags"
done <<'LIST'
w1|--wm W1
w2|--wm W1 --wm-contact-gate --wm-gate
w1film|--wm W1 --wm-film
nocode|--wm-code zero
nophys|--wm-phys zero
noshaping|--no-shaping
chi3|--chi 3
chi10|--chi 10
switchtrunc|--switch-truncate
alphamix|--alpha-mix
h8|--horizon 8
h32|--horizon 32
h64|--horizon 64
nocritic16|--no-critic
nocritic32|--horizon 32 --no-critic
perclean|--perception clean
periid|--perception iid
LIST
echo "E5 / E6 queued $(date)"
