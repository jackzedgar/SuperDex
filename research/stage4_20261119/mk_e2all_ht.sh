#!/usr/bin/env bash
# Usage (on the host, from anywhere): mk_e2all_ht.sh SEED... ; writes queue/.staged/34_e2_all_superdex_s<seed>.sh from hold/e2all_oom_20261126
set -e
cd ~/superdex/stage4_20261119/queue
for s in "$@"; do
  src=hold/e2all_oom_20261126/34_e2_all_superdex_s$s.sh
  out=.staged/34_e2_all_superdex_s$s.sh
  python3 - "$src" "$out" "$s" <<'PY'
import sys
src, out, seed = sys.argv[1:]
lines = open(src).read().splitlines()
hdr = ["# 2026-11-26: --host-tables (DR / context tables and the offline pool's state / request in pinned host memory, read over",
       "# PCIe; same values): at 1,425 tasks the run needs ~88 GB and OOMed at the offline pool (66.6 GB in use) on 11-26.",
       "# A 20-task, 3-iteration --host-tables smoke run goes first (same flags incl. --compile: without it the eager W2 object step",
       "# makes a host-to-device copy inside the captured world-model step, which CUDA rejects); GPU memory is logged every",
       "# minute to logs/<job>.mem.log."]
res = []
for l in lines:
    if l.startswith("[ -f runs/stage012_20261103/s2/s4_e2_all_superdex_s") and "s2_superdex.py" in l:
        assert "--host-tables" not in l
        cmd = l.split("|| ", 1)[1]
        smoke = cmd.replace(f"--run s4_e2_all_superdex_s{seed}", "--run s4_smoke_hosttables_s" + seed)
        smoke = smoke.replace("manifests/e2_all_refreplay.json", "manifests/e2_20_refreplay.json").replace("sets/e2_all.json", "sets/e2_20.json")
        import re
        smoke = re.sub(r"--iterations \d+", "--iterations 3", smoke)
        smoke = re.sub(r"--eval-every \d+", "--eval-every 1000000", smoke)
        res.append(f"rm -rf runs/stage012_20261103/s2/s4_smoke_hosttables_s{seed}")
        res.append(smoke.rstrip() + " --host-tables || exit 1")
        res.append("( while kill -0 $$ 2>/dev/null; do echo \"$(date +%H:%M) $(nvidia-smi --query-gpu=memory.used --format=csv,noheader -i $SUPERDEX_GPU_INDEX)\"; sleep 60; done ) >> stage4_20261119/queue/logs/34_e2_all_superdex_s" + seed + ".mem.log 2>&1 &")
        l = l.rstrip() + " --host-tables"
    res.append(l)
open(out, "w").write("\n".join(hdr + res) + "\n")
PY
  echo "staged $out"
done
