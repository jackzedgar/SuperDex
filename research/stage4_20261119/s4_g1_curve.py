"""Print the G1 development curve (natural + balanced) of one or more A1 run directories.

Usage: s4_g1_curve.py RUN_DIR [RUN_DIR ...]
Columns: natural H8 position/orientation median, natural H8 switch P90 (mm/deg), natural H32 fraction <= 15 mm,
balanced H8 position median and switch P90 (mm).
"""
import json
import sys
from pathlib import Path

for run in map(Path, sys.argv[1:]):
    for f in sorted(run.glob("validation_summary_*.json"), key=lambda f: int(f.stem.rsplit("_", 1)[1])):
        m = json.loads(f.read_text())["metrics"]
        n, s, l32, b = m["H8_natural"]["overall"], m["H8_natural"]["switch"], m["H32_natural"]["overall"], m["H8_balanced"]
        print(f"{run.name:24s} {int(f.stem.rsplit('_', 1)[1]):5d} nat pos {n['position_median_mm']:.2f} ori {n['orientation_median_deg']:.2f}"
              f" sw {s['position_p90_mm']:.1f}/{s['orientation_p90_deg']:.1f} le15_32 {l32['position_le15mm_fraction']:.3f}"
              f" | bal pos {b['overall']['position_median_mm']:.2f} sw {b['switch']['position_p90_mm']:.1f}", flush=True)
