"""Registered freeze logic, except that the quality bands actually reached are declared instead of requiring all three.

Usage: freeze_pdf.py DATA_ROOT OUTPUT BAND [BAND ...]
The manifest records which plan bands are present and missing, so a partial dataset cannot be read as the full plan.
"""
import json
import os
import sys
from pathlib import Path

R = Path(os.environ["SUPERDEX_ROOT"])
sys.path.insert(0, str(R / "scripts"))
data_root, output, bands = sys.argv[1], sys.argv[2], sys.argv[3:]
source = (R / "scripts/freeze_a1_dataset.py").read_text()
needle = "quality=={'20','50','80'} and len(rows)==120"
assert needle in source
source = source.replace(needle, f"quality=={set(bands)!r} and len(rows)=={40 * len(bands)}")
needle = "assert len({(r['task_id'],r['quality']) for r in rows})==120"
assert needle in source
source = source.replace(needle, f"assert len({{(r['task_id'],r['quality']) for r in rows}})=={40 * len(bands)}")
sys.argv = ["freeze_a1_dataset.py", "--data-root", data_root, "--output", output]
exec(compile(source, "freeze_a1_dataset_declared_bands", "exec"), {"__name__": "__main__", "__file__": str(R / "scripts/freeze_a1_dataset.py")})
meta = json.loads(Path(output).read_text())
meta["plan_bands_present"] = sorted(bands)
meta["plan_bands_missing"] = sorted({"20", "50", "80"} - set(bands))
meta["method"] = "research_plan_and_algorithm_pdfs; batched collection"
Path(output).write_text(json.dumps(meta, indent=2))
print("bands present", bands, "missing", meta["plan_bands_missing"], "controls", meta["controls"], meta["split_controls"], flush=True)
