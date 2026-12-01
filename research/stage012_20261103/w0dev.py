import json, sys
for run in sys.argv[1:]:
    o = {}
    for h in (8, 32):
        d = json.load(open(f"{run}/validation_2000/H{h}_balanced.json"))["overall"]
        o[f"H{h}"] = {k: round(v, 3) for k, v in d.items()}
    print(run, json.dumps(o))
