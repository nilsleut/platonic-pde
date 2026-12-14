"""Summarise <dir>/<set>_seed<k>.json across seeds (mean and range). Default dir: results/pipeline."""
import json
import sys
from collections import defaultdict
from pathlib import Path

rows = defaultdict(lambda: defaultdict(list))
errors = defaultdict(lambda: defaultdict(list))
for f in sorted(Path(sys.argv[1] if len(sys.argv) > 1 else "results/pipeline").glob("*_seed*.json")):
    set_name = f.stem.rsplit("_seed", 1)[0]
    r = json.loads(f.read_text())
    errors[set_name]["persistence"].append(r["persistence_error"])
    for m, e in r["errors"].items():
        errors[set_name][m].append(e)
    for pair, d in r["pairs"].items():
        for spec, v in d.items():
            rows[(set_name, pair, spec)]["trained"].append(v["trained"])
            if v["shuffled"] is not None:
                rows[(set_name, pair, spec)]["shuffled"].append(v["shuffled"])
            if v["null95"] is not None:
                rows[(set_name, pair, spec)]["null95"].append(v["null95"])


def fmt(xs):
    if not xs:
        return "-"
    lo, hi, mean = min(xs), max(xs), sum(xs) / len(xs)
    return f"{mean:.2f} [{lo:.2f}-{hi:.2f}]" if len(xs) > 1 else f"{mean:.2f}"


print("\nPlausibility (relative error; must be below persistence)")
for s, d in errors.items():
    print(f"  {s:7s} " + "  ".join(f"{m}: {fmt(v)}" for m, v in d.items() if "shuf" not in m))
print("\nAgreement (best-match CKA), mean [min-max] over seeds")
print(f"  {'set':7s} {'pair':24s} {'spec':34s} {'trained':18s} {'shuffled':18s} null95")
for (s, pair, spec), d in sorted(rows.items()):
    if pair.startswith("poseidon-B vs dpot"):
        print(f"  {s:7s} {pair:24s} {spec:34s} {fmt(d['trained']):18s} {fmt(d['shuffled']):18s} {fmt(d['null95'])}")
