"""Local stand-in for scripts/modal_pipeline.py (run_set): stimuli -> activations -> decomposition.

Used while Modal is unavailable. Same generators, base seeds, models, adapters and decomposition call
as run_set; only the paths differ: data/seed<k>/stimuli_<set>.npz, data/seed<k>/features_<set>/,
results/pipeline/<set>_seed<k>.json (identical format to the Modal output).

Environment: the pinned versions of the Modal image (Python 3.11, torch 2.5.1 CPU, numpy 1.26.4,
transformers 4.29.2 without dependencies, poseidon installed with -e) and DPOT_PATH pointing at a
clone of HaoZhongkai/DPOT. Checked against the Modal output before use (PREREG.md):
regenerating forced seed 0 must reproduce the stimuli bit for bit and the features to float tolerance.

Usage: python scripts/local_pipeline.py --sets decay_matched,forced --seeds 3,4,5 [--steps stim,extract,decompose]
       [--root DIR] (DIR replaces data/ and results/pipeline/, e.g. for the equivalence check)
"""
import argparse
import ast
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
# read from the Modal pipeline source so both runners share one definition (modal itself is not needed)
_consts = {t.id: ast.literal_eval(n.value) for n in ast.parse((REPO / "scripts" / "modal_pipeline.py").read_text(encoding="utf-8")).body
           if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name) and t.id in ("BASE_SEED", "MAKE", "MODELS")}
BASE_SEED, MAKE, MODELS = _consts["BASE_SEED"], _consts["MAKE"], _consts["MODELS"]

ap = argparse.ArgumentParser()
ap.add_argument("--sets", default="decay_matched,forced")
ap.add_argument("--seeds", default="3,4,5")
ap.add_argument("--steps", default="stim,extract,decompose")
ap.add_argument("--root", default=None)
args = ap.parse_args()
steps = set(args.steps.split(","))


def sh(cmd):
    env = dict(os.environ, PYTHONPATH=str(REPO))
    r = subprocess.run([sys.executable, *cmd], cwd=REPO, env=env)
    if r.returncode != 0:
        raise SystemExit(f"{' '.join(map(str, cmd))} failed with exit {r.returncode}")


for k in (int(x) for x in args.seeds.split(",")):
    for s in args.sets.split(","):
        data = Path(args.root) / f"seed{k}" if args.root else REPO / "data" / f"seed{k}"
        res = Path(args.root) / "pipeline" if args.root else REPO / "results" / "pipeline"
        data.mkdir(parents=True, exist_ok=True)
        stim, feats = data / f"stimuli_{s}.npz", data / f"features_{s}"
        make = [c.replace("/root/scripts/", "scripts/") for c in MAKE[s]]
        if "stim" in steps and not stim.exists():
            sh([*make, "--seed", str(BASE_SEED[s] + k), "--out", str(stim)])
        if "extract" in steps:
            sh(["scripts/extract_v2.py", "--stimuli", str(stim), "--out", str(feats), "--models", *MODELS])
        if "decompose" in steps:
            sh(["scripts/decompose.py", str(stim), str(feats), str(res / f"{s}_seed{k}.json"), "100"])
        print(f"done {s} seed {k}", flush=True)
