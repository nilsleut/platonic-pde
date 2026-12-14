"""Full platonic-pde pipeline on Modal: stimuli -> Poseidon-B and DPOT activations -> decomposition.

Run from the repo root (Windows: always `python -m modal`):
    python -m modal run scripts/modal_pipeline.py --smoke                 # install check, ~5 min
    python -m modal run scripts/modal_pipeline.py                         # 3 sets x seeds 0,1,2
    python -m modal run scripts/modal_pipeline.py --sets forced --seeds 0 # a subset

Sets: v2 (decaying flows, t = 4.0), spec (spectrum-matched groups), forced (forced turbulence,
second physical regime), forced_rot (forcing rotated by 90 degrees), forced_k21 (forcing wavevector
(2, 1)), decay_matched (forced protocol without forcing). Seed 0 reproduces the reference stimuli;
seeds 1, 2 are new draws. --analysis "<decompose flags>" --tag <name> re-runs only the decomposition
on features already in the volume and writes results/analysis/<name>/.
Everything runs on CPU containers (Poseidon-B and DPOT need no GPU at this size).
Output: results/pipeline/<set>_seed<k>.json and a summary printed at the end
(python scripts/summarize_pipeline.py prints it again).
"""
import subprocess
from pathlib import Path

import modal

app = modal.App("platonic-pde-pipeline")
vol = modal.Volume.from_name("platonic-pde", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install("torch==2.5.1", "torchvision==0.20.1", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("numpy==1.26.4", "scipy", "h5py", "matplotlib", "einops", "timm", "safetensors",
                 "huggingface_hub<0.25", "regex", "filelock", "packaging", "pyyaml", "requests", "tqdm")
    .pip_install("transformers==4.29.2", extra_options="--no-deps")
    .run_commands("git clone --depth 1 https://github.com/camlab-ethz/poseidon.git /opt/poseidon",
                  "pip install --no-deps -e /opt/poseidon",
                  "git clone --depth 1 https://github.com/HaoZhongkai/DPOT.git /opt/DPOT")
    .env({"DPOT_PATH": "/opt/DPOT", "HF_HOME": "/vol/hf"})
    .add_local_python_source("platonic_pde")
    .add_local_dir("scripts", remote_path="/root/scripts")
)
BASE_SEED = {"v2": 2026, "spec": 7, "forced": 11, "forced_rot": 13, "forced_k21": 17, "decay_matched": 11, "dm_amp04": 11, "dm_dt04": 11}  # same seed as forced: paired comparison, same initial conditions
MAKE = {"v2": ["/root/scripts/make_stimuli.py", "--history"],
        "spec": ["/root/scripts/make_spectrum_stimuli.py"],
        "forced": ["/root/scripts/make_forced_stimuli.py"],
        "forced_rot": ["/root/scripts/make_forced_stimuli.py", "--rotated"],
        "forced_k21": ["/root/scripts/make_forced_stimuli.py", "--kvec", "2,1"],
        "decay_matched": ["/root/scripts/make_forced_stimuli.py", "--no-forcing"],
        "dm_amp04": ["/root/scripts/make_forced_stimuli.py", "--no-forcing", "--amp", "0.4"],
        "dm_dt04": ["/root/scripts/make_forced_stimuli.py", "--no-forcing", "--spacing", "0.4"]}
MODELS = ["poseidon-B", "poseidon-B-shuf0", "dpot-Ti", "dpot-S", "dpot-Ti-shuf0", "dpot-S-shuf0"]
# abs-sum of u_in[:8] and v_tgt[-8:] of the reference (seed 0) files, to prove reproducibility
CHECKSUMS = {"v2": (37982.514988024035, 11892.01248226757), "spec": (41333.46679628926, 11205.572205346314)}


def sh(cmd, cwd):
    env = {"PYTHONPATH": "/root", "PATH": "/usr/local/bin:/usr/bin:/bin", "DPOT_PATH": "/opt/DPOT", "HF_HOME": "/vol/hf"}
    r = subprocess.run(["python", *cmd], cwd=cwd, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    return r.stdout


@app.function(image=image, cpu=4, memory=8192, timeout=1800, volumes={"/vol": vol})
def smoke() -> str:
    import numpy as np
    import sys
    sys.path.insert(0, "/opt/DPOT")
    from platonic_pde.extract import load_dpot, load_poseidon, run_dpot, run_poseidon

    u = np.random.default_rng(0).normal(size=(2, 10, 128, 128)).astype(np.float32) * 0.3
    _, pu, _ = run_poseidon(load_poseidon("T"), u[:, -1], u[:, -1], 0.25, batch=2)
    _, du, _ = run_dpot(load_dpot("Ti"), u, u, batch=2)
    vol.commit()
    return f"smoke ok: poseidon out {pu.shape}, dpot out {du.shape}"


@app.function(image=image, cpu=2, memory=4096, timeout=1800, volumes={"/vol": vol})
def prefetch() -> str:
    """Download all checkpoints once, so parallel containers do not write the same cache files."""
    from huggingface_hub import hf_hub_download, snapshot_download

    for size in ["B"]:
        snapshot_download(f"camlab-ethz/Poseidon-{size}", allow_patterns=["config.json", "model.safetensors"])
    for size in ["Ti", "S"]:
        hf_hub_download("hzk17/DPOT", f"model_{size}.pth")
    vol.commit()
    return "checkpoints cached"


@app.function(image=image, cpu=16, memory=32768, timeout=3 * 3600, volumes={"/vol": vol})
def run_set(set_name: str, seed: int) -> str:
    import numpy as np

    root = Path(f"/vol/runs/seed{seed}")
    (root / "data").mkdir(parents=True, exist_ok=True)
    stim = root / "data" / f"stimuli_{set_name}.npz"
    feats = root / "data" / f"features_{set_name}"
    log = []
    if not stim.exists():
        log.append(sh([*MAKE[set_name], "--seed", str(BASE_SEED[set_name] + seed), "--out", str(stim)], "/root"))
        vol.commit()
    if seed == 0 and set_name in CHECKSUMS:
        S = np.load(stim)
        got = (float(np.abs(S["u_in"][:8]).astype(np.float64).sum()), float(np.abs(S["v_tgt"][-8:]).astype(np.float64).sum()))
        if not all(abs(g - r) / r < 1e-3 for g, r in zip(got, CHECKSUMS[set_name])):
            raise RuntimeError(f"seed 0 stimuli for {set_name} differ from the reference: {got}")
    log.append(sh(["/root/scripts/extract_v2.py", "--stimuli", str(stim), "--out", str(feats), "--models", *MODELS], "/root"))
    vol.commit()
    out_json = root / "results" / f"decompose_{set_name}.json"
    log.append(sh(["/root/scripts/decompose.py", str(stim), str(feats), str(out_json), "100"], "/root"))
    vol.commit()
    print("\n".join(log)[-4000:])
    return out_json.read_text()


@app.function(image=image, cpu=8, memory=32768, timeout=3 * 3600, volumes={"/vol": vol})
def analyse(set_name: str, seed: int, flags: str) -> str:
    """Re-run scripts/decompose.py with extra flags on features already in the volume (no re-extraction)."""
    import shlex

    root = Path(f"/vol/runs/seed{seed}")
    stim = root / "data" / f"stimuli_{set_name}.npz"
    feats = root / "data" / f"features_{set_name}"
    if not feats.exists():
        raise RuntimeError(f"no features for {set_name} seed {seed}: run the pipeline for this set first")
    out_json = Path("/tmp/analysis.json")
    sh(["/root/scripts/decompose.py", str(stim), str(feats), str(out_json), "100", *shlex.split(flags)], "/root")
    return out_json.read_text()


@app.local_entrypoint()
def main(sets: str = "v2,spec,forced", seeds: str = "0,1,2", smoke_test: bool = False, smoke: bool = False,
         analysis: str = "", tag: str = ""):
    if smoke or smoke_test:
        print(globals()["smoke"].remote())
        return
    if analysis:
        if not tag:
            raise SystemExit("--analysis needs --tag (output folder name)")
        jobs = [(s, int(k), analysis) for k in seeds.split(",") for s in sets.split(",")]
        out_dir = Path("results/analysis") / tag
        out_dir.mkdir(parents=True, exist_ok=True)
        for (s, k, _), res in zip(jobs, analyse.starmap(jobs, return_exceptions=True)):
            if isinstance(res, Exception):
                print(f"FAILED {s} seed {k}: {res}")
                continue
            (out_dir / f"{s}_seed{k}.json").write_text(res)
            print(f"saved {out_dir / f'{s}_seed{k}.json'}")
        subprocess.run(["python", "scripts/summarize_pipeline.py", str(out_dir)], check=False)
        return
    print(prefetch.remote())
    jobs = [(s, int(k)) for k in seeds.split(",") for s in sets.split(",")]
    out_dir = Path("results/pipeline")
    out_dir.mkdir(parents=True, exist_ok=True)
    for (s, k), res in zip(jobs, run_set.starmap(jobs, return_exceptions=True)):
        if isinstance(res, Exception):
            print(f"FAILED {s} seed {k}: {res}")
            continue
        (out_dir / f"{s}_seed{k}.json").write_text(res)
        print(f"saved {out_dir / f'{s}_seed{k}.json'}")
    subprocess.run(["python", "scripts/summarize_pipeline.py"], check=False)
