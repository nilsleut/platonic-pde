"""Run Walrus (polymathic-ai/walrus, 1.3B) on the platonic-pde stimuli on Modal. No local data needed.

Run from the repo root (the folder that contains platonic_pde/ and scripts/):
    python -m modal setup                                        # once, opens the browser
    python -m modal run scripts/modal_walrus.py --diagnose       # test adapter variants (one short GPU run)
    python -m modal run scripts/modal_walrus.py --dry-run        # stimuli + calibration only
    python -m modal run scripts/modal_walrus.py                  # full run, both stimulus sets

Steps:
1. Generates the stimulus sets on a Modal CPU container with the repo's own scripts (seeded, so
   identical to the reference files) and checks them against reference checksums.
2. Calibrates the number of input frames (6, 4 or 2, spacing 0.4) on every 8th stimulus; aborts
   if Walrus is not better than persistence (then the adapter is wrong).
3. Extracts 11 of the 40 processor blocks (last time step, mean- and 4x4-pooled) and one-step
   predictions, for the trained model and a weight-shuffled control.
4. Stores each layer as an N x N factor X' with X' X'^T = X X^T. Linear CKA, centring,
   regression residuals and cosine kNN computed on X' equal those on X; files stay small.
   Output: results/walrus_upload/<set>_<model>.npz (4 files) -> upload them.
"""
import json
import subprocess
from pathlib import Path

import modal

app = modal.App("platonic-pde-walrus")
vol = modal.Volume.from_name("platonic-pde", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install("torch==2.5.1", "torchvision==0.20.1", "torchaudio==2.5.1")
    .pip_install("git+https://github.com/PolymathicAI/walrus.git", "huggingface_hub", "numpy==1.26.4", "scipy")
    .add_local_python_source("platonic_pde")
    .add_local_dir("scripts", remote_path="/root/scripts")
)
STIM_CMDS = {
    "v2": ["python", "/root/scripts/make_stimuli.py", "--history", "--out", "/vol/stimuli/v2.npz"],
    "spec": ["python", "/root/scripts/make_spectrum_stimuli.py", "--out", "/vol/stimuli/spec.npz"],
}
# abs-sum of u_in[:8] and of v_tgt[-8:] in the reference files
CHECKSUMS = {"v2": (37982.514988024035, 11892.01248226757), "spec": (41333.46679628926, 11205.572205346314)}
BLOCKS = [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 39]


@app.function(image=image, cpu=8, memory=16384, timeout=3600, volumes={"/vol": vol})
def make_stimuli(set_name: str) -> str:
    import numpy as np

    path = Path(f"/vol/stimuli/{set_name}.npz")
    if not path.exists():
        subprocess.run(STIM_CMDS[set_name], check=True, cwd="/root", env={"PYTHONPATH": "/root", "PATH": "/usr/local/bin:/usr/bin:/bin"})
        vol.commit()
    S = np.load(path)
    got = (float(np.abs(S["u_in"][:8]).astype(np.float64).sum()), float(np.abs(S["v_tgt"][-8:]).astype(np.float64).sum()))
    ref = CHECKSUMS[set_name]
    ok = all(abs(g - r) / r < 1e-3 for g, r in zip(got, ref))
    if not ok:
        raise RuntimeError(f"stimuli {set_name} differ from the reference: {got} vs {ref}")
    return f"stimuli {set_name}: ok ({S['u_in'].shape[0]} flows, checksums match)"


@app.function(image=image, cpu=8, memory=16384, timeout=3600, volumes={"/vol": vol})
def make_calibration() -> str:
    """16 fresh flows (2 per family x viscosity) with snapshots every 0.05 from t=2.0 to 4.4."""
    import numpy as np

    from platonic_pde.ns2d import IC_FAMILIES, Grid, simulate

    path = Path("/vol/stimuli/calib.npz")
    if not path.exists():
        g = Grid(128)
        rng = np.random.default_rng(99)
        us, vs = [], []
        for fam in IC_FAMILIES:
            for nu in [1e-4, 4e-4, 1.6e-3, 6.4e-3]:
                o = simulate(IC_FAMILIES[fam](2, g, rng), nu, g, t_final=4.4, n_snap=89, dt=4e-3, keep=list(range(40, 89)))
                us.append(o["u"]); vs.append(o["v"])
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, u=np.concatenate(us), v=np.concatenate(vs))  # (16, 49, 128, 128), index 40 = t=4.0
        vol.commit()
    return "calibration flows ready"


@app.function(image=image, gpu="A100-40GB", timeout=3600, volumes={"/vol": vol})
def diagnose_walrus() -> str:
    """Test adapter variants against persistence on the calibration flows. One GPU run, no outputs."""
    import itertools

    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from the_well.data.datasets import BoundaryCondition, WellMetadata
    from walrus.data.well_to_multi_transformer import ChannelsFirstWithTimeFormatter

    dev = torch.device("cuda")
    C = np.load("/vol/stimuli/calib.npz")
    Ua, Va = C["u"], C["v"]
    cfg = OmegaConf.load(hf_hub_download("polymathic-ai/walrus", "extended_config.yaml", cache_dir="/vol/hf"))
    ckpt = torch.load(hf_hub_download("polymathic-ai/walrus", "walrus.pt", cache_dir="/vol/hf"),
                      map_location="cpu", weights_only=True)["app"]["model"]
    fmap = dict(cfg.data.field_index_map_override)
    vel = [fmap["velocity_x"], fmap["velocity_y"], fmap["velocity_z"]]
    formatter = ChannelsFirstWithTimeFormatter()
    revin = instantiate(cfg.trainer.revin)()
    P = BoundaryCondition["PERIODIC"].value
    meta = WellMetadata(dataset_name="platonic_pde", n_spatial_dims=3,
                        field_names={0: [], 1: ["velocity_x", "velocity_y", "velocity_z"], 2: []},
                        spatial_resolution=(128, 128, 1), scalar_names=[],
                        constant_field_names={0: [], 1: [], 2: []}, constant_scalar_names=[],
                        boundary_condition_types=[], n_files=[], n_trajectories_per_file=[],
                        n_steps_per_trajectory=[])
    model = instantiate(cfg.model, n_states=max(fmap.values()) + 1)
    model.load_state_dict(ckpt)
    model = model.to(dev).eval()

    @torch.no_grad()
    def predict(uh, vh, bf16):
        torch.manual_seed(0)
        u, v = torch.from_numpy(uh).float(), torch.from_numpy(vh).float()
        x = torch.stack([u, v, torch.zeros_like(u)], -1)[..., None, :]
        B = x.shape[0]
        b = {"input_fields": x.to(dev), "output_fields": x[:, -1:].to(dev),
             "constant_fields": torch.zeros(B, 128, 128, 1, 0, device=dev),
             "boundary_conditions": torch.tensor([[[P, P], [P, P], [P, P]]] * B, device=dev),
             "padded_field_mask": torch.tensor([True, True, False], device=dev),
             "field_indices": torch.tensor(vel, device=dev), "metadata": meta}
        inputs, _ = formatter.process_input(b, causal_in_time=model.causal_in_time, predict_delta=True, train=False)
        inputs = list(inputs)
        stats = revin.compute_stats(inputs[0], meta, epsilon=1e-5)
        norm = inputs[:]
        norm[0] = revin.normalize_stdmean(norm[0], stats)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            y = model(norm[0], norm[1], norm[2].tolist(), metadata=meta)
        if model.causal_in_time:
            y = y[-1:]
        y = inputs[0][-1:].float() + revin.denormalize_delta(y, stats)
        y = formatter.process_output(y, meta)[..., :3]
        return y[:, -1, :, :, 0, 0].float().cpu().numpy(), y[:, -1, :, :, 0, 1].float().cpu().numpy()

    rows = []
    for k, t_in, orient, bf16 in itertools.product([1, 2, 4, 8], [6, 3], ["normal", "axes_swapped", "axes_and_components_swapped"], [True, False]):
        idx = list(range(40 - k * (t_in - 1), 41, k))
        uh, vh, ut, vt = Ua[:, idx], Va[:, idx], Ua[:, 40 + k], Va[:, 40 + k]
        if orient == "axes_swapped":
            uh, vh, ut, vt = [a.swapaxes(-1, -2) for a in (uh, vh, ut, vt)]
        elif orient == "axes_and_components_swapped":
            uh, vh, ut, vt = vh.swapaxes(-1, -2), uh.swapaxes(-1, -2), vt.swapaxes(-1, -2), ut.swapaxes(-1, -2)
        pu, pv = [], []
        for s0 in range(0, 16, 8):
            a, b = predict(uh[s0:s0 + 8], vh[s0:s0 + 8], bf16)
            pu.append(a); pv.append(b)
        pu, pv = np.concatenate(pu), np.concatenate(pv)
        den = (ut**2 + vt**2).mean()
        err = float(np.sqrt(((pu - ut) ** 2 + (pv - vt) ** 2).mean() / den))
        pers = float(np.sqrt(((uh[:, -1] - ut) ** 2 + (vh[:, -1] - vt) ** 2).mean() / den))
        rows.append({"spacing": 0.05 * k, "t_in": t_in, "orient": orient, "bf16": bf16, "error": err,
                     "persistence": pers, "ratio": err / pers})
        print(f"spacing {0.05 * k:.2f}  t_in {t_in}  {orient:28s} bf16={bf16!s:5s}  error {err:.3f}  persistence {pers:.3f}  ratio {err / pers:.2f}", flush=True)
    rows.sort(key=lambda r: r["ratio"])
    return json.dumps({"best": rows[:5], "all": rows}, indent=1)


@app.function(image=image, gpu="A100-40GB", timeout=3 * 3600, volumes={"/vol": vol})
def run_walrus(set_name: str, dry_run: bool = False) -> str:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from huggingface_hub import hf_hub_download
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from the_well.data.datasets import BoundaryCondition, WellMetadata
    from walrus.data.well_to_multi_transformer import ChannelsFirstWithTimeFormatter

    dev = torch.device("cuda")
    S = np.load(f"/vol/stimuli/{set_name}.npz")
    U, V = S["u_hist"][:, -6:], S["v_hist"][:, -6:]
    UT, VT = S["u_tgt"], S["v_tgt"]
    N = U.shape[0]

    cfg = OmegaConf.load(hf_hub_download("polymathic-ai/walrus", "extended_config.yaml", cache_dir="/vol/hf"))
    ckpt = torch.load(hf_hub_download("polymathic-ai/walrus", "walrus.pt", cache_dir="/vol/hf"),
                      map_location="cpu", weights_only=True)["app"]["model"]
    vol.commit()
    fmap = dict(cfg.data.field_index_map_override)
    vel = [fmap["velocity_x"], fmap["velocity_y"], fmap["velocity_z"]]
    formatter = ChannelsFirstWithTimeFormatter()
    revin = instantiate(cfg.trainer.revin)()
    P = BoundaryCondition["PERIODIC"].value
    meta = WellMetadata(dataset_name="platonic_pde", n_spatial_dims=3,
                        field_names={0: [], 1: ["velocity_x", "velocity_y", "velocity_z"], 2: []},
                        spatial_resolution=(128, 128, 1), scalar_names=[],
                        constant_field_names={0: [], 1: [], 2: []}, constant_scalar_names=[],
                        boundary_condition_types=[], n_files=[], n_trajectories_per_file=[],
                        n_steps_per_trajectory=[])

    def build(shuffle=False):
        m = instantiate(cfg.model, n_states=max(fmap.values()) + 1)
        m.load_state_dict(ckpt)
        if shuffle:
            g = torch.Generator().manual_seed(0)
            with torch.no_grad():
                for p in m.parameters():
                    flat = p.view(-1)
                    flat.copy_(flat[torch.randperm(flat.numel(), generator=g)])
        return m.to(dev).eval()

    def batch_dict(idx, t_in):
        u = torch.from_numpy(U[idx, -t_in:]).float()
        v = torch.from_numpy(V[idx, -t_in:]).float()
        x = torch.stack([u, v, torch.zeros_like(u)], -1)[..., None, :]  # B T H W D=1 C=3
        ut, vt = torch.from_numpy(UT[idx]).float(), torch.from_numpy(VT[idx]).float()
        y = torch.stack([ut, vt, torch.zeros_like(ut)], -1)[:, None, :, :, None, :]
        B = len(idx)
        return {"input_fields": x.to(dev), "output_fields": y.to(dev),
                "constant_fields": torch.zeros(B, 128, 128, 1, 0, device=dev),
                "boundary_conditions": torch.tensor([[[P, P], [P, P], [P, P]]] * B, device=dev),
                "padded_field_mask": torch.tensor([True, True, False], device=dev),
                "field_indices": torch.tensor(vel, device=dev), "metadata": meta}

    store, shapes = {}, {}

    def hook_for(i):
        def hook(_m, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            shapes[i] = tuple(t.shape)
            if t.dim() == 6:  # T B C H W D -> last time step
                t = t[-1]
            t = t.float()
            B, C = t.shape[:2]
            tok = t.reshape(B, C, -1).transpose(1, 2)  # B L C
            side = int(round(tok.shape[1] ** 0.5))
            grid = tok[:, : side * side].reshape(B, side, side, C).permute(0, 3, 1, 2)
            store[i] = {"mean": tok.mean(1).cpu(), "grid4": F.adaptive_avg_pool2d(grid, 4).reshape(B, -1).cpu()}
        return hook

    @torch.no_grad()
    def predict(model, idx, t_in):
        torch.manual_seed(0)  # patch jitter is random: fixed so representations are reproducible
        b = batch_dict(idx, t_in)
        inputs, _ = formatter.process_input(b, causal_in_time=model.causal_in_time, predict_delta=True, train=False)
        inputs = list(inputs)
        stats = revin.compute_stats(inputs[0], meta, epsilon=1e-5)
        norm = inputs[:]
        norm[0] = revin.normalize_stdmean(norm[0], stats)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = model(norm[0], norm[1], norm[2].tolist(), metadata=meta)
        if model.causal_in_time:
            y = y[-1:]
        y = inputs[0][-1:].float() + revin.denormalize_delta(y, stats)
        y = formatter.process_output(y, meta)[..., :3]  # B T H W D C
        return y[:, -1, :, :, 0, 0].float().cpu().numpy(), y[:, -1, :, :, 0, 1].float().cpu().numpy()

    def rel(pu, pv, idx):
        tu, tv = UT[idx], VT[idx]
        return float(np.sqrt(((pu - tu) ** 2 + (pv - tv) ** 2).mean() / (tu**2 + tv**2).mean()))

    def gram_factor(X):
        K = X.astype(np.float64) @ X.astype(np.float64).T
        w, Q = np.linalg.eigh(K)
        return (Q * np.sqrt(np.clip(w, 0, None))).astype(np.float32)

    report = {"set": set_name, "n": int(N)}
    model = build()
    calib = np.arange(0, N, 8)
    pers = rel(U[calib, -1], V[calib, -1], calib)
    report["persistence_calib"] = pers
    errs = {}
    for t_in in [6, 4, 2]:
        pu, pv = [], []
        for s in range(0, len(calib), 4):
            a, b = predict(model, calib[s:s + 4], t_in)
            pu.append(a)
            pv.append(b)
        errs[t_in] = rel(np.concatenate(pu), np.concatenate(pv), calib)
    report["calibration_errors"] = errs
    t_in = min(errs, key=errs.get)
    report["t_in"] = t_in
    print(json.dumps(report, indent=1), flush=True)
    if errs[t_in] >= pers:
        raise RuntimeError(f"Walrus not better than persistence ({errs[t_in]:.3f} >= {pers:.3f}): adapter wrong, stopping.")

    for name, shuffle in [("walrus", False), ("walrus-shuf0", True)]:
        if shuffle:
            del model
            torch.cuda.empty_cache()
            model = build(shuffle=True)
        hooks = [model.blocks[i].register_forward_hook(hook_for(i)) for i in BLOCKS]
        feats = {f"blk{i}__{p}": [] for i in BLOCKS for p in ["mean", "grid4"]}
        pu, pv = [], []
        batches = [np.arange(0, 4)] if dry_run else [np.arange(s, min(s + 4, N)) for s in range(0, N, 4)]
        for idx in batches:
            a, b = predict(model, idx, t_in)
            pu.append(a)
            pv.append(b)
            for i in BLOCKS:
                for p in ["mean", "grid4"]:
                    feats[f"blk{i}__{p}"].append(store[i][p].numpy())
        for h in hooks:
            h.remove()
        report[f"{name}_hook_shapes"] = {str(k): list(v) for k, v in shapes.items()}
        if dry_run:
            continue
        pu, pv = np.concatenate(pu), np.concatenate(pv)
        report[f"{name}_error"] = rel(pu, pv, np.arange(N))
        out = {k: gram_factor(np.concatenate(v)) for k, v in feats.items()}
        Path("/vol/outputs").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(f"/vol/outputs/{set_name}_{name}.npz", pred_u=pu.astype(np.float16),
                            pred_v=pv.astype(np.float16), t_in=t_in, **out)
    report["persistence_all"] = rel(U[:, -1], V[:, -1], np.arange(N))
    vol.commit()
    return json.dumps(report, indent=1)


@app.local_entrypoint()
def main(sets: str = "v2,spec", dry_run: bool = False, diagnose: bool = False):
    if diagnose:
        print(make_calibration.remote())
        rep = diagnose_walrus.remote()
        Path("results/walrus_upload").mkdir(parents=True, exist_ok=True)
        Path("results/walrus_upload/diagnose_report.json").write_text(rep)
        print(rep[:3000])
        print("Done. Upload results/walrus_upload/diagnose_report.json.")
        return
    todo = sets.split(",")
    for msg in make_stimuli.map(todo):
        print(msg)
    out_dir = Path("results/walrus_upload")
    out_dir.mkdir(parents=True, exist_ok=True)
    for s, rep in zip(todo, run_walrus.map(todo, kwargs={"dry_run": dry_run})):
        print(rep)
        (out_dir / f"{s}_report.json").write_text(rep)
        if dry_run:
            continue
        for name in ["walrus", "walrus-shuf0"]:
            data = b"".join(vol.read_file(f"/outputs/{s}_{name}.npz"))
            (out_dir / f"{s}_{name}.npz").write_bytes(data)
            print(f"saved {out_dir / f'{s}_{name}.npz'} ({len(data) / 1e6:.1f} MB)")
    print("Done. Upload the files in results/walrus_upload.")
