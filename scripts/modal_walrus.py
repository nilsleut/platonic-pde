"""Run Walrus (polymathic-ai/walrus, 1.3B) on the platonic-pde stimuli on a Modal GPU.

Usage (from the repo root, with Modal set up via `pip install modal && modal setup`):
    modal run scripts/modal_walrus.py                       # all stimulus sets found in data/
    modal run scripts/modal_walrus.py --sets v2             # only stimuli v2
    modal run scripts/modal_walrus.py --sets spec --dry-run # shapes + plausibility only

What it does, per stimulus set:
1. Uploads the last 6 history frames and the target of each stimulus to a Modal volume.
2. Calibrates the number of input frames (6, 4 or 2, spacing 0.4) on every 8th stimulus and
   keeps the best. Aborts if Walrus is not better than persistence: then the adapter is wrong.
3. Extracts activations (11 of the 40 processor blocks, last time step, mean- and 4x4-pooled)
   and one-step predictions for the trained model and a weight-shuffled control.
4. Writes data/features_<set>/walrus.npz and walrus-shuf0.npz locally, in the same format as
   the Poseidon and DPOT files, so scripts/analyse_cross.py and the spectrum test pick them up.
"""
import io
import json
from pathlib import Path

import modal

APP = modal.App("platonic-pde-walrus")
VOL = modal.Volume.from_name("platonic-pde", create_if_missing=True)
IMAGE = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install("torch==2.5.1", "torchvision==0.20.1", "torchaudio==2.5.1")
    .pip_install("git+https://github.com/PolymathicAI/walrus.git", "huggingface_hub", "numpy==1.26.4")
)
SETS = {"v2": "data/stimuli_v2_hist.npz", "spec": "data/stimuli_spec.npz"}
FEATURE_DIRS = {"v2": "data/features_v2", "spec": "data/features_spec"}
BLOCKS = [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 39]


@APP.function(image=IMAGE, gpu="A100-40GB", timeout=3 * 3600, volumes={"/vol": VOL})
def run(set_name: str, dry_run: bool = False) -> str:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from huggingface_hub import hf_hub_download
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from the_well.data.datasets import BoundaryCondition, WellMetadata
    from walrus.data.well_to_multi_transformer import ChannelsFirstWithTimeFormatter

    dev = torch.device("cuda")
    S = np.load(f"/vol/inputs/{set_name}.npz")
    U, V, UT, VT = S["u_hist"], S["v_hist"], S["u_tgt"], S["v_tgt"]  # (N, 6, 128, 128), (N, 128, 128)
    N = U.shape[0]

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
            if t.dim() == 6:      # T B C H W D -> last time step
                t = t[-1]
            t = t.float()          # B C H W D
            B, C = t.shape[:2]
            tok = t.reshape(B, C, -1).transpose(1, 2)  # B L C
            side = int(round(tok.shape[1] ** 0.5))
            grid = tok[:, : side * side].reshape(B, side, side, C).permute(0, 3, 1, 2)
            store[i] = {"mean": tok.mean(1).cpu(), "grid4": F.adaptive_avg_pool2d(grid, 4).reshape(B, -1).cpu()}
        return hook

    @torch.no_grad()
    def predict(model, idx, t_in):
        torch.manual_seed(0)  # patch jitter is random: fix it so representations are reproducible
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
            pu.append(a); pv.append(b)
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
        rng = [np.arange(0, 4)] if dry_run else [np.arange(s, min(s + 4, N)) for s in range(0, N, 4)]
        for idx in rng:
            a, b = predict(model, idx, t_in)
            pu.append(a); pv.append(b)
            for i in BLOCKS:
                for p in ["mean", "grid4"]:
                    feats[f"blk{i}__{p}"].append(store[i][p].numpy())
        for h in hooks:
            h.remove()
        report[f"{name}_hook_shapes"] = {str(k): v for k, v in shapes.items()}
        if dry_run:
            continue
        pu, pv = np.concatenate(pu), np.concatenate(pv)
        report[f"{name}_error"] = rel(pu, pv, np.arange(N))
        out = {k: np.concatenate(v).astype(np.float32) for k, v in feats.items()}
        Path("/vol/outputs").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(f"/vol/outputs/{set_name}_{name}.npz", pred_u=pu, pred_v=pv, **out)
    report["persistence_all"] = rel(U[:, -1], V[:, -1], np.arange(N))
    VOL.commit()
    return json.dumps(report, indent=1)


@APP.local_entrypoint()
def main(sets: str = "v2,spec", dry_run: bool = False):
    import numpy as np

    todo = [s for s in sets.split(",") if Path(SETS[s]).exists()]
    for s in todo:
        S = np.load(SETS[s])
        buf = io.BytesIO()
        np.savez(buf, u_hist=S["u_hist"][:, -6:], v_hist=S["v_hist"][:, -6:], u_tgt=S["u_tgt"], v_tgt=S["v_tgt"])
        with VOL.batch_upload(force=True) as up:
            up.put_file(io.BytesIO(buf.getvalue()), f"/inputs/{s}.npz")
        print(f"uploaded {s} ({len(buf.getvalue()) / 1e6:.0f} MB)")
    for s, rep in zip(todo, run.map(todo, kwargs={"dry_run": dry_run})):
        print(rep)
        Path("results").mkdir(exist_ok=True)
        Path(f"results/walrus_{s}_report.json").write_text(rep)
        if dry_run:
            continue
        Path(FEATURE_DIRS[s]).mkdir(parents=True, exist_ok=True)
        for name in ["walrus", "walrus-shuf0"]:
            data = b"".join(VOL.read_file(f"/outputs/{s}_{name}.npz"))
            Path(f"{FEATURE_DIRS[s]}/{name}.npz").write_bytes(data)
            print("saved", f"{FEATURE_DIRS[s]}/{name}.npz")
