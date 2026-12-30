"""EXPLORATORY (R3, 30 Dec 2026): classical prediction learned on other seeds, applied to a held-out seed.

python scripts/posthoc/pooled_seeds.py cache SET CACHE_DIR
python scripts/posthoc/pooled_seeds.py rotate SET TEST_SEED CACHE_DIR P3|P4
python scripts/posthoc/pooled_seeds.py summary

The six seeds of a set are 1152 flows. Test = one seed; training = the next 1, 2, 3 or 5 seeds (cyclic).
Every prediction here is linear in the training features, pred = W X_train with rows of W summing to 1, so residual
Gram matrices follow exactly from the 1152 x 1152 Gram matrix of each layer; no feature basis is needed.
Descriptions (log radial spectrum 10, coarse 4x4 field 39 = its true rank, 2D spectrum 20, with 4 blocks also sf 20):
principal components, block-wise residualisation and scaling are all learned on the training seeds only.
Predictors: linear (least squares); rbf (kernel ridge, median bandwidth); lin+rbf (sum kernel c*D D'/d + rbf, which can
extrapolate linearly and add nonlinear terms). Ridge strength (and c) per layer by exact leave-one-out on the training
flows. Pooling 4x4, Poseidon-B vs DPOT-S, embedding layers excluded.
Reported on the test seed: R2 out of sample (against the training mean), best-match CKA of the residuals for trained and
weight-shuffled models, and two nulls (95 %, 200 permutations): "null_rows" permutes the test residuals of model B;
"null_refit" permutes B's raw rows (within training and within test) before the prediction, as in decompose.py,
with the weights W of the unpermuted fit (50 permutations).
"insample" is the removal used so far (regression on the test seed itself), for comparison.
Nothing here is confirmatory: all six seeds have been analysed before.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import zellen as Z  # noqa: E402  (sets the thread count before numpy)
import numpy as np  # noqa: E402
import torch  # noqa: E402

RES = Z.PDE / "results" / "analysis" / "pooled_seeds"
MODELS, KINDS, n = ("poseidon-B", "dpot-S"), ("trained", "shuffled"), 192
LAMS, CS = np.logspace(-5, 3, 17), (1.0, 10.0, 100.0)


def cache(s, out):
    desc, G = {q: [] for q in ("spec", "coarse", "spec2d", "sf")}, {}
    for k in range(6):
        with np.load(Z.PDE / "data" / f"seed{k}" / f"stimuli_{s}.npz") as d:
            u, v = d["u_in"].astype(np.float64), d["v_in"].astype(np.float64)
        g = Z.Grid(u.shape[-1])
        w, m = Z.vorticity_from_velocity(u, v, g), u.shape[-1]
        ek = (np.abs(np.fft.fft2(u)) ** 2 + np.abs(np.fft.fft2(v)) ** 2) / m**4
        kk = np.fft.fftfreq(m, 1 / m)
        kr, sel = np.sqrt(kk[:, None] ** 2 + kk[None] ** 2).astype(int), np.abs(kk) <= 8
        desc["spec"].append(np.log(np.stack([np.bincount(kr.ravel(), weights=e.ravel(), minlength=32)[1:32] for e in ek]) + 1e-14))
        desc["coarse"].append(np.concatenate([a.reshape(n, 4, m // 4, 4, m // 4).mean((2, 4)).reshape(n, -1) for a in (u, v, w)], 1))
        desc["spec2d"].append(np.log(ek[:, sel][:, :, sel].reshape(n, -1) + 1e-14))
        desc["sf"].append(Z.sf_block(u, v, g))
    for m in MODELS:
        for kind, suf in zip(KINDS, ("", "-shuf0")):
            fs = [np.load(Z.PDE / "data" / f"seed{k}" / f"features_{s}" / f"{m}{suf}.npz") for k in range(6)]
            for q in sorted(q for q in fs[0].files if q.endswith("__grid4") and q.split("__")[0] not in ("emb", "tagg")):
                X = torch.from_numpy(np.concatenate([f[q] for f in fs]).astype(np.float64))
                X -= X.mean(0)
                G[f"{m}|{kind}|{q}"] = (X @ X.T).numpy()
    np.savez(Path(out) / f"{s}.npz", **{f"desc_{q}": np.concatenate(x) for q, x in desc.items()}, **G)


def design(raw, tr, te, blocks):
    """Training-only PCs, each block residualised on the previous ones; returns standardised D_train, D_test."""
    Dtr, Dte = np.zeros((len(tr), 0)), np.zeros((len(te), 0))
    for q, k in blocks:
        a, b = raw[q][tr].copy(), raw[q][te].copy()
        if q == "sf":
            pos = (a > 0).all(0)
            lo = a[:, pos].min(0)
            a[:, pos], b[:, pos] = np.log(a[:, pos]), np.log(np.maximum(b[:, pos], lo * 1e-3))
            mu, sd = a.mean(0), a.std(0) + 1e-12
            a, b = (a - mu) / sd, (b - mu) / sd
        Atr, Ate = (np.column_stack([D, np.ones(len(D))]) for D in (Dtr, Dte))
        beta = np.linalg.lstsq(Atr, a, rcond=None)[0]
        a, b = a - Atr @ beta, b - Ate @ beta
        V = np.linalg.svd(a, full_matrices=False)[2][:k].T
        a, b = a @ V, b @ V
        Dtr, Dte = np.column_stack([Dtr, a / a.std(0)]), np.column_stack([Dte, b / a.std(0)])
    return Dtr, Dte


def linear_W(Dtr, Dte):
    return np.column_stack([Dte, np.ones(len(Dte))]) @ np.linalg.pinv(np.column_stack([Dtr, np.ones(len(Dtr))]))


class Kernel:
    """Kernel ridge on centred features; W chosen per layer by exact LOO from the layer's training Gram matrix."""

    def __init__(self, Dtr, Dte, cs):
        d2 = lambda a, b: np.maximum((a**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2 * a @ b.T, 0)  # noqa: E731
        q, self.opt = d2(Dtr, Dtr), []
        bw = np.median(q[q > 1e-9])
        for c in cs:
            Kt = np.exp(-q / bw) + c * Dtr @ Dtr.T / Dtr.shape[1]
            Ks = np.exp(-d2(Dte, Dtr) / bw) + c * Dte @ Dtr.T / Dtr.shape[1]
            w, Q = np.linalg.eigh(Kt)
            self.opt.append((c, np.clip(w, 0, None), Q, Ks))

    def W(self, Gtr):
        Gc = Gtr - Gtr.mean(0)
        Gc = Gc - Gc.mean(1, keepdims=True)
        Gf, best = Gc.astype(np.float32), (np.inf,)       # float32 only for choosing lambda and c
        for c, w, Q, Ks in self.opt:
            Qf = Q.astype(np.float32)
            T, seen = Qf.T @ Gf @ Qf, {}

            def loo(i):
                if i not in seen:
                    h = (LAMS[i] / (w + LAMS[i])).astype(np.float32)      # I - H
                    Qh = Qf * h
                    seen[i] = float((((Qh @ T) * Qh).sum(1) / (Qh * Qf).sum(1) ** 2).sum())
                return seen[i]

            i = min(range(0, len(LAMS), 4), key=loo)                      # coarse grid, then refine around the best
            for step in (2, 1):
                i = min((x for x in (i - step, i, i + step) if 0 <= x < len(LAMS)), key=loo)
            if seen[i] < best[0]:
                best = (seen[i], c, LAMS[i], Q, w, Ks, float((w / (w + LAMS[i])).sum()))
        _, c, lam, Q, w, Ks, dof = best
        A = ((Ks @ Q) / (w + lam)) @ Q.T
        return A + (1 - A.sum(1, keepdims=True)) / A.shape[1], {"c": c, "lambda": float(lam), "dof": dof}


def resid_gram(G, tr, te, W):
    GW = G[np.ix_(te, tr)] @ W.T
    return G[np.ix_(te, te)] - GW - GW.T + W @ G[np.ix_(tr, tr)] @ W.T


def norm(K):
    K = K - K.mean(0)
    K = K - K.mean(1, keepdims=True)
    return K / np.linalg.norm(K)


def rotate(s, t, cdir, lab):
    with np.load(Path(cdir) / f"{s}.npz") as d:
        raw = {q: d[f"desc_{q}"] for q in ("spec", "coarse", "spec2d", "sf")}
        G = {q: d[q] for q in d.files if "|" in q}
    te = np.arange(t * n, (t + 1) * n)
    B3 = [("spec", 10), ("coarse", 39), ("spec2d", 20)]
    rg = np.random.default_rng(t)
    names = {(m, k): [q for q in G if q.startswith(f"{m}|{k}|")] for m in MODELS for k in KINDS}

    def evaluate(tr, get_W):
        W, info, R, r2 = {}, {}, {}, {}
        for q, g in G.items():
            W[q], info[q] = get_W(g[np.ix_(tr, tr)])
            K = resid_gram(g, tr, te, W[q])
            ref = resid_gram(g, tr, te, np.full((n, len(tr)), 1 / len(tr)))
            R[q], r2[q] = norm(K), 1 - np.trace(K) / np.trace(ref)
        res = {}
        for k in KINDS:
            Ka, Kb = ([R[q] for q in names[m, k]] for m in MODELS)
            res[f"cka_{k}"] = Z.best(Ka, Kb)
            res[f"r2_{k}"] = {m: float(np.mean([r2[q] for q in names[m, k]])) for m in MODELS}
        Ka, Bn = [R[q] for q in names[MODELS[0], "trained"]], names[MODELS[1], "trained"]
        nul = []
        for _ in range(200):
            p = rg.permutation(n)
            nul.append(Z.best(Ka, [R[q][np.ix_(p, p)] for q in Bn]))
        res["null_rows95"] = float(np.quantile(nul, 0.95))
        nul = []
        for _ in range(50):
            p, r = np.arange(len(raw["spec"])), rg.permutation(n)
            p[te] = te[r]
            if not np.array_equal(tr, te):
                p[tr] = rg.permutation(tr)
            nul.append(Z.best(Ka, [norm(resid_gram(G[q][np.ix_(p, p)], tr, te, W[q])) for q in Bn]))
        res["null_refit95"] = float(np.quantile(nul, 0.95))
        fits = [info[q] for m in MODELS for q in names[m, "trained"] if info[q]]
        if fits:
            res["fit_trained"] = {x: [min(f[x] for f in fits), float(np.median([f[x] for f in fits])), max(f[x] for f in fits)] for x in fits[0]}
        return res

    r, blocks = {}, B3 + ([("sf", 20)] if lab == "P4" else [])
    D0 = design(raw, te, te, blocks)[0]
    W0 = linear_W(D0, D0)
    r["insample"] = evaluate(te, lambda g: (W0, None))
    for m in (1, 2, 3, 5):
        tr = np.concatenate([np.arange(((t + j) % 6) * n, ((t + j) % 6 + 1) * n) for j in range(1, m + 1)])
        Dtr, Dte = design(raw, tr, te, blocks)
        Wl, rbf, both = linear_W(Dtr, Dte), Kernel(Dtr, Dte, (0.0,)), Kernel(Dtr, Dte, CS)
        r[str(m * n)] = {"linear": evaluate(tr, lambda g: (Wl, None)), "rbf": evaluate(tr, rbf.W), "lin+rbf": evaluate(tr, both.W)}
    (RES / f"{s}_test{t}_{lab}.json").write_text(json.dumps(r, indent=1))


def summary():
    S = {}
    for s in ("decay_matched", "forced"):
        for lab in ("P3", "P4"):
            C = [json.loads((RES / f"{s}_test{t}_{lab}.json").read_text()) for t in range(6)]
            for size in ("insample", "192", "384", "576", "960"):
                for pred in ([None] if size == "insample" else ["linear", "rbf", "lin+rbf"]):
                    c = [x[size] if pred is None else x[size][pred] for x in C]
                    row = {q: [x[q] for x in c] for q in ("cka_trained", "cka_shuffled", "null_rows95", "null_refit95")}
                    for k in KINDS:
                        for m in MODELS:
                            row[f"r2_{k}_{m}"] = [x[f"r2_{k}"][m] for x in c]
                    S[f"{s}/{lab}/{size}/{pred or 'linear'}"] = {q: {"mean": float(np.mean(v)), "min": min(v), "max": max(v)} for q, v in row.items()}
    (RES / "summary.json").write_text(json.dumps(S, indent=1))
    for q, v in S.items():
        f = lambda x: "%.3f [%.3f,%.3f]" % (v[x]["mean"], v[x]["min"], v[x]["max"])  # noqa: E731
        print(f"{q:36s} R2 P {v['r2_trained_poseidon-B']['mean']:.3f} D {v['r2_trained_dpot-S']['mean']:.3f} | trained {f('cka_trained')} shuffled {f('cka_shuffled')}"
              f" null rows {v['null_rows95']['mean']:.3f} refit {v['null_refit95']['mean']:.3f}")


if __name__ == "__main__":
    RES.mkdir(parents=True, exist_ok=True)
    {"cache": lambda a: cache(a[0], a[1]), "rotate": lambda a: rotate(a[0], int(a[1]), a[2], a[3]), "summary": lambda a: summary()}[sys.argv[1]](sys.argv[2:])
