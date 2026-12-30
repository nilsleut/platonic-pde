"""EXPLORATORY calibration (E2): can the R3 procedure tell shared non-classical from shared classical structure?

python scripts/posthoc/calibration.py base SET CACHE_DIR           (real-layer statistics and fields, once per set)
python scripts/posthoc/calibration.py parts SET CACHE_DIR WHICH     (building blocks; WHICH = pilot, main0 .. main4)
python scripts/posthoc/calibration.py pilot SET CACHE_DIR ROTATION  (tuning only: procedure (a), pilot pairs)
python scripts/posthoc/calibration.py run SET CACHE_DIR ROTATION    (procedures (a), (b) and curve for (c))
python scripts/posthoc/calibration.py summary
CACHE_DIR holds SET.npz from `pooled_seeds.py cache`. Rule: PREREG.md, "Calibration, exploratory".

Synthetic model = [L, sqrt(1-rho) U, sqrt(rho) S] on the 1152 existing flows (orthogonal feature blocks):
  L   linear classical part of a randomly drawn real layer (Poseidon-B for model A, DPOT-S for model B), so eigenvalue
      decay and linear R2 are those of the real models;
  U   not shared: 64 random functions of the input field from the model's own random convolutional network;
  S   shared by both models: 64 functions, S1a / S1b / S2 (below), or for S3 half S1b and half S2.
U and S are made linearly unpredictable from the descriptions (regression on all flows), standardised, and scaled with
the eigenvalue decay and total variance of the real layer's linear residual.
  S1a cos(w.d + phase), d = 6 leading description PCs (2 spectrum, 4 coarse field), rms |w| = 0.7
  S1b the same over all 69 description PCs, rms |w| = 0.5; S1bhard: rms |w| = 2 (not learnable from 960 flows)
  S2  random linear functionals of the vorticity in the band 6 <= |k| <= 12, normalised per flow by the band rms,
      then tanh: phases of the fine field, which none of the descriptions contain
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pooled_seeds as P  # noqa: E402  (sets the thread count before numpy)
import numpy as np  # noqa: E402
import torch  # noqa: E402

Z, n, NF, Q = P.Z, 192, 1152, 64
RES = Z.PDE / "results" / "analysis" / "calibration"
BLOCKS = [("spec", 10), ("coarse", 39), ("spec2d", 20)]
PILOT, THRESH, EVAL = range(9000, 9006), range(100, 110), range(200, 220)
SCEN = {"S0": [], "S1a": ["S1a"], "S1b": ["S1b0.5"], "S2": ["S2"], "S2half": ["S2"], "S3": ["S1b0.5", "S2"], "S1bhard": ["S1b2.0"]}
RHO = {  # shared part of the residual variance; interpolated in the pilot to a residual CKA (a) of 0.44; S2half = S2 / 2
    "decay_matched": {"S0": 0.0, "S1a": 0.400, "S1b": 0.383, "S2": 0.355, "S2half": 0.1775, "S3": 0.414, "S1bhard": 0.367},
    "forced": {"S0": 0.0, "S1a": 0.404, "S1b": 0.419, "S2": 0.369, "S2half": 0.1845, "S3": 0.441, "S1bhard": 0.385}}
SIZES = (160, 240, 320, 480)


def fields(s):
    out = []
    for k in range(6):
        with np.load(Z.PDE / "data" / f"seed{k}" / f"stimuli_{s}.npz") as d:
            u, v = d["u_in"].astype(np.float64), d["v_in"].astype(np.float64)
        w = Z.vorticity_from_velocity(u, v, Z.Grid(u.shape[-1]))
        out.append(np.stack([u, v, w], 1))
    return np.concatenate(out)


def unique_part(x32, seed):
    """64 random functions of the field: own random conv network, 4x4 pooling, random projection of whitened outputs."""
    g = torch.Generator().manual_seed(seed)
    h = x32
    for a, b in ((3, 32), (32, 64)):
        f = torch.randn(b, a, 5, 5, generator=g) / (a * 25) ** 0.5
        h = torch.nn.functional.conv2d(torch.nn.functional.pad(h, (2, 2, 2, 2), mode="circular"), f)
        h = h / h.std((0, 2, 3), keepdim=True) + 0.5 * torch.randn(1, b, 1, 1, generator=g)
        h = torch.relu(h) if b == 32 else torch.tanh(h)
    h = torch.nn.functional.adaptive_avg_pool2d(h, 4).flatten(1).double()
    return h


def base(s, cdir):
    with np.load(Path(cdir) / f"{s}.npz") as d:
        raw = {q: d[f"desc_{q}"] for q in ("spec", "coarse", "spec2d")}
        G = {q: d[q] for q in d.files if "|trained|" in q}
    al = np.arange(NF)
    D = P.design(raw, al, al, BLOCKS)[0]
    U1 = np.linalg.svd(np.column_stack([D, np.ones(NF)]), full_matrices=False)[0]
    real = {}
    for q, g in G.items():
        w, V = np.linalg.eigh(g)
        X = V * np.sqrt(np.clip(w, 0, None))
        C = U1.T @ X
        R = g - U1 @ (U1.T @ g)
        R = R - (R @ U1) @ U1.T
        ev = np.clip(np.linalg.eigvalsh(R)[::-1], 0, None)
        l, Vl = np.linalg.eigh(C @ C.T)                      # L in at most 70 feature dimensions
        amp = np.sqrt(ev[:Q] / ev[:Q].sum() * ev.sum() / NF)
        real[q] = (U1 @ (Vl * np.sqrt(np.clip(l, 0, None))), amp)
    F = fields(s)
    what = np.fft.fft2(F[:, 2])
    kk = np.fft.fftfreq(F.shape[-1], 1 / F.shape[-1])
    k = np.sqrt(kk[:, None] ** 2 + kk[None] ** 2)
    band = (k >= 6) & (k <= 12)
    wb = what[:, band]
    wb = wb / np.sqrt((np.abs(wb) ** 2).mean(1, keepdims=True))
    x = torch.from_numpy(F.astype(np.float32))
    x32 = torch.nn.functional.adaptive_avg_pool2d(x / x.std((0, 2, 3), keepdim=True), 32)
    out = {"D": D, "U1": U1, "wb": wb, "x32": x32.numpy()}
    for i, m in enumerate(P.MODELS):
        for j, q in enumerate([q for q in G if q.startswith(m)]):
            out[f"L{i}_{j}"], out[f"amp{i}_{j}"] = real[q]
    np.savez(Path(cdir) / f"cal_{s}_base.npz", **out)


def parts(s, cdir, seeds):
    with np.load(Path(cdir) / f"cal_{s}_base.npz") as f:
        B = {q: f[q] for q in f.files}
    D, U1, wb, x32, out = B["D"], B["U1"], B["wb"], torch.from_numpy(B["x32"]), {}
    clean = lambda F: (lambda R: R / R.std(0))(F - U1 @ (U1.T @ F))  # noqa: E731
    for seed in seeds:
        r = np.random.default_rng(seed)
        for i in (0, 1):
            j = r.integers(sum(q.startswith(f"L{i}_") for q in B))
            out[f"{seed}|L{i}"], out[f"{seed}|amp{i}"] = B[f"L{i}_{j}"], B[f"amp{i}_{j}"]
            h = unique_part(x32, 10 * seed + i).numpy()
            h = h - U1 @ (U1.T @ h)
            V, sv = np.linalg.svd(h, full_matrices=False)[:2]
            keep = min(int((sv > sv[0] * 1e-3).sum()), 256)
            out[f"{seed}|U{i}"] = clean(V[:, :keep] @ r.standard_normal((keep, Q)))
        d6 = D[:, [0, 1, 10, 11, 12, 13]]
        ph = lambda: r.uniform(0, 2 * np.pi, Q)  # noqa: E731
        out[f"{seed}|S1a"] = clean(np.cos(d6 @ r.standard_normal((6, Q)) / 6**0.5 * 0.7 + ph()))
        W, b = r.standard_normal((69, Q)) / 69**0.5, ph()
        for width in (0.5, 2.0):
            out[f"{seed}|S1b{width}"] = clean(np.cos(width * D @ W + b))
        c = r.standard_normal((wb.shape[1], Q)) + 1j * r.standard_normal((wb.shape[1], Q))
        f = (wb @ c).real
        out[f"{seed}|S2"] = clean(np.tanh(f / f.std(0)))
    return out


def model(d, seed, i, scen, rho):
    a = d[f"{seed}|amp{i}"]
    S = SCEN[scen]
    X = [d[f"{seed}|L{i}"], np.sqrt(1 - rho) * d[f"{seed}|U{i}"] * a]
    return np.concatenate(X + [np.sqrt(rho / len(S)) * d[f"{seed}|{q}"] * a for q in S], 1)


def fit(K, Xtr, Xte):
    """Residuals on the test flows; same choice of lambda and c and same prediction as pooled_seeds.Kernel.W."""
    mu, best, L = Xtr.mean(0), (np.inf,), P.LAMS
    for c, w, V, Ks in K.opt:
        VX, V2, seen = V.T @ (Xtr - mu), V**2, {}

        def loo(i):
            if i not in seen:
                h = L[i] / (w + L[i])
                seen[i] = float((((V @ (h[:, None] * VX)) ** 2).sum(1) / (V2 @ h) ** 2).sum())
            return seen[i]

        i = min(range(0, len(L), 4), key=loo)
        for step in (2, 1):
            i = min((x for x in (i - step, i, i + step) if 0 <= x < len(L)), key=loo)
        if seen[i] < best[0]:
            best = (seen[i], c, L[i], V, w, Ks, VX)
    _, c, lam, V, w, Ks, VX = best
    return Xte - mu - Ks @ (V @ (VX / (w + lam)[:, None])), lam


def cka(A, B):
    A, B = A - A.mean(0), B - B.mean(0)
    return float((A.T @ B).__pow__(2).sum() / np.linalg.norm(A.T @ A) / np.linalg.norm(B.T @ B))


def load(s, cdir, t, which):
    d = {}
    for x in which:
        with np.load(Path(cdir) / f"cal_{s}_{x}.npz") as f:
            d.update({q: f[q] for q in f.files})
    with np.load(Path(cdir) / f"{s}.npz") as c:
        raw = {q: c[f"desc_{q}"] for q in ("spec", "coarse", "spec2d")}
    te = np.arange(t * n, (t + 1) * n)
    return d, raw, te, np.setdiff1d(np.arange(NF), te)


def kernel(raw, tr, te):
    return P.Kernel(*P.design(raw, tr, te, BLOCKS), P.CS)


def pilot(s, cdir, t):
    """Tuning targets only: predictability of the shared parts and procedure (a) as a function of rho."""
    d, raw, te, tr = load(s, cdir, t, ["pilot"])
    K, Wl, out = kernel(raw, tr, te), P.linear_W(*P.design(raw, tr, te, BLOCKS)), {}
    tot = lambda X: ((X[te] - X[tr].mean(0)) ** 2).sum()  # noqa: E731
    for part in ("U0", "S1a", "S1b0.5", "S1b2.0", "S2"):
        out[f"R2 of {part}"] = float(np.mean([1 - (fit(K, X[tr], X[te])[0] ** 2).sum() / tot(X) for X in (d[f"{q}|{part}"] * d[f"{q}|amp0"] for q in PILOT)]))
    for scen in SCEN:
        for rho in (0.0,) if scen == "S0" else (0.3, 0.4, 0.5):
            v = []
            for q in PILOT:
                X = [model(d, q, i, scen, rho) for i in (0, 1)]
                R = [fit(K, x[tr], x[te])[0] for x in X]
                lin = [((x[te] - Wl @ x[tr]) ** 2).sum() for x in X]
                v.append((cka(*R), np.mean([1 - e / tot(x) for e, x in zip(lin, X)]), np.mean([1 - (r**2).sum() / e for r, e in zip(R, lin)])))
            out[f"{scen} rho={rho}"] = [float(x) for x in np.mean(v, 0)]
    x = model(d, 9000, 0, "S1b", 0.4)                           # check against the R3 code
    g = x @ x.T
    W, info = K.W(g[np.ix_(tr, tr)])
    r, lam = fit(K, x[tr], x[te])
    out["check"] = [float(np.abs(P.norm(P.resid_gram(g, tr, te, W)) - P.norm(r @ r.T)).max()), info["lambda"], float(lam)]
    (Path(cdir) / f"pilot_{s}_{t}.json").write_text(json.dumps(out))


class Memo:
    """fit() for many models built from the same blocks: LOO errors and residuals are additive over feature columns."""

    def __init__(self, K, tr, te):
        self.K, self.tr, self.te, self.m = K, tr, te, {}

    def col(self, key, X):
        if key not in self.m:
            mu = X[self.tr].mean(0)
            self.m[key] = {"VX": [V.T @ (X[self.tr] - mu) for _, _, V, _ in self.K.opt], "te": X[self.te] - mu}
        return self.m[key]

    def loo(self, key, X, k, i):
        m = self.col(key, X)
        if (k, i) not in m:
            _, w, V, _ = self.K.opt[k]
            h = P.LAMS[i] / (w + P.LAMS[i])
            m[k, i] = (((V @ (h[:, None] * m["VX"][k])) / (V**2 @ h)[:, None]) ** 2).sum(0)
        return m[k, i]

    def resid(self, key, X, k, i):
        m = self.col(key, X)
        if ("r", k, i) not in m:
            _, w, V, Ks = self.K.opt[k]
            m["r", k, i] = m["te"] - Ks @ (V @ (m["VX"][k] / (w + P.LAMS[i])[:, None]))
        return m["r", k, i]

    def fit(self, B):
        """B: list of (key, block, column weights)."""
        best = (np.inf,)
        for k in range(len(self.K.opt)):
            f = lambda i: sum(float((self.loo(q, X, k, i) * a**2).sum()) for q, X, a in B)  # noqa: E731
            i = min(range(0, len(P.LAMS), 4), key=f)
            for step in (2, 1):
                i = min((x for x in (i - step, i, i + step) if 0 <= x < len(P.LAMS)), key=f)
            if f(i) < best[0]:
                best = (f(i), k, i)
        return np.concatenate([self.resid(q, X, best[1], best[2]) * a for q, X, a in B], 1)


def blocks(d, seed, i, scen, rho):
    a, S = d[f"{seed}|amp{i}"], SCEN[scen]
    return [(f"{seed}|L{i}", d[f"{seed}|L{i}"], np.ones(1)), (f"{seed}|U{i}", d[f"{seed}|U{i}"], np.sqrt(1 - rho) * a)] + [
        (f"{seed}|{q}", d[f"{seed}|{q}"], np.sqrt(rho / len(S)) * a) for q in S]


def halves(s, t, tr):
    """Two disjoint halves of the training flows, balanced over initial-condition family x viscosity; nested subsets."""
    lab = []
    for k in range(6):
        with np.load(Z.PDE / "data" / f"seed{k}" / f"stimuli_{s}.npz") as f:
            lab += [f"{a}{b}" for a, b in zip(f["family"], f["nu"])]
    lab, r = np.array(lab), np.random.default_rng(50 + t)
    cells = [r.permutation(tr[lab[tr] == c]) for c in np.unique(lab)]
    assert [len(c) for c in cells] == [240] * 4
    order = np.stack(cells, 1)                                    # every row holds one flow of each cell
    return {N: (order[: N // 4].ravel(), order[120 : 120 + N // 4].ravel()) for N in SIZES}


def run(s, cdir, t, check=False):
    which = ["pilot"] if check else [f"main{x}" for x in range(5)]
    d, raw, te, tr = load(s, cdir, t, which)
    jobs = [("S1b", q) for q in PILOT[:2]] if check else [("S1b", q) for q in THRESH] + [(x, q) for x in SCEN for q in EVAL]
    out = {f"{x}|{q}": {} for x, q in jobs}
    M = Memo(kernel(raw, tr, te), tr, te)
    for x, q in jobs:
        R = [M.fit(blocks(d, q, i, x, RHO[s][x])) for i in (0, 1)]
        out[f"{x}|{q}"]["a"] = cka(*R)
        if check:
            Y = [model(d, q, i, x, RHO[s][x]) for i in (0, 1)]
            print("difference to fit():", abs(cka(*[fit(M.K, y[tr], y[te])[0] for y in Y]) - cka(*R)))
    H = halves(s, t, tr)
    for N, hs in H.items():
        assert not set(hs[0]) & set(hs[1]) and len(set(hs[0])) == N
        Ms = [Memo(kernel(raw, h, te), h, te) for h in hs]
        for x, q in jobs:
            R = [[m.fit(blocks(d, q, i, x, RHO[s][x])) for m in Ms] for i in (0, 1)]
            out[f"{x}|{q}"][f"b{N}"] = (cka(R[0][0], R[1][1]) + cka(R[0][1], R[1][0])) / 2
    if not check:
        (RES / f"{s}_test{t}.json").write_text(json.dumps(out, indent=1))


def summary():
    X = np.column_stack([np.ones(len(SIZES)), np.array(SIZES) ** -0.5])
    S, ok = {}, {m: True for m in "abc"}
    for s in RHO:
        C = [json.loads((RES / f"{s}_test{t}.json").read_text()) for t in range(6)]
        val = {}
        for q in C[0]:
            v = {k: float(np.mean([c[q][k] for c in C])) for k in C[0][q]}
            curve = [v[f"b{N}"] for N in SIZES]
            val[q] = {"a": v["a"], "b": v["b480"], "c": float(np.linalg.lstsq(X, curve, rcond=None)[0][0]), "curve": curve}
        for m in "abc":
            th = [val[f"S1b|{q}"][m] for q in THRESH]
            thr = float(np.mean(th) + 3 * np.std(th, ddof=1))
            row = {"threshold": thr, "threshold_pairs": [float(np.mean(th)), min(th), max(th)]}
            for x in SCEN:
                e = [val[f"{x}|{q}"][m] for q in EVAL]
                row[x] = {"mean": float(np.mean(e)), "min": min(e), "max": max(e), "passed": sum(y > thr for y in e)}
            row["calibrated"] = all(row[x]["passed"] <= 1 for x in ("S0", "S1a", "S1b")) and all(row[x]["passed"] >= 16 for x in ("S2half", "S3"))
            ok[m] &= row["calibrated"]
            S[f"{s}/{m}"] = row
            print(s, m, "threshold %.3f" % thr, " ".join("%s %.3f [%.3f-%.3f] %d/20" % (x, *[row[x][k] for k in ("mean", "min", "max", "passed")]) for x in SCEN), row["calibrated"])
        S[f"{s}/curves"] = {x: np.mean([val[f"{x}|{q}"]["curve"] for q in EVAL], 0).tolist() for x in SCEN}
        print(s, "curves", {x: np.round(v, 3).tolist() for x, v in S[f"{s}/curves"].items()})
    S["calibrated_in_both_sets"] = ok
    print(ok)
    (RES / "summary.json").write_text(json.dumps(S, indent=1))


if __name__ == "__main__":
    RES.mkdir(parents=True, exist_ok=True)
    a = sys.argv[2:]
    if sys.argv[1] == "parts":
        allp = list(THRESH) + list(EVAL)
        which = PILOT if a[2] == "pilot" else allp[int(a[2][4:]) * 6:][:6]
        np.savez(Path(a[1]) / f"cal_{a[0]}_{a[2]}.npz", **parts(a[0], a[1], which))
    if sys.argv[1] == "pilot":
        pilot(a[0], a[1], int(a[2]))
    if sys.argv[1] == "base":
        base(a[0], a[1])
    if sys.argv[1] in ("run", "check"):
        run(a[0], a[1], int(a[2]), sys.argv[1] == "check")
    if sys.argv[1] == "summary":
        summary()
