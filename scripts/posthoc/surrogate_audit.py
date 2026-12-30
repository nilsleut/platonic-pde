"""Audit of the classical surrogates (R1, 30 Dec 2026): does the in-sample kernel fit contain the real residual?

python scripts/posthoc/surrogate_audit.py case SET SEED   one case (rows P3 = three, P4 = four blocks removed)
python scripts/posthoc/surrogate_audit.py summary         table and rule over the six decisive cases

Per 4x4 feature matrix X, with P the linear removal of the row and fit the surrogate mean of decompose.py:
  lambda, effective degrees of freedom tr(H), |P fit|^2 / |P X|^2, |P surrogate|^2 / |P X|^2.
Surrogate CKA (20 draws, noise seeds as in the paper):
  paper     fit + noise as in decompose.py
  matched   noise rescaled per draw and layer so that |P surrogate|^2 = |P X|^2 exactly
  fit_only  fit without noise
Diagnostics beyond the rule:
  same test applied to the weight-shuffled pair; out-of-sample R2 (10-fold) of the kernel for the raw features and
  for the linear residual P X; the surrogate with the 10-fold out-of-sample prediction in place of the in-sample fit.
"""
import json
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import zellen as Z  # noqa: E402  (sets the thread count before numpy)
import numpy as np  # noqa: E402

RES = Z.PDE / "results" / "analysis" / "surrogate_audit"
LAMS = np.logspace(-3, 1, 9)
A, B = Z.MODELS
sq = lambda M: float((M**2).sum())  # noqa: E731


def kernel(D):
    d = ((D[:, None] - D[None]) ** 2).sum(-1)
    return np.exp(-d / np.median(d[d > 0]))


def fit_insample(X, w, Q):
    mu = X.mean(0)
    Xs, best = X - mu, (np.inf,)
    QtX = Q.T @ Xs
    for lam in LAMS:
        h = w / (w + lam)
        f = Q @ (h[:, None] * QtX)
        loo = sq((Xs - f) / (1 - (Q**2) @ h)[:, None])
        if loo < best[0]:
            best = (loo, f, lam, h.sum())
    return mu + best[1], best[2], float(best[3])


def fit_oos(X, K, folds):
    """10-fold prediction; lambda by LOO inside the training folds."""
    out = np.empty_like(X)
    for te in folds:
        tr = np.setdiff1d(np.arange(len(X)), te)
        w, Q = np.linalg.eigh(K[np.ix_(tr, tr)])
        w = np.clip(w, 0, None)
        _, lam, _ = fit_insample(X[tr], w, Q)
        mu = X[tr].mean(0)
        out[te] = mu + K[np.ix_(te, tr)] @ (Q @ ((1 / (w + lam))[:, None] * (Q.T @ (X[tr] - mu))))
    return out


def cka(G, M):
    g = [[Z.cgram(M @ v) for q, v in G[m].items() if q.endswith("grid4")] for m in (0, 1)]
    return Z.best(*g)


def run_case(s, k):
    base = Z.PDE / "data" / f"seed{k}"
    with np.load(base / f"stimuli_{s}.npz") as d:
        S = {q: d[q] for q in ("u_in", "v_in", "family", "nu")}
    desc = Z.descriptions(S)[0]
    folds = np.array_split(np.random.default_rng(123).permutation(len(S["nu"])), 10)
    r = {}
    for row in ("P3", "P4"):
        M, D = desc[row]
        K = kernel(D)
        w, Q = np.linalg.eigh(K)
        w = np.clip(w, 0, None)
        r[row] = {"kernel_eig_min_median": [float(w.min()), float(np.median(w))]}
        for kind, suf in (("trained", ""), ("shuffled", "-shuf0")):
            F = [Z.load(base / f"features_{s}" / f"{m}{suf}.npz") for m in (A, B)]
            parts, layers = [], {}
            for m, f in zip((A, B), F):
                P = {}
                for q, X in f.items():
                    if not q.endswith("grid4"):  # mean pooling: only keeps the noise stream of the paper
                        P[q] = None
                        continue
                    ft, lam, dof = fit_insample(X, w, Q)
                    sd, PX = (M @ X).std(0), M @ X
                    P[q] = (ft, sd, sq(PX), M @ ft)
                    L = {"lambda": float(lam), "dof": dof, "fit_resid_ratio": sq(M @ ft) / sq(PX)}
                    if kind == "trained":
                        o = fit_oos(X, K, folds)
                        P[q] += (o,)
                        L["r2_oos_raw"] = 1 - sq(X - o) / sq(X - X.mean(0))
                        L["r2_oos_resid"] = 1 - sq(PX - fit_oos(PX, K, folds)) / sq(PX - PX.mean(0))
                    layers[f"{m}/{q}"] = L
                parts.append(P)
            out = {"cka": cka(F, M), "layers": layers, "paper": [], "matched": [],
                   "fit_only": cka([{q: p[0] for q, p in P.items() if p} for P in parts], M)}
            if kind == "trained":
                out["oos_fit_plus_noise"] = []
            ratio = []
            for seed in Z.SEEDS:
                G, H, O = [], [], []
                for m, f, P in zip((A, B), F, parts):
                    rg = np.random.default_rng([seed, zlib.crc32(m.encode())])
                    g, h, oo = {}, {}, {}
                    for q, X in f.items():
                        e = rg.normal(size=X.shape)
                        if P[q] is None:
                            continue
                        ft, sd, nX, Pf = P[q][:4]
                        E = e * sd
                        PE = M @ E
                        g[q] = ft + E
                        ratio.append(sq(Pf + PE) / nX)
                        # |Pf + c PE|^2 = |PX|^2, positive root (0 if the fit alone already exceeds |PX|^2)
                        a, b, c0 = sq(PE), 2 * float((Pf * PE).sum()), sq(Pf) - nX
                        c = max((-b + np.sqrt(b * b - 4 * a * c0)) / (2 * a), 0.0) if c0 < 0 else 0.0
                        h[q] = ft + c * E
                        if len(P[q]) > 4:
                            oo[q] = P[q][4] + E
                    G.append(g), H.append(h), O.append(oo)
                out["paper"].append(cka(G, M))
                out["matched"].append(cka(H, M))
                if kind == "trained":
                    out["oos_fit_plus_noise"].append(cka(O, M))
            out["surrogate_resid_ratio"] = float(np.mean(ratio))
            r[row][kind] = out
    # check against the draws stored by decompose.py
    for row, d, name in (("P3", "prereg_surrogate", "minus_spectrum_coarse_2dspec"), ("P4", "sf_surrogate", "minus_all4")):
        f = Z.PDE / "results" / "analysis" / d / f"{s}_seed{k}.json"
        if f.exists():
            ref = json.loads(f.read_text())["surrogate_draws"][f"{A} vs {B}"][f"grid4/{name}"]
            r[row]["max_diff_to_decompose_draws"] = float(np.abs(np.array(ref) - r[row]["trained"]["paper"]).max())
    return r


def summary():
    tot = {}
    for row in ("P3", "P4"):
        print("\n" + row)
        near = dof_ok = 0
        for s, k in Z.CASES:
            c = json.loads((RES / f"{s}_seed{k}.json").read_text())[row]
            t, u = c["trained"], c["shuffled"]
            L = list(t["layers"].values())
            dof = [x["dof"] for x in L]
            m = {q: float(np.mean(t[q])) for q in ("paper", "matched", "oos_fit_plus_noise")}
            near += abs(t["cka"] - m["matched"]) < 0.02
            dof_ok += min(dof) > 150
            v = {"trained": t["cka"], **m, "fit_only": t["fit_only"], "dof_min": min(dof), "lam_max": max(x["lambda"] for x in L),
                 "fitres_min": min(x["fit_resid_ratio"] for x in L), "fitres_max": max(x["fit_resid_ratio"] for x in L),
                 "surr_resid": t["surrogate_resid_ratio"], "r2_raw": np.mean([x["r2_oos_raw"] for x in L]),
                 "r2_resid": np.mean([x["r2_oos_resid"] for x in L]), "r2_resid_max": max(x["r2_oos_resid"] for x in L),
                 "shuf": u["cka"], "shuf_paper": np.mean(u["paper"]),
                 "shuf_pass": float(u["cka"] > np.quantile(u["paper"], 0.95)), "ref_diff": c.get("max_diff_to_decompose_draws", np.nan)}
            print(s, k, {q: round(float(x), 5 if q == "ref_diff" else 3) for q, x in v.items()})
            tot[f"{row}/{s}_{k}"] = {q: float(x) for q, x in v.items()}
        ok = bool(near >= 5 and dof_ok == 6)
        tot[f"{row}/rule"] = {"cases_matched_within_0.02": int(near), "cases_dof_above_150": int(dof_ok), "confirmed": ok}
        print("rule", tot[f"{row}/rule"])
    (RES / "summary.json").write_text(json.dumps(tot, indent=1))


if __name__ == "__main__":
    RES.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "case":
        s, k = sys.argv[2], int(sys.argv[3])
        (RES / f"{s}_seed{k}.json").write_text(json.dumps(run_case(s, k), indent=1))
    else:
        summary()
