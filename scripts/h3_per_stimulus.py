"""H3 per stimulus: does local representational agreement between two models predict their error?

Agreement of stimulus i = overlap of its k nearest neighbours in model A's and model B's
representation (local mutual kNN). Error = mean relative error of A and B on stimulus i.
Two confounds are controlled: (1) the experimental condition (family x viscosity), by
correlating within conditions; (2) plain output disagreement between A and B.
Controls: the same analysis on weight-shuffled copies must give no effect.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

stim = sys.argv[1] if len(sys.argv) > 1 else "data/stimuli_pilot.npz"
feat_dir = Path(sys.argv[2] if len(sys.argv) > 2 else "data/features")
tag = sys.argv[3] if len(sys.argv) > 3 else "v1"
pairs = [p.split(":") for p in (sys.argv[4].split(",") if len(sys.argv) > 4
                                else ["poseidon-T:poseidon-B", "poseidon-T-shuf0:poseidon-B-shuf0"])]
S = np.load(stim)
N = len(S["nu"])
cond = np.array([f"{f}_{n}" for f, n in zip(S["family"], S["nu"])])
K = 10


def knn(Z, k=K):
    Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-8)
    D = ((Z[:, None] - Z[None]) ** 2).sum(-1)
    np.fill_diagonal(D, np.inf)
    return np.argsort(D, axis=1)[:, :k]


def local_agreement(A, B):
    a, b = knn(A), knn(B)
    return np.array([len(set(a[i]) & set(b[i])) / K for i in range(len(a))])


def rel_err(F):
    pu, pv = F["pred_u"], F["pred_v"]
    tu, tv = S["u_tgt"], S["v_tgt"]
    return np.sqrt(((pu - tu) ** 2 + (pv - tv) ** 2).mean((1, 2)) / (tu**2 + tv**2).mean((1, 2)))


def residualise(x, groups, extra=None):
    """Ranks of x with condition means (and optional covariates) removed."""
    r = rankdata(x).astype(float)
    cols = [np.ones(N)] + [(groups == g).astype(float) for g in np.unique(groups)[1:]]
    if extra is not None:
        cols += [rankdata(e) for e in extra]
    C = np.column_stack(cols)
    beta, *_ = np.linalg.lstsq(C, r, rcond=None)
    return r - C @ beta


out = {}
for a_name, b_name in pairs:
    A = dict(np.load(feat_dir / f"{a_name}.npz"))
    B = dict(np.load(feat_dir / f"{b_name}.npz"))
    layers = sorted({k.split("__")[0] for k in A if "__" in k} & {k.split("__")[0] for k in B if "__" in k})
    err = 0.5 * (rel_err(A) + rel_err(B))
    out_dis = np.sqrt(((A["pred_u"] - B["pred_u"]) ** 2 + (A["pred_v"] - B["pred_v"]) ** 2).mean((1, 2))
                      / (S["u_tgt"] ** 2 + S["v_tgt"] ** 2).mean((1, 2)))
    res = {"spearman_outdis_vs_error": float(spearmanr(out_dis, err).statistic)}
    for L in layers:
        agr = local_agreement(A[f"{L}__mean"], B[f"{L}__mean"])
        raw = spearmanr(agr, err).statistic
        within = np.corrcoef(residualise(agr, cond), residualise(err, cond))[0, 1]
        within_ctrl = np.corrcoef(residualise(agr, cond, [out_dis]), residualise(err, cond, [out_dis]))[0, 1]
        # permutation null for the strictest version (shuffle agreement within condition)
        rng = np.random.default_rng(0)
        ra, re = residualise(agr, cond, [out_dis]), residualise(err, cond, [out_dis])
        null = []
        for _ in range(1000):
            perm = np.arange(N)
            for c in np.unique(cond):
                idx = np.where(cond == c)[0]
                perm[idx] = rng.permutation(idx)
            null.append(np.corrcoef(ra[perm], re)[0, 1])
        p = (1 + np.sum(np.array(null) <= within_ctrl)) / 1001  # one-sided: more agreement, less error
        res[L] = {"raw": float(raw), "within_condition": float(within),
                  "within_condition_ctrl_outdis": float(within_ctrl), "p_one_sided": float(p),
                  "mean_agreement": float(agr.mean())}
    out[f"{a_name} vs {b_name}"] = res
    print(f"\n{a_name} vs {b_name}   (output disagreement vs error: {res['spearman_outdis_vs_error']:.2f})")
    for L in layers:
        r = res[L]
        print(f"  {L:5s} raw {r['raw']:+.2f}  within-cond {r['within_condition']:+.2f}  "
              f"+ctrl outdis {r['within_condition_ctrl_outdis']:+.2f}  p={r['p_one_sided']:.3f}  mean agr {r['mean_agreement']:.2f}")
Path("results").mkdir(exist_ok=True)
Path(f"results/h3_per_stimulus_{tag}.json").write_text(json.dumps(out, indent=1))
