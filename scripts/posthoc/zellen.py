"""Zellen-Pruefung (post hoc), siehe results/analysis/posthoc_cells/KRITERIUM.md."""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
sys.dont_write_bytecode = True  # kein __pycache__ im Repo
import json
import zlib
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(2)
HERE = Path(__file__).resolve().parent
PDE = Path(os.environ.get("PLATONIC_PDE_ROOT", HERE.parents[1])).resolve()  # Wurzel des Paper-Repos
OUT = PDE / "results" / "analysis" / "posthoc_cells"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PDE))
from platonic_pde.descriptors import sf_block  # noqa: E402
from platonic_pde.ns2d import Grid, vorticity_from_velocity  # noqa: E402

CASES = [(s, k) for s in ("decay_matched", "forced") for k in (3, 4, 5)]
MODELS = ("poseidon-B", "dpot-S")
SEEDS = range(1000, 1020)
# main.tex, Anhang "Further results": (trainiert, Surrogat-Mittel)
PAPER = {"P3": [(.589, .429), (.576, .424), (.579, .425), (.537, .394), (.540, .395), (.555, .403)],
         "P4": [(.602, .472), (.598, .470), (.604, .470), (.554, .437), (.560, .438), (.571, .443)]}


def gram_factor(X):
    X = X.astype(np.float64)
    if X.shape[1] <= X.shape[0]:
        return X
    w, Q = np.linalg.eigh(X @ X.T)
    return Q * np.sqrt(np.clip(w, 0, None))


def pcs(Z, k):
    Z = Z - Z.mean(0)
    U, s, _ = np.linalg.svd(Z, full_matrices=False)
    return U[:, :k] * s[:k]


def proj(Z):
    """Residuenmatrix: I minus Projektion auf Z und Konstante."""
    Z1 = np.column_stack([Z, np.ones(len(Z))])
    Z1 = Z1 / np.linalg.norm(Z1, axis=0)
    U, s, _ = np.linalg.svd(Z1, full_matrices=False)
    U = U[:, s > s[0] * 1e-10]
    return np.eye(len(Z)) - U @ U.T


def std(D):
    return (D - D.mean(0)) / (D.std(0) + 1e-12)


def descriptions(S, kc=40):
    u, v = S["u_in"].astype(np.float64), S["v_in"].astype(np.float64)
    N, n = len(u), u.shape[-1]
    g = Grid(n)
    w = vorticity_from_velocity(u, v, g)
    ek = (np.abs(np.fft.fft2(u)) ** 2 + np.abs(np.fft.fft2(v)) ** 2) / n**4
    kk = np.fft.fftfreq(n, 1 / n)
    kr = np.sqrt(kk[:, None] ** 2 + kk[None] ** 2).astype(int)
    spec = np.log(np.stack([np.bincount(kr.ravel(), weights=e.ravel(), minlength=32)[1:32] for e in ek]) + 1e-14)
    # Nachtrag N1: torch float32 wie im Original, die 40. Komponente ist Rundungsrauschen
    coarse = np.concatenate([torch.nn.functional.adaptive_avg_pool2d(torch.from_numpy(a.astype(np.float32))[:, None], 4)
                             .reshape(N, -1).numpy() for a in (u, v, w)], 1).astype(np.float64)
    sel = np.abs(kk) <= 8
    spec2d = np.log(ek[:, sel][:, :, sel].reshape(N, -1) + 1e-14)
    sf = sf_block(S["u_in"], S["v_in"], g)
    pos = (sf > 0).all(0)
    sf[:, pos] = np.log(sf[:, pos])
    sf = std(sf)
    fam = np.where(S["family"] == np.unique(S["family"])[0], 1.0, -1.0)
    nu = np.where(S["nu"] == S["nu"].min(), 1.0, -1.0)
    cells = np.column_stack([fam, nu, fam * nu])
    assert sorted(np.unique(cells, axis=0, return_counts=True)[1]) == [48] * 4

    M = proj(pcs(spec, 10))
    M = proj(pcs(M @ coarse, kc)) @ M
    M3 = proj(pcs(M @ spec2d, 20)) @ M
    M4 = proj(pcs(M3 @ sf, 20)) @ M3
    D3 = np.column_stack([pcs(spec, 10), pcs(coarse, kc), pcs(spec2d, 20)])
    D4 = np.column_stack([D3, pcs(sf, 20)])
    out = {"P3": (M3, std(D3)), "P4": (M4, std(D4))}
    for z, p in (("Z3", "P3"), ("Z4", "P4")):
        m, d = out[p]
        out[z] = (proj(m @ cells) @ m, np.column_stack([d, cells]))
    return out, cells


def load(path):
    with np.load(path) as d:
        layers = sorted({k.rsplit("__", 1)[0] for k in d.files if "__" in k} - {"emb", "tagg"})
        return {f"{L}__{p}": gram_factor(d[f"{L}__{p}"]) for L in layers for p in ("mean", "grid4") if f"{L}__{p}" in d.files}


def cgram(R):
    R = R - R.mean(0)
    K = R @ R.T
    return K / np.linalg.norm(K)


def best(Ka, Kb):
    a, b = np.stack(Ka), np.stack(Kb)
    return float((a.reshape(len(a), -1) @ b.reshape(len(b), -1).T).max(1).mean())


def kernel_eig(D):
    sq = ((D[:, None] - D[None]) ** 2).sum(-1)
    w, Q = np.linalg.eigh(np.exp(-sq / np.median(sq[sq > 0])))
    return np.clip(w, 0, None), Q


def surrogate_mean(X, eig):
    w, Q = eig
    Xs = X - X.mean(0)
    QtX, top = Q.T @ Xs, (np.inf, None)
    for lam in np.logspace(-3, 1, 9):  # Diagonale des Kernels ist 1
        h = w / (w + lam)
        fit = Q @ (h[:, None] * QtX)
        loo = (((Xs - fit) / (1 - (Q**2) @ h)[:, None]) ** 2).sum()
        if loo < top[0]:
            top = (loo, fit)
    return X.mean(0) + top[1]


def run_case(s, k):
    base = PDE / "data" / f"seed{k}"
    with np.load(base / f"stimuli_{s}.npz") as d:
        S = {q: d[q] for q in ("u_in", "v_in", "family", "nu")}
    desc, cells = descriptions(S)
    desc.update({f"{q}_39": x for q, x in descriptions(S, 39)[0].items()})
    F = {m: load(base / f"features_{s}" / f"{m}.npz") for m in MODELS}
    A, B = MODELS
    grams = lambda X, M: [cgram(M @ v) for q, v in X.items() if q.endswith("grid4")]  # noqa: E731
    r = {}
    for name, (M, D) in desc.items():
        t = best(grams(F[A], M), grams(F[B], M))
        eig = kernel_eig(D)
        # mean-Pooling wird nur gezogen (gleicher Zufallsstrom wie im Paper), nicht angepasst
        parts = {m: {q: (surrogate_mean(v, eig), (M @ v).std(0)) if q.endswith("grid4") else (np.zeros(v.shape), 0.0)
                     for q, v in F[m].items()} for m in MODELS}
        draws = []
        for seed in SEEDS:
            G = {}
            for m in MODELS:
                rg = np.random.default_rng([seed, zlib.crc32(m.encode())])
                G[m] = {q: mu + rg.normal(size=mu.shape) * sd for q, (mu, sd) in parts[m].items()}
            draws.append(best(grams(G[A], M), grams(G[B], M)))
        r[name] = {"trained": t, "surrogate_draws": draws}
        if name == "P3":  # Positivkontrolle auf denselben Surrogaten
            MZ, extra = desc["Z3"][0], {"ohne": [], "mit": []}
            for seed in range(5000, 5005):
                P, O = {}, {}
                for m in MODELS:
                    rg = np.random.default_rng([seed, zlib.crc32(m.encode())])
                    P[m] = {q: mu + rg.normal(size=mu.shape) * sd for q, (mu, sd) in parts[m].items()}
                    O[m] = {q: v + cells @ rg.normal(size=(3, v.shape[1])) * parts[m][q][1] * np.sqrt(0.3 / 3) for q, v in P[m].items()}
                for lab, MM in (("ohne", M), ("mit", MZ)):
                    extra[lab].append(best(grams(O[A], MM), grams(O[B], MM)) - best(grams(P[A], MM), grams(P[B], MM)))
            r["positivkontrolle"] = {q: float(np.mean(v)) for q, v in extra.items()}
    M = desc["P3"][0]
    Ka, rg = grams(F[A], M), np.random.default_rng(0)
    _, lab = np.unique(cells, axis=0, return_inverse=True)
    lab = lab.ravel()

    def within():
        p = np.arange(len(lab))
        for c in range(4):
            i = np.where(lab == c)[0]
            p[i] = rg.permutation(i)
        return p

    for nm, fn in (("frei", lambda: rg.permutation(len(lab))), ("in_zellen", within)):
        nul = []
        for _ in range(200):
            p = fn()
            nul.append(best(Ka, grams({q: v[p] for q, v in F[B].items()}, M)))
        r[f"null95_{nm}"] = float(np.quantile(nul, 0.95))
    r["zellanteil_residuum"] = {}
    for m in MODELS:
        e = []
        for q, v in F[m].items():
            if q.endswith("grid4"):
                R = M @ v
                e.append(sum((lab == c).sum() * (R[lab == c].mean(0) ** 2).sum() for c in range(4)) / (R**2).sum())
        r["zellanteil_residuum"][m] = float(np.mean(e))
    return r


def main():
    for a in sys.argv[1:]:  # mit Argumenten: nur diese Faelle rechnen; Auswertung ohne Argumente
        s, k = a.rsplit("_", 1)
        (OUT / f"fall_{a}.json").write_text(json.dumps(run_case(s, int(k)), indent=1))
    if sys.argv[1:]:
        return
    cases = {}
    for s, k in CASES:
        f = OUT / f"fall_{s}_{k}.json"
        if not f.exists():
            f.write_text(json.dumps(run_case(s, k), indent=1))
        cases[f"{s}_{k}"] = json.loads(f.read_text())
        print(s, k, "fertig", flush=True)
    out, C = {}, list(cases.values())
    for v in ("P3", "P4", "Z3", "Z4", "P3_39", "P4_39", "Z3_39", "Z4_39"):
        t = np.array([c[v]["trained"] for c in C])
        d = np.array([c[v]["surrogate_draws"] for c in C])
        gap = t - d.mean(1)
        n = int((t > np.quantile(d, 0.95, axis=1)).sum())
        out[v] = {"trained": t.round(4).tolist(), "surrogat_mittel": d.mean(1).round(4).tolist(), "luecke": gap.round(4).tolist(),
                  "luecke_mittel": float(gap.mean()), "bestanden": n, "besteht": bool(n >= 5 and gap.mean() >= 0.05)}
        if v in PAPER:
            out[v]["max_abweichung_paper"] = float(np.abs(np.column_stack([t, d.mean(1)]) - np.array(PAPER[v])).max())
    pk = {q: float(np.mean([c["positivkontrolle"][q] for c in C])) for q in ("ohne", "mit")}
    out["positivkontrolle"] = pk
    out["gueltig"] = {"reproduktion": max(out[v]["max_abweichung_paper"] for v in PAPER) <= 0.005,
                      "positivkontrolle": pk["ohne"] >= 0.02 and abs(pk["mit"]) <= 0.005}
    out["bleibt"] = {"Z3/P3": out["Z3"]["luecke_mittel"] / out["P3"]["luecke_mittel"],
                     "Z4/P4": out["Z4"]["luecke_mittel"] / out["P4"]["luecke_mittel"]}
    n = out["Z3"]["besteht"] + out["Z4"]["besteht"]
    out["urteil"] = ["faellt", "teilweise", "haelt"][n] if all(out["gueltig"].values()) else "kein Urteil (ungueltig)"
    for q in ("null95_frei", "null95_in_zellen", "zellanteil_residuum"):
        out[q] = [c[q] for c in C]
    (OUT / "resultat.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
