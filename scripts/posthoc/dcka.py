"""dCKA (Cui et al. 2022) auf den gespeicherten Merkmalen (post hoc),
siehe results/analysis/posthoc_dcka/KRITERIUM.md.

Aufruf: dcka.py fall <satz> <seed>   rechnet einen Fall
        dcka.py kontrolle <satz> <seed> <staerke> ...  nur die Kontrollen
        dcka.py auswerten <seed> ... fasst die Faelle dieser Seeds zusammen
Beschreibungen, Surrogate und CKA kommen unveraendert aus zellen.py.
"""
import json
import sys
import zlib
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import zellen as Z  # noqa: E402  (setzt die Threadzahl vor numpy)
import numpy as np  # noqa: E402
from platonic_pde.ns2d import Grid, vorticity_from_velocity  # noqa: E402

A, B = Z.MODELS
RES = Z.PDE / "results" / "analysis" / "posthoc_dcka"
RES.mkdir(parents=True, exist_ok=True)
SETS = ("decay_matched", "forced")


def gram(X):
    X = X.astype(np.float64)
    X = X - X.mean(0)
    K = X @ X.T
    return K / np.linalg.norm(K)


def deconf(K, K0):
    """Cui et al. Gl. 3 bis 8: K0 mit einem KQ-Skalar abziehen, negative Eigenwerte weg, neu normieren."""
    if K0 is None:
        return K
    d = K - (K * K0).sum() / (K0 * K0).sum() * K0
    w, Q = np.linalg.eigh((d + d.T) / 2)
    d = (Q * np.clip(w, 0, None)) @ Q.T
    return d / np.linalg.norm(d)


def grams(X, M, K0=None):
    return [deconf(Z.cgram(M @ v), K0) for q, v in X.items() if q.endswith("grid4")]


def rk(M, K0):
    """Eingabe-Aehnlichkeit im Residualraum."""
    K = M @ K0 @ M
    return K / np.linalg.norm(K)


def run_case(s, k, staerken=None):
    base = Z.PDE / "data" / f"seed{k}"
    with np.load(base / f"stimuli_{s}.npz") as d:
        S = {q: d[q] for q in ("u_in", "v_in", "family", "nu")}
    N = len(S["u_in"])
    desc, _ = Z.descriptions(S)
    u, v = (S[q].astype(np.float64) for q in ("u_in", "v_in"))
    om = vorticity_from_velocity(u, v, Grid(u.shape[-1])).reshape(N, -1)
    Kuv, Kom = gram(np.concatenate([u.reshape(N, -1), v.reshape(N, -1)], 1)), gram(om)
    F = {m: Z.load(base / f"features_{s}" / f"{m}.npz") for m in Z.MODELS}
    C = {m: Z.load(base / f"features_{s}" / f"{m}-shuf0.npz") for m in Z.MODELS}
    I = np.eye(N)
    M3, D3 = desc["P3"]
    M4, D4 = desc["P4"]
    # R3: 20 Hauptkomponenten der restlichen Wirbelstaerke als weiterer Block, auch im Surrogat
    pz = Z.pcs(M3 @ (om - om.mean(0)), 20)
    MR, DR = Z.proj(pz) @ M3, np.column_stack([D3, Z.std(pz)])

    # Name: (Entfernung, K0, Surrogat-Quelle)
    var = {"roh": (I, None, "P3"), "D_uv": (I, Kuv, "P3"), "D_om": (I, Kom, "P3"),
           "P3": (M3, None, "P3"), "E3_uv": (M3, rk(M3, Kuv), "P3"), "E3_om": (M3, rk(M3, Kom), "P3"),
           "P4": (M4, None, "P4"), "E4_uv": (M4, rk(M4, Kuv), "P4"), "E4_om": (M4, rk(M4, Kom), "P4"),
           "R3": (MR, None, "R3")}
    src = {"P3": (M3, D3), "P4": (M4, D4), "R3": (MR, DR)}
    r = {"K0_cka_uv_om": float((Kuv * Kom).sum())}
    rg0 = np.random.default_rng(0)
    perms = [rg0.permutation(N) for _ in range(100)]
    for n, (M, K0, _) in var.items() if staerken is None else ():
        r[n] = {"trained": Z.best(grams(F[A], M, K0), grams(F[B], M, K0)),
                "shuffled": Z.best(grams(C[A], M, K0), grams(C[B], M, K0)), "surrogate_draws": []}
        if n in ("roh", "D_uv", "P3", "E3_uv"):
            Ka = grams(F[A], M, K0)
            nul = [Z.best(Ka, grams({q: x[p] for q, x in F[B].items() if q.endswith("grid4")}, M, K0)) for p in perms]
            r[n]["null95"] = float(np.quantile(nul, 0.95))

    if staerken is not None:
        src = {"P3": src["P3"]}
    parts = {}
    for sn, (M, D) in src.items():
        eig = Z.kernel_eig(D)
        parts[sn] = {m: {q: (Z.surrogate_mean(x, eig), (M @ x).std(0)) if q.endswith("grid4") else (np.zeros(x.shape), 0.0)
                         for q, x in F[m].items()} for m in Z.MODELS}

    def draw(sn, seed, add=None, staerke=0.0):
        """Ziehung wie im Paper; add: gemeinsamer Zusatz, je Modell und Schicht zufaellig gemischt."""
        G = {}
        for m in Z.MODELS:
            rg = np.random.default_rng([seed, zlib.crc32(m.encode())])
            G[m] = {q: mu + rg.normal(size=mu.shape) * sd for q, (mu, sd) in parts[sn][m].items() }
            if add is not None:
                G[m] = {q: x + staerke * (add @ rg.normal(size=(add.shape[1], x.shape[1]))) * parts[sn][m][q][1]
                        for q, x in G[m].items() if q.endswith("grid4")}
        return G

    if staerken is not None:
        return kontrollen(var, draw, M3, u, v, staerken)
    for seed in Z.SEEDS:
        G = {sn: draw(sn, seed) for sn in src}
        for n, (M, K0, sn) in var.items():
            r[n]["surrogate_draws"].append(Z.best(grams(G[sn][A], M, K0), grams(G[sn][B], M, K0)))
    return r


def kontrollen(var, draw, M3, u, v, staerken):
    """Surrogate, die zusaetzlich nur (a) rohe Eingabe, (b) etwas anderes teilen: Zuwachs je Mass."""
    N = len(u)
    X0 = Z.gram_factor(np.concatenate([u.reshape(N, -1), v.reshape(N, -1)], 1))
    adds = {"eingabe": M3 @ (X0 - X0.mean(0)), "fremd": M3 @ np.random.default_rng(77).normal(size=(N, 12))}
    adds = {q: x / np.sqrt((x ** 2).sum(1).mean()) for q, x in adds.items()}  # mittlere Varianz 1 je Spalte
    names, kon = ("P3", "E3_uv", "E3_om"), {}

    def mass(G):
        return np.array([Z.best(grams(G[A], *var[n][:2]), grams(G[B], *var[n][:2])) for n in names])
    seeds = range(5000, 5005)
    basis = {seed: mass(draw("P3", seed)) for seed in seeds}
    for lab, add in adds.items():
        for c in staerken:
            z = np.mean([mass(draw("P3", seed, add, c)) - basis[seed] for seed in seeds], 0)
            kon.update({f"{lab}_{c:g}_{n}": float(x) for n, x in zip(names, z)})
    return kon


def auswerten(seeds):
    faelle = [(s, k) for s in SETS for k in seeds]
    cs = [json.loads((RES / f"fall_{s}_{k}.json").read_text()) for s, k in faelle]
    out = {"faelle": [f"{s}_{k}" for s, k in faelle]}
    for n in [q for q in cs[0] if isinstance(cs[0][q], dict) and "trained" in cs[0][q]]:
        t = np.array([c[n]["trained"] for c in cs])
        d = np.array([c[n]["surrogate_draws"] for c in cs])
        gap = t - d.mean(1)
        out[n] = {"trained": t.round(4).tolist(), "surrogat_mittel": d.mean(1).round(4).tolist(),
                  "shuffled": [round(c[n]["shuffled"], 4) for c in cs], "luecke": gap.round(4).tolist(),
                  "luecke_mittel": float(gap.mean()), "bestanden": int((t > np.quantile(d, 0.95, axis=1)).sum())}
        out[n]["besteht"] = bool(out[n]["bestanden"] >= len(cs) - 1 and gap.mean() >= 0.05)
        if "null95" in cs[0][n]:
            out[n]["null95"] = [round(c[n]["null95"], 4) for c in cs]
    ks = [json.loads((RES / f"kontrolle_{s}_{k}.json").read_text()) for s, k in faelle]
    out["kontrollen"] = {q: float(np.mean([c[q] for c in ks])) for q in ks[0]}
    out["bleibt"] = {f"{a}/{b}": out[a]["luecke_mittel"] / out[b]["luecke_mittel"]
                     for a, b in (("E3_uv", "P3"), ("E3_om", "P3"), ("R3", "P3"), ("E4_uv", "P4"), ("E4_om", "P4"))}
    if list(seeds) == [3, 4, 5]:
        out["max_abweichung_paper"] = {v: float(np.abs(np.column_stack([out[v]["trained"], out[v]["surrogat_mittel"]])
                                                       - np.array(Z.PAPER[v])).max()) for v in Z.PAPER}
    name = "resultat_" + "".join(map(str, seeds)) + ".json"
    (RES / name).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "fall":
        s, k = sys.argv[2], int(sys.argv[3])
        (RES / f"fall_{s}_{k}.json").write_text(json.dumps(run_case(s, k), indent=1))
        print("fertig", s, k)
    elif sys.argv[1] == "kontrolle":
        s, k = sys.argv[2], int(sys.argv[3])
        r = run_case(s, k, [float(x) for x in sys.argv[4:]])
        (RES / f"kontrolle_{s}_{k}.json").write_text(json.dumps(r, indent=1))
        print(json.dumps(r))
    else:
        auswerten([int(x) for x in sys.argv[2:]])
