"""Representational similarity metrics with the controls this project relies on.

All functions take representations as (n_stimuli, n_features) arrays.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata, spearmanr


# ---------------------------------------------------------------- CKA

def _center_gram(K):
    n = K.shape[0]
    H = np.eye(n) - 1.0 / n
    return H @ K @ H


def linear_cka(X, Y, debiased=False):
    """Linear CKA (Kornblith et al. 2019). debiased=True uses the unbiased HSIC estimator."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    K, L = X @ X.T, Y @ Y.T
    if not debiased:
        Kc, Lc = _center_gram(K), _center_gram(L)
        return float((Kc * Lc).sum() / np.sqrt((Kc * Kc).sum() * (Lc * Lc).sum()))
    return float(_hsic_u(K, L) / np.sqrt(_hsic_u(K, K) * _hsic_u(L, L)))


def _hsic_u(K, L):
    n = K.shape[0]
    K, L = K.copy(), L.copy()
    np.fill_diagonal(K, 0.0)
    np.fill_diagonal(L, 0.0)
    one = np.ones(n)
    t1 = (K * L).sum()
    t2 = (one @ K @ one) * (one @ L @ one) / ((n - 1) * (n - 2))
    t3 = 2.0 * (one @ K @ L @ one) / (n - 2)
    return (t1 + t2 - t3) / (n * (n - 3))


# ---------------------------------------------------------------- RSA

def rdm(X, metric="correlation"):
    """Representational dissimilarity matrix, (n, n)."""
    X = np.asarray(X, dtype=np.float64)
    if metric == "correlation":
        Xc = X - X.mean(axis=1, keepdims=True)
        Xc /= np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-12
        return 1.0 - Xc @ Xc.T
    if metric == "euclidean":
        sq = (X**2).sum(1)
        return np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * X @ X.T, 0.0))
    raise ValueError(metric)


def upper(D):
    i, j = np.triu_indices(D.shape[0], k=1)
    return D[i, j]


def rsa(D1, D2):
    """Spearman correlation between the upper triangles of two RDMs."""
    return float(spearmanr(upper(D1), upper(D2)).statistic)


def partial_rsa(D1, D2, controls):
    """Spearman partial correlation of two RDMs, regressing out one or more control RDMs.

    Used to remove the input-similarity confound (Cui et al., NeurIPS 2022): two networks can
    look similar only because both mirror how similar the raw inputs already are.
    """
    a = rankdata(upper(D1))
    b = rankdata(upper(D2))
    C = np.column_stack([np.ones_like(a)] + [rankdata(upper(c)) for c in controls])
    beta_a, *_ = np.linalg.lstsq(C, a, rcond=None)
    beta_b, *_ = np.linalg.lstsq(C, b, rcond=None)
    ra, rb = a - C @ beta_a, b - C @ beta_b
    return float(ra @ rb / np.sqrt((ra @ ra) * (rb @ rb)))


# ---------------------------------------------------------------- mutual kNN (Huh et al. 2024)

def mutual_knn(X, Y, k=10):
    """Mean fraction of shared k nearest neighbours (cosine), as used for the Platonic hypothesis."""
    def knn(Z):
        Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
        S = Z @ Z.T
        np.fill_diagonal(S, -np.inf)
        return np.argsort(-S, axis=1)[:, :k]
    a, b = knn(np.asarray(X, float)), knn(np.asarray(Y, float))
    return float(np.mean([len(set(a[i]) & set(b[i])) / k for i in range(a.shape[0])]))


# ---------------------------------------------------------------- inference

def bootstrap_ci(fn, X, Y, n_boot=500, seed=0, alpha=0.05):
    """Percentile CI of fn(X[idx], Y[idx]) over stimulus resamples (duplicates removed for kernels)."""
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    vals = []
    for _ in range(n_boot):
        idx = np.unique(rng.integers(0, n, n))
        vals.append(fn(X[idx], Y[idx]))
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def permutation_p(fn, X, Y, n_perm=500, seed=0):
    """One-sided p-value for fn(X, Y) against shuffled stimulus correspondence."""
    rng = np.random.default_rng(seed)
    obs = fn(X, Y)
    null = np.array([fn(X, Y[rng.permutation(Y.shape[0])]) for _ in range(n_perm)])
    return float((1 + (null >= obs).sum()) / (1 + n_perm)), obs, null
