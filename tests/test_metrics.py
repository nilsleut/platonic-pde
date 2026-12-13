import numpy as np
import pytest

from platonic_pde.metrics import linear_cka, mutual_knn, partial_rsa, rdm, rsa

rng = np.random.default_rng(0)


def test_cka_invariant_to_rotation_and_scale():
    X = rng.normal(size=(60, 20))
    Q, _ = np.linalg.qr(rng.normal(size=(20, 20)))
    assert linear_cka(X, 3.0 * X @ Q) == pytest.approx(1.0, abs=1e-9)


def test_cka_low_for_independent():
    X, Y = rng.normal(size=(500, 10)), rng.normal(size=(500, 10))
    assert linear_cka(X, Y) < 0.1
    assert abs(linear_cka(X, Y, debiased=True)) < 0.05


def test_rsa_identity_and_mknn():
    X = rng.normal(size=(40, 8))
    assert rsa(rdm(X), rdm(X)) == pytest.approx(1.0)
    assert mutual_knn(X, X, k=5) == pytest.approx(1.0)


def test_partial_rsa_removes_shared_input_confound():
    # Two "models" that only mirror the input plus independent noise:
    inp = rng.normal(size=(80, 5))
    A = inp + 0.3 * rng.normal(size=inp.shape)
    B = inp + 0.3 * rng.normal(size=inp.shape)
    raw = rsa(rdm(A), rdm(B))
    part = partial_rsa(rdm(A), rdm(B), [rdm(inp)])
    assert raw > 0.5
    assert abs(part) < 0.15
