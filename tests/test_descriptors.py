import numpy as np

from platonic_pde.descriptors import SEPARATIONS, periodic_label, sf_block, structure_functions

N = 128
X, Y = np.meshgrid(np.arange(N) / N, np.arange(N) / N, indexing="ij")  # x = axis -2, as in ns2d.Grid


def test_separations():
    assert list(SEPARATIONS) == [1, 2, 3, 4, 7, 12, 20, 32]


def test_structure_functions_sin_x():
    # u = sin(2 pi x): along x, du_L = 2 cos(.) sin(pi r/N) -> <du^2> = 2 sin^2(pi r/N), <du^4> = 6 sin^4;
    # along y the longitudinal increment (of v = 0) vanishes. Both axes averaged: half of that.
    u, v = np.sin(2 * np.pi * X), np.zeros_like(X)
    sf = structure_functions(u, v, u.copy())
    s = np.sin(np.pi * SEPARATIONS / N)
    np.testing.assert_allclose(sf["S2L"], s**2, rtol=1e-12)
    np.testing.assert_allclose(sf["S4L"], 3 * s**4, rtol=1e-12)
    np.testing.assert_allclose(sf["S3L"], 0, atol=1e-12)
    np.testing.assert_allclose(sf["S2T"], 0, atol=1e-12)        # transverse: v along x, u along y -> 0
    np.testing.assert_allclose(sf["S2w"], s**2, rtol=1e-12)


def test_structure_functions_transverse_sin_y():
    # u = sin(2 pi y): only the transverse increment u(y+r) - u(y) is non-zero
    u, v = np.sin(2 * np.pi * Y), np.zeros_like(Y)
    sf = structure_functions(u, v, np.zeros_like(u))
    s = np.sin(np.pi * SEPARATIONS / N)
    np.testing.assert_allclose(sf["S2T"], s**2, rtol=1e-12)
    np.testing.assert_allclose(sf["S2L"], 0, atol=1e-12)


def test_global_quantities_sin_y():
    # u = sin(2 pi y), v = 0: w = -2 pi cos(2 pi y); E = 1/4, Z = pi^2, P = 4 pi^4
    u, v = np.sin(2 * np.pi * Y)[None], np.zeros((1, N, N))
    f = sf_block(u, v)[0]
    assert f.shape == (66,)
    np.testing.assert_allclose(f[-3:], [0.25, np.pi**2, 4 * np.pi**4], rtol=1e-10)
    np.testing.assert_allclose(f[40:56].sum() <= 1, True)        # histogram fractions
    np.testing.assert_allclose(f[57], 0, atol=1e-10)              # skewness of a cosine
    np.testing.assert_allclose(f[58], 1.5, rtol=1e-10)            # kurtosis of a cosine: 3/2


def test_periodic_label_wraps():
    m = np.zeros((N, N), bool)
    m[0:3, 10:13] = True
    m[-3:, 10:13] = True          # same blob across the x boundary
    m[50:52, 0:2] = True
    m[50:52, -2:] = True          # across the y boundary
    m[80:82, 80:82] = True        # isolated
    lab, n = periodic_label(m)
    assert n == 3
    assert len(np.unique(lab[m])) == 3
