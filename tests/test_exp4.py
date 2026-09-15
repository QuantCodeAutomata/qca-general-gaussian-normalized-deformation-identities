"""
Tests for Experiment 4: Surface and Local-Volatility Verification.

Verifies:
  - Bachelier local variance formula and positivity on benchmark surface
  - Black local variance formula (three equivalent routes) on benchmark surface
  - Sigma_loc = 0.2 for v(k,t) = 0.2*sqrt(t)
  - PDE residuals near zero
  - Denominator positivity (no near-singular regions)
"""

import numpy as np
import pytest

from src.surfaces_bachelier import (
    build_bachelier_surface_1,
    compute_bachelier_localvol,
    dupire_pde_residual_bachelier,
)
from src.surfaces_black import (
    build_black_surface_benchmark,
    compute_black_localvol,
    dupire_pde_residual_black,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def bach_surf():
    y = np.linspace(-4.0, 4.0, 401)
    t = np.linspace(0.25, 2.25, 41)
    return build_bachelier_surface_1(y, t)


@pytest.fixture
def bach_lv(bach_surf):
    return compute_bachelier_localvol(bach_surf)


@pytest.fixture
def black_surf():
    k = np.linspace(-2.0, 2.0, 401)
    t = np.linspace(0.25, 2.25, 41)
    return build_black_surface_benchmark(k, t, v0=0.2)


@pytest.fixture
def black_lv(black_surf):
    return compute_black_localvol(black_surf)


# ---------------------------------------------------------------------------
# Bachelier surface tests
# ---------------------------------------------------------------------------

def test_bach_q_positive(bach_surf):
    """q(y, t) must be positive everywhere."""
    assert np.all(bach_surf["Q"] > 0), "q must be positive on benchmark surface"


def test_bach_qt_negative(bach_surf):
    """q_t < 0 for the benchmark surface q ∝ 1/sqrt(t)."""
    assert np.all(bach_surf["Q_t"] < 0), "q_t should be strictly negative for benchmark"


def test_bach_Lq_negative(bach_surf, bach_lv):
    """Lq < 0 for the benchmark surface (calendar no-arbitrage)."""
    Lq = bach_lv["Lq"]
    # Interior only (exclude edge rows in y)
    assert np.all(Lq[1:-1, :] < 0), "Lq should be negative on benchmark surface interior"


def test_bach_local_variance_positive(bach_lv):
    """a_loc^2 must be positive (meaningful local vol)."""
    aloc2 = bach_lv["a_loc2"]
    assert np.nanmin(aloc2) > -1e-10, \
        f"a_loc^2 must be non-negative, got min={np.nanmin(aloc2):.2e}"


def test_bach_local_variance_analytic(bach_surf, bach_lv):
    """Verify a_loc^2 matches the analytic formula for benchmark surface.

    For q(y,t) = (1/(0.3*sqrt(t)))*exp(-y^2/4), the closed-form local variance is:
        a_loc^2 = 0.09 * (1+y^2/2)^2 * exp(y^2/2) / (1.5 + y^2/4)

    This is y-dependent (NOT constant 0.09); it equals 0.06 at y=0 and grows
    with |y|.  The test verifies that the formula implementation matches this
    analytic expression, NOT that the result is a constant.
    """
    aloc2 = bach_lv["a_loc2"]
    Y = bach_surf["Y"]
    # Analytic closed form
    expected = 0.09 * (1.0 + Y ** 2 / 2.0) ** 2 * np.exp(Y ** 2 / 2.0) / (1.5 + Y ** 2 / 4.0)
    ny, nt = aloc2.shape
    trim_y = max(2, ny // 20)
    trim_t = max(1, nt // 10)
    interior = aloc2[trim_y:-trim_y, trim_t:-trim_t]
    exp_interior = expected[trim_y:-trim_y, trim_t:-trim_t]
    max_err = float(np.nanmax(np.abs(interior - exp_interior)))
    assert max_err < 1e-8, \
        f"a_loc^2 deviates from analytic formula: max={max_err:.2e}"


def test_bach_pde_residual_small(bach_surf, bach_lv):
    """Dupire PDE residual should be near zero on benchmark surface."""
    pde = dupire_pde_residual_bachelier(bach_surf, bach_lv)
    residual = pde["residual"]
    ny, nt = residual.shape
    trim = max(1, ny // 10)
    interior = residual[trim:-trim, 1:-1]
    assert np.nanmax(np.abs(interior)) < 1e-3, \
        f"Bachelier PDE residual too large: {np.nanmax(np.abs(interior)):.2e}"


def test_bach_M_bach_positive(bach_surf, bach_lv):
    """M_Bach = q - y*q_y > 0 ensures coordinate monotonicity."""
    M = bach_lv["M_Bach"]
    assert np.all(M > 0), f"M_Bach must be positive, min={np.min(M):.4f}"


def test_bach_surface_shape(bach_surf):
    """Surface arrays should have consistent shapes (ny, nt)."""
    y = bach_surf["y"]
    t = bach_surf["t"]
    ny, nt = len(y), len(t)
    assert bach_surf["Q"].shape == (ny, nt)
    assert bach_surf["Q_y"].shape == (ny, nt)
    assert bach_surf["Q_t"].shape == (ny, nt)


def test_bach_benchmark_q_formula():
    """q(y,t) = (1/(0.3*sqrt(t)))*exp(-y^2/4) should match stored values."""
    y = np.linspace(-2.0, 2.0, 51)
    t = np.array([0.5, 1.0, 2.0])
    surf = build_bachelier_surface_1(y, t)
    for j, tj in enumerate(t):
        expected_q0 = 1.0 / (0.3 * np.sqrt(tj))
        y0_idx = np.argmin(np.abs(y))
        assert abs(surf["Q"][y0_idx, j] - expected_q0) < 1e-10


def test_bach_qt_analytic():
    """Q_t = -1/(2*sig*t^{3/2})*exp(-y^2/4) should be negative and finite."""
    y = np.array([0.0])
    t = np.array([1.0])
    surf = build_bachelier_surface_1(y, t)
    expected_qt = -1.0 / (2.0 * 0.3 * 1.0 ** 1.5) * np.exp(0.0)
    assert abs(surf["Q_t"][0, 0] - expected_qt) < 1e-12


# ---------------------------------------------------------------------------
# Black surface tests
# ---------------------------------------------------------------------------

def test_black_v_positive(black_surf):
    """v(k,t) must be positive everywhere."""
    assert np.all(black_surf["V"] > 0), "v(k,t) must be positive"


def test_black_vt_positive(black_surf):
    """v_t > 0 for v=0.2*sqrt(t) (calendar spread no-arbitrage)."""
    assert np.all(black_surf["V_t"] > 0), "v_t should be positive for benchmark Black surface"


def test_black_local_variance_constant(black_surf, black_lv):
    """For v=0.2*sqrt(t), sigma_loc^2 ≈ 0.04 (constant local vol = 0.2)."""
    sigma2 = black_lv["sigma_loc2_r1"]
    nk, nt = sigma2.shape
    k_trim = max(2, nk // 20)
    t_trim = max(1, nt // 5)
    interior = sigma2[k_trim:-k_trim, t_trim:-t_trim]
    expected = 0.04
    assert np.nanmax(np.abs(interior - expected)) < 1e-4, \
        f"sigma_loc^2 deviates from 0.04: max={np.nanmax(np.abs(interior - expected)):.2e}"


def test_black_three_routes_agree(black_lv):
    """The three local-variance routes must agree numerically."""
    assert black_lv["pass_three_routes_agree"], \
        (f"Three routes disagree: r1-r2={black_lv['residual_r1_r2']:.2e}, "
         f"r1-r3={black_lv['residual_r1_r3']:.2e}")


def test_black_pde_residual_small(black_surf, black_lv):
    """Black Dupire PDE residual should be near zero for benchmark."""
    pde = dupire_pde_residual_black(black_surf, black_lv)
    residual = pde["residual"]
    nk, nt = residual.shape
    k_trim = max(2, int(0.05 * nk))
    t_trim = max(1, int(0.1 * nt))
    interior = residual[k_trim:-k_trim, t_trim:-t_trim]
    assert np.nanmax(np.abs(interior)) < 1e-3, \
        f"Black PDE residual too large: {np.nanmax(np.abs(interior)):.2e}"


def test_black_denominator_positive(black_lv):
    """Butterfly factor denom1 = v_kk + v*a_k*b_k must be positive."""
    denom = black_lv["denom1"]
    nk = denom.shape[0]
    trim = max(2, int(0.03 * nk))
    interior = denom[trim:-trim, :]
    assert np.all(interior > 0), \
        f"Butterfly factor should be positive, min={np.nanmin(interior):.4f}"


def test_black_m_b_positive(black_lv):
    """Density deformation m_b should be positive for constant vol benchmark."""
    m_b = black_lv["m_b"]
    nk = m_b.shape[0]
    trim = max(2, int(0.03 * nk))
    interior = m_b[trim:-trim, :]
    assert np.nanmin(interior) > -1e-6, \
        f"m_b should be positive, min={np.nanmin(interior):.6f}"


def test_black_m_a_positive(black_lv):
    """Density deformation m_a should be positive for constant vol benchmark."""
    m_a = black_lv["m_a"]
    nk = m_a.shape[0]
    trim = max(2, int(0.03 * nk))
    interior = m_a[trim:-trim, :]
    assert np.nanmin(interior) > -1e-6, \
        f"m_a should be positive, min={np.nanmin(interior):.6f}"


def test_sigma_loc_value_constant():
    """sigma_loc = 0.2 is the constant local vol for v=0.2*sqrt(t)."""
    k = np.linspace(-1.0, 1.0, 201)
    t = np.linspace(0.5, 2.0, 21)
    surf = build_black_surface_benchmark(k, t, v0=0.2)
    lv = compute_black_localvol(surf)
    sigma2 = lv["sigma_loc2_r1"]
    sigma = np.sqrt(np.abs(sigma2))
    nk = k.shape[0]
    trim = max(1, int(0.05 * nk))
    interior = sigma[trim:-trim, :]
    assert np.max(np.abs(interior - 0.2)) < 0.01, \
        f"sigma_loc should be 0.2, got max={np.nanmax(interior):.4f}"


def test_black_surface_shape(black_surf):
    """Black surface arrays should have consistent shapes (nk, nt)."""
    k = black_surf["k"]
    t = black_surf["t"]
    nk, nt = len(k), len(t)
    assert black_surf["V"].shape == (nk, nt)
    assert black_surf["V_k"].shape == (nk, nt)
    assert black_surf["V_t"].shape == (nk, nt)


def test_black_v_formula():
    """V = v0 * sqrt(t), V_k = 0, V_t = v0/(2*sqrt(t)) for benchmark."""
    k = np.linspace(-1.0, 1.0, 51)
    t = np.array([0.5, 1.0, 2.0])
    v0 = 0.2
    surf = build_black_surface_benchmark(k, t, v0=v0)
    for j, tj in enumerate(t):
        expected_v = v0 * np.sqrt(tj)
        expected_vt = v0 / (2.0 * np.sqrt(tj))
        assert np.max(np.abs(surf["V"][:, j] - expected_v)) < 1e-14
        assert np.max(np.abs(surf["V_t"][:, j] - expected_vt)) < 1e-14


def test_bach_lv_min_diagnostics(bach_lv):
    """min_Lq and min_M_Bach should be sensible finite numbers."""
    assert np.isfinite(bach_lv["min_Lq"]), "min_Lq must be finite"
    assert np.isfinite(bach_lv["min_M_Bach"]), "min_M_Bach must be finite"
    assert bach_lv["min_Lq"] < 0, "min_Lq should be negative"
    assert bach_lv["min_M_Bach"] > 0, "min_M_Bach should be positive"
