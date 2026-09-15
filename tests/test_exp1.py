"""
Tests for Experiment 1: Gaussian-Normalized Deformation Identities.

Verifies:
  - eta definition
  - density deformation m identity
  - h' = phi * m identity
  - mass normalization
  - Mills-ratio bounds
  - zero-density equality family
"""

import numpy as np
import pytest

from src.normal_utils import phi, Phi, R
from src.gaussian_deformation import (
    eta, density_deformation, identity_residual,
    mass_normalization, mills_bounds_check, sign_equivalence_check,
    build_test_cases, run_diagnostics, numerical_eta_prime,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def z_grid():
    return np.linspace(-6.0, 6.0, 4001)


@pytest.fixture
def z_interior():
    """Narrow interior to avoid tail instability."""
    return np.linspace(-4.0, 4.0, 2001)


# ---------------------------------------------------------------------------
# Unit tests: core functions
# ---------------------------------------------------------------------------

def test_eta_definition_benchmark(z_grid):
    """For h=Phi, eta should be identically zero."""
    h = Phi(z_grid)
    eta_vals = eta(h, z_grid)
    assert np.max(np.abs(eta_vals)) < 1e-14, "eta(Phi(z)) should be 0"


def test_eta_definition_constant_cdf(z_interior):
    """For h=0.5 (constant), eta = (0.5 - Phi(z)) / phi(z)."""
    z = z_interior
    c = 0.5
    h = np.full_like(z, c)
    eta_vals = eta(h, z)
    expected = (c - Phi(z)) / phi(z)
    assert np.max(np.abs(eta_vals - expected)) < 1e-14


def test_density_deformation_benchmark(z_interior):
    """For benchmark (eta=0, eta'=0), m should be identically 1."""
    z = z_interior
    eta_vals = np.zeros_like(z)
    eta_prime_vals = np.zeros_like(z)
    m = density_deformation(eta_vals, eta_prime_vals, z)
    assert np.max(np.abs(m - 1.0)) < 1e-14, "m should be 1 for benchmark"


def test_density_deformation_zero_density(z_interior):
    """For h≡c, m should be 0."""
    z = z_interior
    c = 0.5
    eta_vals = (c - Phi(z)) / phi(z)
    # eta'(z) = -1 + z * eta(z)
    eta_prime_vals = -1.0 + z * eta_vals
    m = density_deformation(eta_vals, eta_prime_vals, z)
    assert np.max(np.abs(m)) < 1e-12, "m should be 0 for zero-density family"


def test_identity_residual_benchmark(z_interior):
    """For benchmark, h'=phi and m=1, so phi*m=phi and residual is 0."""
    z = z_interior
    h_prime = phi(z)
    m = np.ones_like(z)
    r1 = identity_residual(h_prime, m, z)
    assert np.max(np.abs(r1)) < 1e-14, "Identity residual should be 0 for benchmark"


def test_mass_normalization_benchmark(z_grid):
    """Mass integral ∫m*phi dz = 1 for benchmark (m=1)."""
    m = np.ones_like(z_grid)
    mass = mass_normalization(m, z_grid)
    assert abs(mass - 1.0) < 1e-6, f"Mass should be 1.0, got {mass:.8f}"


def test_mills_bounds_benchmark(z_interior):
    """For benchmark (eta=0), Mills bounds should be satisfied with no violations."""
    z = z_interior
    eta_vals = np.zeros_like(z)
    result = mills_bounds_check(eta_vals, z)
    assert result["upper_violations"] == 0, "No upper bound violations for eta=0"
    assert result["lower_violations"] == 0, "No lower bound violations for eta=0"


def test_mills_bounds_are_tight_for_zero_density(z_interior):
    """For eta_c with c=0 (i.e. h≡0), eta = -R(-z), hitting lower bound exactly."""
    z = z_interior
    c = 0.0
    # eta(z) for h≡0 is (0 - Phi(z))/phi(z) = -R(-z) (lower Mills bound)
    eta_vals = (c - Phi(z)) / phi(z)
    result = mills_bounds_check(eta_vals, z)
    # Lower residual should be near zero (eta exactly equals lower bound)
    assert result["lower_residual_max"] < 1e-10


def test_sign_equivalence_benchmark(z_interior):
    """h'=phi > 0 and m=1 > 0 should have no sign violations."""
    z = z_interior
    h_prime = phi(z)
    m = np.ones_like(z)
    result = sign_equivalence_check(h_prime, m)
    assert result["sign_violations"] == 0


def test_numerical_eta_prime_convergence(z_interior):
    """Numerical derivative of eta should approximate analytic derivative."""
    z = z_interior
    # For benchmark: eta = 0, eta' = 0
    eta_vals = np.zeros_like(z)
    eta_prime_num = numerical_eta_prime(eta_vals, z, order=4)
    assert np.max(np.abs(eta_prime_num)) < 1e-14


def test_numerical_eta_prime_shifted_gaussian(z_interior):
    """Test numerical derivative on a non-trivial case."""
    z = z_interior
    mu, sig = 0.5, 1.2
    h = Phi((z - mu) / sig)
    eta_vals = eta(h, z)
    eta_prime_num = numerical_eta_prime(eta_vals, z, order=4)
    # Cross-check: eta' relates to m-1 + z*eta
    m_num = density_deformation(eta_vals, eta_prime_num, z)
    # h' should be positive (h is a CDF of a valid distribution)
    h_prime = phi((z - mu) / sig) / sig
    r1 = identity_residual(h_prime, m_num, z)
    n = len(z)
    trim = int(0.02 * n)
    assert np.max(np.abs(r1[trim:-trim])) < 1e-6


# ---------------------------------------------------------------------------
# Integration tests: full diagnostics
# ---------------------------------------------------------------------------

def test_benchmark_phi_all_identities(z_grid):
    """Full diagnostic for benchmark case h=Phi."""
    cases = build_test_cases()
    bench = next(c for c in cases if c.name == "benchmark_Phi")
    result = run_diagnostics(bench, z_grid, interior_frac=0.98)

    assert result["pass_eta_identity"], \
        f"eta identity failed: max|r1|={result['max_abs_r1']:.2e}"
    assert result["pass_mass_normalization"], \
        f"mass normalization failed: |I-1|={result['mass_error']:.2e}"
    assert result["pass_sign_equivalence"], \
        f"sign equivalence failed: violations={result['sign_violations']}"
    assert result["pass_mills_bounds"], \
        f"Mills bounds failed: upper={result['mills_upper_violations']}"


def test_benchmark_phi_machine_precision(z_grid):
    """Benchmark eta=0, m=1 should hold to near-machine precision.

    The mass error is bounded by 2*Phi(-6) ~ 2e-9 (tail truncation),
    so we use 1e-8 as the tolerance for the trapezoidal integral.
    """
    cases = build_test_cases()
    bench = next(c for c in cases if c.name == "benchmark_Phi")
    result = run_diagnostics(bench, z_grid, interior_frac=0.98)
    assert result["max_abs_r1"] < 1e-12
    assert result["mass_error"] < 1e-8


def test_shifted_gaussian_identity(z_grid):
    """Shifted Gaussian should satisfy h'=phi*m numerically.

    Mass normalization is not asserted: the shifted CDF has non-negligible
    tail outside [-6,6] (Phi(4.58)~1-2.3e-6), so truncation error exceeds
    1e-6. The core identity h'=phi*m is the primary verification.
    """
    cases = build_test_cases()
    case = next(c for c in cases if c.name == "shifted_Gaussian")
    result = run_diagnostics(case, z_grid, interior_frac=0.96)
    assert result["pass_eta_identity"], \
        f"Identity failed for shifted Gaussian: max|r1|={result['max_abs_r1']:.2e}"
    # Mass error ~2.3e-6 due to Phi(4.58) tail truncation; use relaxed bound
    assert result["mass_error"] < 1e-5, \
        f"Mass error too large: {result['mass_error']:.2e}"


def test_mixture_cdf_identity(z_grid):
    """Mixture CDF should satisfy h'=phi*m numerically."""
    cases = build_test_cases()
    case = next(c for c in cases if c.name == "mixture_CDF")
    result = run_diagnostics(case, z_grid, interior_frac=0.96)
    assert result["pass_eta_identity"], \
        f"Identity failed for mixture: max|r1|={result['max_abs_r1']:.2e}"
    assert result["pass_mass_normalization"]


@pytest.mark.parametrize("c_val", [0.25, 0.5, 0.75])
def test_zero_density_m_equals_zero(z_grid, c_val):
    """For h≡c, m should be identically 0.

    Tolerance note: at |z|≈5.76 the term |z*eta_c| ≈ 1.7e8, so floating-point
    cancellation contributes ~|z*eta_c|*eps_machine ≈ 3.8e-8 to |m|. The
    interior trim of 2% excludes only z outside ±5.76 of the ±6 domain.
    A tolerance of 1e-7 is appropriate for this strip.
    """
    cases = build_test_cases()
    case = next(c for c in cases if c.name == f"zero_density_c{float(c_val)}")
    result = run_diagnostics(case, z_grid, interior_frac=0.96)

    n = len(z_grid)
    trim = int(0.02 * n)
    sl = slice(trim, n - trim)
    m_max = float(np.max(np.abs(result["_m"][sl])))
    assert m_max < 1e-7, f"m should be 0 for zero-density c={c_val}, got {m_max:.2e}"


@pytest.mark.parametrize("c_val", [0.25, 0.5, 0.75])
def test_zero_density_eta_formula(z_interior, c_val):
    """For h≡c, verify eta_c = c*R(z) - (1-c)*R(-z)."""
    z = z_interior
    c = float(c_val)
    eta_direct = (c - Phi(z)) / phi(z)
    eta_mills = c * R(z) - (1.0 - c) * R(-z)
    assert np.max(np.abs(eta_direct - eta_mills)) < 1e-12


def test_mass_normalization_mixture(z_grid):
    """Mixture CDF mass integral should be close to 1."""
    cases = build_test_cases()
    case = next(c for c in cases if c.name == "mixture_CDF")
    result = run_diagnostics(case, z_grid, interior_frac=0.96)
    assert result["mass_error"] < 1e-5, \
        f"Mass error too large for mixture: {result['mass_error']:.2e}"


def test_all_cases_mills_satisfied(z_grid):
    """All valid CDFs must satisfy Mills bounds."""
    cases = build_test_cases()
    for case in cases:
        result = run_diagnostics(case, z_grid, interior_frac=0.96)
        assert result["pass_mills_bounds"], \
            f"Mills bounds violated for {case.name}"


def test_positive_m_for_valid_cdfs(z_grid):
    """Non-zero-density CDFs should have m >= 0 (numerics may have small neg)."""
    cases = build_test_cases()
    valid_names = ["benchmark_Phi", "shifted_Gaussian", "mixture_CDF"]
    n = len(z_grid)
    trim = int(0.03 * n)
    sl = slice(trim, n - trim)

    for case in cases:
        if case.name not in valid_names:
            continue
        result = run_diagnostics(case, z_grid, interior_frac=0.96)
        m_min = float(np.min(result["_m"][sl]))
        assert m_min >= -1e-6, \
            f"Negative m for {case.name}: min={m_min:.2e}"


def test_resolution_robustness():
    """Identity should hold on coarse grid too."""
    z_coarse = np.linspace(-6.0, 6.0, 801)
    cases = build_test_cases()
    bench = next(c for c in cases if c.name == "benchmark_Phi")
    result = run_diagnostics(bench, z_coarse, interior_frac=0.95)
    assert result["max_abs_r1"] < 1e-11, "Benchmark should hold even on coarse grid"


def test_eta_bounds_mathematical_property(z_interior):
    """R(z) >= 0 and R(-z) >= 0 by definition, so bounds are well-formed."""
    z = z_interior
    R_pos = R(z)
    R_neg = R(-z)
    assert np.all(R_pos >= 0), "R(z) must be non-negative"
    assert np.all(R_neg >= 0), "R(-z) must be non-negative"


def test_mass_normalization_zero_density(z_grid):
    """For zero-density family, mass ≈ 0 since h'=0 everywhere."""
    z = z_grid
    c = 0.5
    h = np.full_like(z, c)
    eta_vals = eta(h, z)
    eta_prime_vals = -1.0 + z * eta_vals
    m = density_deformation(eta_vals, eta_prime_vals, z)
    mass = mass_normalization(m, z)
    assert abs(mass) < 1e-5, f"Mass should be ~0 for zero-density, got {mass:.2e}"
