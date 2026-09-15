"""
Experiment 3: Black Fixed-Maturity Verification.

Verifies:
  - eta(k) = v'(k) slope interpretation
  - Fukasawa coordinates a, b and derivatives a', b'
  - Normalized Black call/put and CDF recovery h_Q, h_S
  - Density identity b'*m_b = a'*m_a = v'' + v*a'*b'
  - Direct one-coordinate representation A(b)
  - ODE-based smile reconstruction with eta(b) = 0.1*exp(-b^2/2)

Covers Proposition 4.1, Theorem 4.2, Proposition 5.1.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.black_coords import (
    fukasawa_a, fukasawa_b, fukasawa_a_prime, fukasawa_b_prime,
    black_call, black_put, pricing_cdf_from_formula, pricing_cdf_from_call,
    share_cdf_from_formula, share_cdf_from_put,
    density_deformation_b, density_deformation_a,
    butterfly_factor_v, numerical_deriv, run_black_k_diagnostics,
    build_black_k_cases,
)
from src.normal_utils import phi, Phi, R
from src.reconstruction import (
    direct_one_coord, admissibility_check_eta_b,
    reconstruct_smile_ode, verify_reconstructed_eta,
)

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def run_constant_vol_benchmark(k: np.ndarray, v0: float = 0.2) -> dict:
    """
    Benchmark: constant vol v(k) = v0.

    Expected: eta=0, h_Q=Phi(b), h_S=Phi(a), m_a=m_b=1, BF=1/v0.
    """
    v = np.full_like(k, v0)
    v_k = np.zeros_like(k)
    v_kk = np.zeros_like(k)

    a = fukasawa_a(k, v)
    b = fukasawa_b(k, v)
    a_k = fukasawa_a_prime(k, v, v_k)
    b_k = fukasawa_b_prime(k, v, v_k)

    h_Q_formula = pricing_cdf_from_formula(k, v, v_k)
    h_Q_call = pricing_cdf_from_call(k, v, v_k)
    h_S_formula = share_cdf_from_formula(k, v, v_k)
    h_S_put = share_cdf_from_put(k, v, v_k)

    # For constant vol: m_b = 1, m_a = 1  (eta=0, eta_prime=0)
    m_b_expected = np.ones_like(k)
    m_a_expected = np.ones_like(k)
    BF_expected = np.full_like(k, 1.0 / v0)  # v'' + v*a'*b' = 0 + v0*(1/v0)^2 = 1/v0

    BF = butterfly_factor_v(v, v_k, v_kk, a_k, b_k)

    n = len(k)
    trim = int(0.02 * n)
    sl = slice(trim, n - trim)

    return {
        "case": "constant_vol",
        "h_Q_residual": float(np.max(np.abs(h_Q_formula[sl] - h_Q_call[sl]))),
        "h_S_residual": float(np.max(np.abs(h_S_formula[sl] - h_S_put[sl]))),
        "h_Q_Phi_b_residual": float(np.max(np.abs(h_Q_formula[sl] - Phi(b[sl])))),
        "h_S_Phi_a_residual": float(np.max(np.abs(h_S_formula[sl] - Phi(a[sl])))),
        "BF_expected_residual": float(np.max(np.abs(BF[sl] - BF_expected[sl]))),
        "min_a_k": float(np.min(a_k[sl])),
        "min_b_k": float(np.min(b_k[sl])),
        "pass_h_Q": float(np.max(np.abs(h_Q_formula[sl] - h_Q_call[sl]))) < 1e-8,
        "pass_h_S": float(np.max(np.abs(h_S_formula[sl] - h_S_put[sl]))) < 1e-8,
        "pass_BF": float(np.max(np.abs(BF[sl] - BF_expected[sl]))) < 1e-8,
        # Arrays for plots
        "_k": k, "_v": v, "_a": a, "_b": b,
        "_h_Q": h_Q_formula, "_h_S": h_S_formula, "_BF": BF,
    }


def run_direct_one_coord_test(b: np.ndarray) -> dict:
    """
    Direct one-coordinate representation:
        A(b) = b - 0.2 - 0.02*tanh(b)
        A'(b) = 1 - 0.02 / cosh(b)^2
    """
    A_fn = lambda b_arr: b_arr - 0.2 - 0.02 * np.tanh(b_arr)
    A_prime_fn = lambda b_arr: 1.0 - 0.02 / (np.cosh(b_arr) ** 2)

    result = direct_one_coord(b, A_fn, A_prime_fn)
    return result


def run_ode_reconstruction_test(b: np.ndarray, k_target: np.ndarray) -> dict:
    """
    ODE reconstruction with eta(b) = 0.1*exp(-b^2/2), v(0) = 0.2.
    """
    eta_fn = lambda b_arr: 0.1 * np.exp(-b_arr ** 2 / 2.0)

    # Admissibility of input eta
    admiss = admissibility_check_eta_b(eta_fn, b)

    # Reconstruct
    recon = reconstruct_smile_ode(eta_fn, b, v0=0.2)

    # Verify recovered dv/dk matches original eta
    verify = verify_reconstructed_eta(recon, eta_fn, k_target)

    return {
        "admissibility": admiss,
        "reconstruction": recon,
        "verification": verify,
        "pass_admissibility": admiss["pass_mills"] and admiss["pass_M_b"],
        "pass_ode_success": recon["ode_success"],
        "pass_eta_recovery": verify.get("pass_eta_recovery", False),
    }


def run_density_identity_verification(k: np.ndarray) -> dict:
    """
    Verify density identity b'*m_b = a'*m_a = v''+v*a'*b' for a nontrivial v(k).

    Use v(k) = 0.2 + 0.02*exp(-k^2/2) (smooth nontrivial smile).
    """
    v = 0.2 + 0.02 * np.exp(-k ** 2 / 2.0)
    v_k = -0.02 * k * np.exp(-k ** 2 / 2.0)
    v_kk = 0.02 * (k ** 2 - 1.0) * np.exp(-k ** 2 / 2.0)

    a = fukasawa_a(k, v)
    b = fukasawa_b(k, v)
    a_k = fukasawa_a_prime(k, v, v_k)
    b_k = fukasawa_b_prime(k, v, v_k)

    BF = butterfly_factor_v(v, v_k, v_kk, a_k, b_k)

    # d(eta)/db = v_kk / b_k
    with np.errstate(divide='ignore', invalid='ignore'):
        eta_prime_b = np.where(np.abs(b_k) > 1e-15, v_kk / b_k, np.nan)
        eta_prime_a = np.where(np.abs(a_k) > 1e-15, v_kk / a_k, np.nan)

    m_b = density_deformation_b(v_k, eta_prime_b, b)
    m_a = density_deformation_a(v_k, eta_prime_a, a)

    bk_mb = b_k * m_b
    ak_ma = a_k * m_a

    n = len(k)
    trim = int(0.02 * n)
    sl = slice(trim, n - trim)

    return {
        "bk_mb_vs_BF_max": float(np.nanmax(np.abs(bk_mb[sl] - BF[sl]))),
        "ak_ma_vs_BF_max": float(np.nanmax(np.abs(ak_ma[sl] - BF[sl]))),
        "bk_mb_vs_ak_ma_max": float(np.nanmax(np.abs(bk_mb[sl] - ak_ma[sl]))),
        "min_BF": float(np.min(BF[sl])),
        "pass_density_identity": (float(np.nanmax(np.abs(bk_mb[sl] - BF[sl]))) < 1e-8 and
                                   float(np.nanmax(np.abs(ak_ma[sl] - BF[sl]))) < 1e-8),
        "_k": k, "_v": v, "_a": a, "_b": b,
        "_m_b": m_b, "_m_a": m_a, "_BF": BF,
        "_bk_mb": bk_mb, "_ak_ma": ak_ma,
    }


def make_plots(bench: dict, direct: dict, ode_result: dict,
               density_id: dict) -> None:
    """Generate diagnostic plots for Experiment 3."""
    fig, axes = plt.subplots(2, 4, figsize=(18, 10))
    fig.suptitle("Experiment 3: Black Fixed-Maturity Verification", fontsize=13)

    # Panel 1: Benchmark v(k) and Fukasawa coords
    ax = axes[0, 0]
    k = bench["_k"]
    ax.plot(k, bench["_a"], "b-", label="a(k)")
    ax.plot(k, bench["_b"], "r-", label="b(k)")
    ax.axhline(0, color="k", lw=0.5, ls="--")
    ax.set_title("Fukasawa a(k), b(k) — constant vol")
    ax.legend(fontsize=8)
    ax.set_xlabel("k")
    ax.set_xlim(-2, 2)

    # Panel 2: h_Q and h_S
    ax = axes[0, 1]
    ax.plot(k, bench["_h_Q"], "b-", label="h_Q(k)")
    ax.plot(k, bench["_h_S"], "r-", label="h_S(k)")
    ax.plot(k, Phi(bench["_b"]), "b:", label="Phi(b) reference")
    ax.plot(k, Phi(bench["_a"]), "r:", label="Phi(a) reference")
    ax.set_title("Pricing/share CDFs vs Phi(b), Phi(a)")
    ax.legend(fontsize=7)
    ax.set_xlabel("k")
    ax.set_xlim(-2, 2)

    # Panel 3: BF formula
    ax = axes[0, 2]
    ax.plot(k, bench["_BF"], "k-", label="v''+v*a'*b'")
    ax.axhline(1.0 / 0.2, color="r", ls="--", lw=1.2, label=f"1/v0={1/0.2:.1f}")
    ax.set_title("Butterfly factor BF = v''+v*a'*b'")
    ax.legend(fontsize=8)
    ax.set_xlabel("k")
    ax.set_xlim(-2, 2)

    # Panel 4: Direct one-coordinate v(b) and k(b)
    ax = axes[0, 3]
    b_arr = direct["b"]
    ax.plot(b_arr, direct["v"], "b-", label="v(b)")
    ax.plot(b_arr, direct["k"], "r-", label="k(b)")
    ax.set_title("Direct 1-coord: v(b) and k(b)")
    ax.legend(fontsize=8)
    ax.set_xlabel("b")
    ax.set_xlim(-4, 4)

    # Panel 5: eta in direct representation (two routes)
    ax = axes[1, 0]
    ax.plot(b_arr, direct["eta_b"], "b-", lw=1.5, label="eta from direct formula")
    ax.plot(b_arr, direct["dv_dk"], "r--", lw=1.5, label="dv/dk (chain rule)")
    ax.set_title("eta(b): direct vs chain rule")
    ax.legend(fontsize=8)
    ax.set_xlabel("b")
    ax.set_xlim(-4, 4)

    # Panel 6: ODE reconstruction v(b) and dk/db
    ax = axes[1, 1]
    b_ode = ode_result["reconstruction"]["b"]
    v_ode = ode_result["reconstruction"]["v"]
    dk_db = ode_result["reconstruction"]["dk_db"]
    ax.plot(b_ode, v_ode, "b-", label="v(b) ODE")
    ax.plot(b_ode, dk_db, "r-", label="dk/db")
    ax.axhline(0, color="k", lw=0.5, ls="--")
    ax.set_title("ODE reconstruction: v(b) and dk/db")
    ax.legend(fontsize=8)
    ax.set_xlabel("b")
    ax.set_xlim(-4, 4)

    # Panel 7: Density identity comparison
    ax = axes[1, 2]
    k_di = density_id["_k"]
    ax.plot(k_di, density_id["_bk_mb"], "b-", lw=1.5, label="b'*m_b")
    ax.plot(k_di, density_id["_ak_ma"], "r--", lw=1.5, label="a'*m_a")
    ax.plot(k_di, density_id["_BF"], "k:", lw=1.5, label="v''+v*a'*b'")
    ax.set_title("Density identity: b'*m_b = a'*m_a = BF")
    ax.legend(fontsize=8)
    ax.set_xlabel("k")
    ax.set_xlim(-2, 2)

    # Panel 8: ODE eta recovery
    ax = axes[1, 3]
    verif = ode_result["verification"]
    if "k_common" in verif and verif["k_common"] is not None:
        kc = verif["k_common"]
        ax.plot(kc, verif["dv_dk"], "b-", lw=1.5, label="dv/dk recovered")
        ax.plot(kc, verif["eta_at_k"], "r--", lw=1.5, label="eta_input(b(k))")
        ax.set_title(f"ODE eta recovery (res={verif['eta_recovery_max_res']:.2e})")
        ax.legend(fontsize=8)
        ax.set_xlabel("k")
    else:
        ax.text(0.5, 0.5, "Not available", ha="center", va="center",
                transform=ax.transAxes)
        ax.set_title("ODE eta recovery")

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp3_black_diagnostics.png", dpi=130, bbox_inches="tight")
    plt.close()
    print("  Saved exp3_black_diagnostics.png")


def save_results(bench: dict, direct: dict, ode_result: dict,
                 density_id: dict) -> pd.DataFrame:
    """Save Experiment 3 results."""
    rows = [
        {
            "test": "constant_vol_benchmark",
            "h_Q_residual": bench["h_Q_residual"],
            "h_S_residual": bench["h_S_residual"],
            "BF_residual": bench["BF_expected_residual"],
            "pass": bench["pass_h_Q"] and bench["pass_h_S"] and bench["pass_BF"],
        },
        {
            "test": "direct_one_coord",
            "eta_residual": direct["eta_residual"],
            "min_v": direct["min_v"],
            "min_dk_db": direct["min_dk_db"],
            "pass": direct["pass_admissibility"] and direct["pass_eta_consistency"],
        },
        {
            "test": "ode_reconstruction",
            "mills_upper_viol": ode_result["admissibility"]["mills_upper_violations"],
            "M_b_min": ode_result["admissibility"]["M_b_min"],
            "ode_success": ode_result["pass_ode_success"],
            "eta_recovery_max_res": ode_result["verification"].get("eta_recovery_max_res", None),
            "pass": ode_result["pass_admissibility"] and ode_result["pass_ode_success"],
        },
        {
            "test": "density_identity",
            "bk_mb_vs_BF": density_id["bk_mb_vs_BF_max"],
            "ak_ma_vs_BF": density_id["ak_ma_vs_BF_max"],
            "pass": density_id["pass_density_identity"],
        },
    ]

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "exp3_results.csv", index=False)
    print("  Saved exp3_results.csv")
    return df


def print_summary(bench: dict, direct: dict, ode_result: dict,
                  density_id: dict) -> None:
    print("\n" + "=" * 70)
    print("EXPERIMENT 3 SUMMARY: Black Fixed-Maturity Verification")
    print("=" * 70)

    ok_bench = bench["pass_h_Q"] and bench["pass_h_S"] and bench["pass_BF"]
    print(f"  [{'PASS' if ok_bench else 'FAIL'}] Constant vol benchmark: "
          f"h_Q_res={bench['h_Q_residual']:.2e}  "
          f"h_S_res={bench['h_S_residual']:.2e}  "
          f"BF_res={bench['BF_expected_residual']:.2e}")

    ok_di = direct["pass_admissibility"] and direct["pass_eta_consistency"]
    print(f"  [{'PASS' if ok_di else 'FAIL'}] Direct one-coordinate: "
          f"eta_res={direct['eta_residual']:.2e}  "
          f"min_dk_db={direct['min_dk_db']:.4f}")

    ok_ode = ode_result["pass_ode_success"] and ode_result["pass_admissibility"]
    eta_res = ode_result["verification"].get("eta_recovery_max_res", float("nan"))
    print(f"  [{'PASS' if ok_ode else 'FAIL'}] ODE reconstruction: "
          f"M_b_min={ode_result['admissibility']['M_b_min']:.4f}  "
          f"eta_recovery_res={eta_res:.2e}")

    ok_di2 = density_id["pass_density_identity"]
    print(f"  [{'PASS' if ok_di2 else 'FAIL'}] Density identity: "
          f"b'*m_b vs BF={density_id['bk_mb_vs_BF_max']:.2e}  "
          f"a'*m_a vs BF={density_id['ak_ma_vs_BF_max']:.2e}")

    all_pass = ok_bench and ok_di and ok_ode and ok_di2
    print(f"\n  Proposition 4.1, Theorem 4.2, Proposition 5.1: "
          f"{'REPRODUCED' if all_pass else 'PARTIAL'}")
    print("=" * 70)


if __name__ == "__main__":
    print("Running Experiment 3: Black Fixed-Maturity Verification...")
    k = np.linspace(-2.0, 2.0, 4001)
    b = np.linspace(-4.0, 4.0, 4001)

    bench = run_constant_vol_benchmark(k, v0=0.2)
    direct = run_direct_one_coord_test(b)
    ode_result = run_ode_reconstruction_test(b, k)
    density_id = run_density_identity_verification(k)

    make_plots(bench, direct, ode_result, density_id)
    df = save_results(bench, direct, ode_result, density_id)
    print_summary(bench, direct, ode_result, density_id)
