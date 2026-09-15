"""
Experiment 2: Bachelier Fixed-Maturity Slice Verification.

Verifies:
  - eta(y) = s'(K(y)) slope interpretation
  - Reciprocal-scale formulas q, K(y), K'(y), eta, m
  - Butterfly formula C''(K) = -(phi*q^3/(q-y*q')^3)*Lq
  - No-arbitrage: C''(K) >= 0 iff Lq <= 0
  - Equality solutions Lc=0, Lp=0, Wronskian W=phi

Covers Propositions 3.1–3.2, Theorem 3.3, Proposition 3.4.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.bachelier_utils import (
    build_bachelier_cases, run_bachelier_diagnostics,
    bach_c, bach_p, bach_c_prime, bach_p_prime,
    bach_c_double_prime, bach_p_double_prime,
    wronskian, L_operator, numerical_deriv, phi,
)
from src.normal_utils import Phi

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def run_experiment2() -> dict:
    """Run all Bachelier slice diagnostics."""
    y_grids = {
        "n2001": np.linspace(-4.0, 4.0, 2001),
        "n5001": np.linspace(-4.0, 4.0, 5001),
        "n8001": np.linspace(-4.0, 4.0, 8001),
    }

    all_results = {}
    cases = build_bachelier_cases()

    for grid_name, y in y_grids.items():
        grid_results = []
        for case in cases:
            diag = run_bachelier_diagnostics(case, y, interior_frac=0.96)
            grid_results.append(diag)
        all_results[grid_name] = grid_results

    return all_results


def verify_basis_functions(y: np.ndarray) -> dict:
    """
    Verify analytic properties of c(y) and p(y):
      - Lc = 0, Lp = 0
      - W(c,p) = phi(y)
      - c'(y) = -Phi(-y), p'(y) = Phi(y)
    """
    c = bach_c(y)
    p = bach_p(y)
    cp = bach_c_prime(y)
    pp = bach_p_prime(y)
    cpp = bach_c_double_prime(y)
    ppp = bach_p_double_prime(y)

    Lc = L_operator(c, cp, cpp, y)
    Lp = L_operator(p, pp, ppp, y)
    W = wronskian(y)

    n = len(y)
    trim = int(0.02 * n)
    sl = slice(trim, n - trim)

    return {
        "Lc_max": float(np.max(np.abs(Lc[sl]))),
        "Lp_max": float(np.max(np.abs(Lp[sl]))),
        "Wronskian_residual": float(np.max(np.abs(W[sl] - phi(y[sl])))),
        "c_prime_residual": float(np.max(np.abs(cp[sl] - (-Phi(-y[sl]))))),
        "p_prime_residual": float(np.max(np.abs(pp[sl] - Phi(y[sl])))),
        "pass_Lc": float(np.max(np.abs(Lc[sl]))) < 1e-12,
        "pass_Lp": float(np.max(np.abs(Lp[sl]))) < 1e-12,
        "pass_Wronskian": float(np.max(np.abs(W[sl] - phi(y[sl])))) < 1e-12,
    }


def verify_gaussian_decaying_closed_form(y: np.ndarray) -> dict:
    """
    For q(y) = (1/0.3)*exp(-y^2/4), verify closed-form expectations:
      eta(y) = y/(2+y^2)
      Lq = -(1.5 + 0.25*y^2)*q
      q - y*q' = (1 + y^2/2)*q > 0
    """
    s0 = 0.3
    q = (1.0 / s0) * np.exp(-y ** 2 / 4.0)
    qp = -(y / 2.0) * q
    qpp = (-0.5 + y ** 2 / 4.0) * q

    Lq_analytic = (-1.5 - y ** 2 / 4.0) * q
    eta_analytic = y / (2.0 + y ** 2)
    denom_analytic = (1.0 + y ** 2 / 2.0) * q

    Lq_num = L_operator(q, qp, qpp, y)
    denom_num = q - y * qp

    n = len(y)
    trim = int(0.02 * n)
    sl = slice(trim, n - trim)

    return {
        "Lq_residual": float(np.max(np.abs(Lq_num[sl] - Lq_analytic[sl]))),
        "denom_residual": float(np.max(np.abs(denom_num[sl] - denom_analytic[sl]))),
        "min_denom": float(np.min(denom_num)),
        "pass_Lq": float(np.max(np.abs(Lq_num[sl] - Lq_analytic[sl]))) < 1e-10,
        "pass_denom": float(np.max(np.abs(denom_num[sl] - denom_analytic[sl]))) < 1e-10,
    }


def make_plots(all_results: dict, y: np.ndarray) -> None:
    """Generate diagnostic plots for Experiment 2."""
    results = all_results["n5001"]
    y_p = np.linspace(-4.0, 4.0, 5001)

    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    fig.suptitle("Experiment 2: Bachelier Slice Verification", fontsize=13)

    colors = plt.cm.tab10(np.linspace(0, 0.8, len(results)))

    # Panel 1: q(y)
    ax = axes[0, 0]
    for r, col in zip(results, colors):
        ax.plot(y_p, r["_q"], color=col, alpha=0.8, label=r["case"][:14])
    ax.set_title("q(y) = 1/s(y)")
    ax.legend(fontsize=7)
    ax.set_xlabel("y")
    ax.set_xlim(-4, 4)

    # Panel 2: denom q - y*q'
    ax = axes[0, 1]
    for r, col in zip(results, colors):
        ax.plot(y_p, r["_denom"], color=col, alpha=0.8, label=r["case"][:14])
    ax.axhline(0, color="k", lw=0.8, ls="--")
    ax.set_title("q(y) - y*q'(y)")
    ax.legend(fontsize=7)
    ax.set_xlabel("y")
    ax.set_xlim(-4, 4)

    # Panel 3: eta(y)
    ax = axes[0, 2]
    for r, col in zip(results, colors):
        ax.plot(y_p, r["_eta"], color=col, alpha=0.8, label=r["case"][:14])
    ax.set_title("eta(y)")
    ax.legend(fontsize=7)
    ax.set_xlabel("y")
    ax.set_xlim(-4, 4)

    # Panel 4: m from two routes
    ax = axes[0, 3]
    for r, col in zip(results, colors):
        ax.plot(y_p, r["_m_Lq"], color=col, alpha=0.8, label=r["case"][:14] + " (Lq)")
        ax.plot(y_p, r["_m_eta"], color=col, alpha=0.5, ls="--")
    ax.axhline(0, color="k", lw=0.8, ls="--")
    ax.set_title("m(y): Lq route vs eta route")
    ax.legend(fontsize=7)
    ax.set_xlabel("y")
    ax.set_xlim(-4, 4)
    ax.set_ylim(-1, 5)

    # Panel 5: Lq
    ax = axes[1, 0]
    for r, col in zip(results, colors):
        ax.plot(y_p, r["_Lq"], color=col, alpha=0.8, label=r["case"][:14])
    ax.axhline(0, color="k", lw=0.8, ls="--")
    ax.set_title("Lq = q'' + y*q' - q")
    ax.legend(fontsize=7)
    ax.set_xlabel("y")
    ax.set_xlim(-4, 4)

    # Panel 6: C''(K)
    ax = axes[1, 1]
    for r, col in zip(results, colors):
        ax.plot(y_p, r["_C_double_K"], color=col, alpha=0.8, label=r["case"][:14])
    ax.axhline(0, color="k", lw=0.8, ls="--")
    ax.set_title("C''(K) butterfly density")
    ax.legend(fontsize=7)
    ax.set_xlabel("y")
    ax.set_xlim(-4, 4)

    # Panel 7: Basis functions c and p
    ax = axes[1, 2]
    ax.plot(y_p, bach_c(y_p), "b-", lw=1.5, label="c(y)")
    ax.plot(y_p, bach_p(y_p), "r-", lw=1.5, label="p(y)")
    ax.plot(y_p, wronskian(y_p), "g--", lw=1.2, label="W(c,p)")
    ax.plot(y_p, phi(y_p), "k:", lw=1.2, label="phi(y)")
    ax.set_title("Equality basis c, p and Wronskian")
    ax.legend(fontsize=7)
    ax.set_xlabel("y")
    ax.set_xlim(-4, 4)

    # Panel 8: Summary table
    ax = axes[1, 3]
    ax.axis("off")
    table_data = []
    for r in results:
        status = "✓" if (r["pass_admissibility"] and r["pass_m_two_routes"]
                          and r["pass_sign_equivalence"]) else "✗"
        table_data.append([
            r["case"][:18],
            f"{r['m_residual_two_routes']:.2e}",
            f"{r['h_cdf_residual']:.2e}",
            status,
        ])
    table = ax.table(
        cellText=table_data,
        colLabels=["Case", "|m res.|", "|h res.|", "Pass"],
        loc="center", cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    ax.set_title("Bachelier identity summary", fontsize=8)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp2_bachelier_diagnostics.png", dpi=130,
                bbox_inches="tight")
    plt.close()
    print("  Saved exp2_bachelier_diagnostics.png")


def save_results(all_results: dict, basis_check: dict, closed_form: dict) -> pd.DataFrame:
    """Save experiment 2 results."""
    rows = []
    for grid_name, results in all_results.items():
        for r in results:
            rows.append({
                "grid": grid_name,
                "case": r["case"],
                "min_q": r["min_q"],
                "min_denom": r["min_denom"],
                "m_residual_two_routes": r["m_residual_two_routes"],
                "h_cdf_residual": r["h_cdf_residual"],
                "sign_violations": r["sign_violations_C_vs_Lq"],
                "wronskian_residual": r["wronskian_residual"],
                "eta_analytic_max_res": r["eta_analytic_max_res"],
                "pass_admissibility": r["pass_admissibility"],
                "pass_m_two_routes": r["pass_m_two_routes"],
                "pass_sign_equivalence": r["pass_sign_equivalence"],
                "pass_wronskian": r["pass_wronskian"],
                "pass_h_cdf": r["pass_h_cdf"],
            })

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "exp2_results.csv", index=False)

    summary = {"basis_functions": basis_check, "closed_form_gaussian": closed_form}
    with open(RESULTS_DIR / "exp2_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("  Saved exp2_results.csv and exp2_summary.json")
    return df


def print_summary(df: pd.DataFrame, basis: dict, cf: dict) -> None:
    print("\n" + "=" * 70)
    print("EXPERIMENT 2 SUMMARY: Bachelier Slice Verification")
    print("=" * 70)
    med = df[df["grid"] == "n5001"]
    for _, row in med.iterrows():
        ok = (row["pass_admissibility"] and row["pass_m_two_routes"] and
              row["pass_sign_equivalence"] and row["pass_h_cdf"])
        print(f"  [{'PASS' if ok else 'FAIL'}] {row['case']:<28s}  "
              f"m_res={row['m_residual_two_routes']:.2e}  "
              f"h_res={row['h_cdf_residual']:.2e}")

    print(f"\n  Basis functions Lc, Lp:  "
          f"max|Lc|={basis['Lc_max']:.2e}  max|Lp|={basis['Lp_max']:.2e}  "
          f"W_res={basis['Wronskian_residual']:.2e}")
    print(f"  Gaussian-decaying Lq residual: {cf['Lq_residual']:.2e}  "
          f"denom residual: {cf['denom_residual']:.2e}")

    all_pass = med[["pass_admissibility", "pass_m_two_routes",
                     "pass_sign_equivalence", "pass_h_cdf"]].all().all()
    print(f"\n  Propositions 3.1-3.2, Theorem 3.3, Prop 3.4: "
          f"{'REPRODUCED' if all_pass else 'PARTIAL'}")
    print("=" * 70)


if __name__ == "__main__":
    print("Running Experiment 2: Bachelier Fixed-Maturity Slice Verification...")
    all_results = run_experiment2()

    y_medium = np.linspace(-4.0, 4.0, 5001)
    basis_check = verify_basis_functions(y_medium)
    closed_form = verify_gaussian_decaying_closed_form(y_medium)

    make_plots(all_results, y_medium)
    df = save_results(all_results, basis_check, closed_form)
    print_summary(df, basis_check, closed_form)
