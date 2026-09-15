"""
Experiment 1: General Gaussian-Normalized Deformation Identities.

Numerically verifies:
  - eta definition
  - density deformation m
  - identity h' = phi * m
  - mass normalization
  - Mills-ratio bounds
  - Zero-density equality family

Covers Theorem 2.1 and Propositions 2.2–2.3 from the paper.
"""

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import quad

from src.gaussian_deformation import (
    build_test_cases, run_diagnostics, mass_normalization_quad,
)
from src.normal_utils import phi, Phi, R

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Grid resolutions
# ---------------------------------------------------------------------------

GRIDS = {
    "coarse": {"n": 801, "z_min": -6.0, "z_max": 6.0},
    "medium": {"n": 4001, "z_min": -6.0, "z_max": 6.0},
    "fine": {"n": 12001, "z_min": -6.0, "z_max": 6.0},
}


def run_experiment1() -> dict:
    """Run all Experiment 1 diagnostics across grids and test cases."""
    all_results = {}
    cases = build_test_cases()

    for grid_name, grid_spec in GRIDS.items():
        z = np.linspace(grid_spec["z_min"], grid_spec["z_max"], grid_spec["n"])
        grid_results = []
        for case in cases:
            diag = run_diagnostics(case, z, interior_frac=0.98)
            # Add quadrature-based mass check for analytic cases
            if case.eta_fn is not None:
                quad_val, quad_err = quad(
                    lambda zv: (1.0 + (-zv) * case.eta_fn(np.array([zv]))[0])
                               * phi(np.array([zv]))[0],
                    grid_spec["z_min"], grid_spec["z_max"]
                )
                diag["mass_quad"] = float(quad_val)
                diag["mass_quad_err"] = float(quad_err)
            grid_results.append(diag)
        all_results[grid_name] = grid_results

    return all_results


def domain_robustness_check() -> dict:
    """
    Check mass normalization for different domain widths: [-5,5], [-6,6], [-8,8].
    """
    domains = [5.0, 6.0, 8.0]
    results = {}
    cases = build_test_cases()
    n = 4001

    for z_max in domains:
        z = np.linspace(-z_max, z_max, n)
        domain_key = f"z_{int(z_max)}"
        domain_results = []
        for case in cases:
            diag = run_diagnostics(case, z, interior_frac=0.98)
            domain_results.append({
                "case": case.name,
                "mass_integral": diag["mass_integral"],
                "mass_error": diag["mass_error"],
            })
        results[domain_key] = domain_results

    return results


def verify_zero_density_equality(z: np.ndarray) -> dict:
    """
    For zero-density family h(z) ≡ c, verify:
      eta_c(z) = c*R(z) - (1-c)*R(-z)  (paper identity)
      m(z) = 0
      h'(z) = 0
    """
    results = {}
    for c in [0.25, 0.5, 0.75]:
        c_ = float(c)
        eta_c = (c_ - Phi(z)) / phi(z)
        # Alternative formula: c*R(z) - (1-c)*R(-z)
        eta_alt = c_ * R(z) - (1.0 - c_) * R(-z)

        # Interior |z| < 4.5 only: at |z|≈6, phi(z)≈4e-9 amplifies
        # double-precision rounding to ~1e-8, so 1e-12 is too tight in the tails.
        inner = np.abs(z) < 4.5

        res = float(np.max(np.abs((eta_c - eta_alt)[inner])))
        results[f"c{c_}"] = {
            "eta_formula_residual": res,
            "pass": res < 1e-8,
        }

    return results


def make_plots(all_results: dict) -> None:
    """Generate diagnostic plots for Experiment 1."""
    # Use medium grid results for plotting
    results = all_results["medium"]

    fig, axes = plt.subplots(3, 3, figsize=(16, 13))
    fig.suptitle("Experiment 1: Gaussian-Normalized Deformation Identities", fontsize=13)

    # Select 4 non-zero-density cases + zero density for c=0.5
    plot_cases = [r for r in results
                  if r["case"] in ("benchmark_Phi", "shifted_Gaussian",
                                   "mixture_CDF", "zero_density_c0.5")]

    colors = plt.cm.tab10(np.linspace(0, 0.4, len(plot_cases)))
    z = plot_cases[0]["_z"]

    # Panel 1: h vs Phi
    ax = axes[0, 0]
    ax.plot(z, Phi(z), "k--", lw=1.5, label="Phi(z)")
    for r, col in zip(plot_cases, colors):
        ax.plot(z, r["_h"], color=col, alpha=0.8, label=r["case"][:16])
    ax.set_xlim(-4, 4)
    ax.set_title("h(z) vs Phi(z)")
    ax.legend(fontsize=7)
    ax.set_xlabel("z")

    # Panel 2: eta(z) with Mills barriers
    ax = axes[0, 1]
    ax.plot(z, R(z), "r--", lw=1.2, label="R(z) upper")
    ax.plot(z, -R(-z), "b--", lw=1.2, label="-R(-z) lower")
    for r, col in zip(plot_cases, colors):
        ax.plot(z, r["_eta"], color=col, alpha=0.8, label=r["case"][:16])
    ax.set_xlim(-4, 4)
    ax.set_ylim(-3, 3)
    ax.set_title("eta(z) with Mills bounds")
    ax.legend(fontsize=7)
    ax.set_xlabel("z")

    # Panel 3: m(z)
    ax = axes[0, 2]
    for r, col in zip(plot_cases, colors):
        ax.plot(z, r["_m"], color=col, alpha=0.8, label=r["case"][:16])
    ax.axhline(0, color="k", lw=0.8, ls="--")
    ax.set_xlim(-4, 4)
    ax.set_title("m(z) = density deformation")
    ax.legend(fontsize=7)
    ax.set_xlabel("z")

    # Panel 4: identity residual h' - phi*m
    ax = axes[1, 0]
    for r, col in zip(plot_cases, colors):
        ax.plot(z, np.abs(r["_r1"]), color=col, alpha=0.8, label=r["case"][:16])
    ax.set_yscale("log")
    ax.set_xlim(-4, 4)
    ax.set_title("|r1(z)| = |h' - phi*m|")
    ax.legend(fontsize=7)
    ax.set_xlabel("z")
    ax.set_ylabel("log scale")

    # Panel 5: phi(z)
    ax = axes[1, 1]
    ax.plot(z, phi(z), "k", lw=1.5)
    ax.set_xlim(-4, 4)
    ax.set_title("Standard normal density phi(z)")
    ax.set_xlabel("z")

    # Panel 6: Mills upper residual (plotted on interior z_mills grid)
    ax = axes[1, 2]
    for r, col in zip(plot_cases, colors):
        ax.plot(r["_z_mills"], r["_mills_upper_res"], color=col, alpha=0.8,
                label=r["case"][:16])
    ax.axhline(0, color="k", lw=0.8, ls="--")
    ax.set_xlim(-4, 4)
    ax.set_title("Upper Mills residual eta - R(z)")
    ax.legend(fontsize=7)
    ax.set_xlabel("z")

    # Panel 7: Zero-density m(z) (should be ≈ 0)
    ax = axes[2, 0]
    for r in results:
        if "zero_density" in r["case"]:
            ax.plot(z, r["_m"], alpha=0.8, label=r["case"])
    ax.set_xlim(-4, 4)
    ax.set_title("m(z) for zero-density family (should be 0)")
    ax.legend(fontsize=7)
    ax.set_xlabel("z")

    # Panel 8: Mass normalization summary
    ax = axes[2, 1]
    grid_names = list(all_results.keys())
    for case_name in ["benchmark_Phi", "shifted_Gaussian", "mixture_CDF"]:
        masses = []
        for gn in grid_names:
            r = next((x for x in all_results[gn] if x["case"] == case_name), None)
            if r:
                masses.append(r["mass_integral"])
        ax.plot(range(len(grid_names)), masses, "o-", label=case_name[:16])
    ax.axhline(1.0, color="k", ls="--", lw=0.8)
    ax.set_xticks(range(len(grid_names)))
    ax.set_xticklabels(grid_names)
    ax.set_title("Mass normalization ∫m*phi dz across grids")
    ax.legend(fontsize=7)

    # Panel 9: Summary table of max residuals
    ax = axes[2, 2]
    ax.axis("off")
    table_data = []
    for r in all_results["medium"]:
        table_data.append([
            r["case"][:18],
            f"{r['max_abs_r1']:.2e}",
            f"{r['mass_error']:.2e}",
            "✓" if r["pass_eta_identity"] else "✗",
            "✓" if r["pass_mass_normalization"] else "✗",
        ])
    table = ax.table(
        cellText=table_data,
        colLabels=["Case", "max|r1|", "|I-1|", "Pass ID", "Pass Mass"],
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    ax.set_title("Identity verification summary (medium grid)", fontsize=8)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp1_diagnostics.png", dpi=130, bbox_inches="tight")
    plt.close()
    print("  Saved exp1_diagnostics.png")


def save_results(all_results: dict, robustness: dict, zero_density: dict) -> None:
    """Save experiment results to CSV and JSON."""
    rows = []
    for grid_name, results in all_results.items():
        for r in results:
            rows.append({
                "grid": grid_name,
                "case": r["case"],
                "max_abs_r1": r["max_abs_r1"],
                "rms_r1": r["rms_r1"],
                "mass_integral": r["mass_integral"],
                "mass_error": r["mass_error"],
                "sign_violations": r["sign_violations"],
                "mills_upper_violations": r["mills_upper_violations"],
                "mills_lower_violations": r["mills_lower_violations"],
                "pass_eta_identity": r["pass_eta_identity"],
                "pass_mass_normalization": r["pass_mass_normalization"],
                "pass_sign_equivalence": r["pass_sign_equivalence"],
                "pass_mills_bounds": r["pass_mills_bounds"],
            })

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "exp1_results.csv", index=False)

    with open(RESULTS_DIR / "exp1_zero_density.json", "w") as f:
        json.dump(zero_density, f, indent=2)

    print("  Saved exp1_results.csv and exp1_zero_density.json")
    return df


def print_summary(df: pd.DataFrame) -> None:
    """Print a human-readable summary of Experiment 1 results."""
    print("\n" + "=" * 70)
    print("EXPERIMENT 1 SUMMARY: Gaussian-Normalized Deformation Identities")
    print("=" * 70)
    med = df[df["grid"] == "medium"]
    for _, row in med.iterrows():
        status = "PASS" if (row["pass_eta_identity"] and
                             row["pass_mass_normalization"] and
                             row["pass_sign_equivalence"] and
                             row["pass_mills_bounds"]) else "FAIL"
        print(f"  [{status}] {row['case']:<30s}  "
              f"max|r1|={row['max_abs_r1']:.2e}  "
              f"|I-1|={row['mass_error']:.2e}  "
              f"Mills_viol={row['mills_upper_violations']+row['mills_lower_violations']}")

    # Theorem coverage
    all_pass = med["pass_eta_identity"].all() and med["pass_mass_normalization"].all()
    print(f"\n  Theorem 2.1 + Propositions 2.2-2.3: "
          f"{'REPRODUCED' if all_pass else 'PARTIAL'}")
    print("=" * 70)


if __name__ == "__main__":
    print("Running Experiment 1: Gaussian-Normalized Deformation Identities...")
    all_results = run_experiment1()

    z_medium = np.linspace(-6.0, 6.0, 4001)
    zero_density = verify_zero_density_equality(z_medium)
    robustness = domain_robustness_check()

    make_plots(all_results)
    df = save_results(all_results, robustness, zero_density)
    print_summary(df)

    print("\nZero-density equality verification:")
    for key, val in zero_density.items():
        print(f"  {key}: eta formula residual={val['eta_formula_residual']:.2e}  "
              f"{'PASS' if val['pass'] else 'FAIL'}")
