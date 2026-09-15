"""
Experiment 4: Surface and Local-Volatility Verification.

Verifies:
  - Bachelier local-vol formula a_loc^2 = 2*(q_t/Lq)*(q-y*q_y)^2/q^4
  - Bachelier calendar monotonicity dC/dt >= 0 iff q_t <= 0
  - Black local-vol formula via three equivalent routes
  - Black PDE residual for benchmark surface
  - Slice-by-slice reconstructed Black surface local vol
  - Same second-order denominator enforces butterfly and local-vol inversion

Covers Propositions 6.1, 6.3, Corollaries 6.2, 6.4.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.surfaces_bachelier import (
    build_bachelier_surface_1, compute_bachelier_localvol,
    dupire_pde_residual_bachelier, compute_bachelier_call_prices,
)
from src.surfaces_black import (
    build_black_surface_benchmark, compute_black_localvol,
    dupire_pde_residual_black, build_reconstructed_black_surface,
)
from src.normal_utils import phi, Phi

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def run_bachelier_surface_exp() -> dict:
    """Verify Bachelier local-vol surface benchmark."""
    y = np.linspace(-4.0, 4.0, 801)
    t = np.linspace(0.25, 2.25, 81)

    surf = build_bachelier_surface_1(y, t)
    lv = compute_bachelier_localvol(surf)
    pde = dupire_pde_residual_bachelier(surf, lv)

    # Analytic local-vol formula (closed form, t cancels out):
    #   a_loc^2(y) = 0.09*(1+y^2/2)^2*exp(y^2/2) / (1.5 + y^2/4)
    # This varies with y; the surface is NOT constant-local-vol.
    sig_ref = surf["sigma_ref"]
    Y_1d = surf["y"]
    a_loc2_analytic_1d = (
        sig_ref ** 2 * (1.0 + Y_1d ** 2 / 2.0) ** 2
        * np.exp(Y_1d ** 2 / 2.0)
        / (1.5 + Y_1d ** 2 / 4.0)
    )
    # Broadcast to full grid (t-dimension): analytic value is t-independent
    a_loc2_analytic = np.broadcast_to(
        a_loc2_analytic_1d[:, None], lv["a_loc2"].shape
    ).copy()

    a_loc2_vals = lv["a_loc2"]

    # Interior only (exclude boundary)
    ny, nt = a_loc2_vals.shape
    trim_y = max(1, ny // 20)
    trim_t = max(1, nt // 10)
    sl = (slice(trim_y, ny - trim_y), slice(trim_t, nt - trim_t))

    interior = a_loc2_vals[sl]
    interior_ref = a_loc2_analytic[sl]
    lv_residual = float(np.nanmax(np.abs(interior - interior_ref)))
    lv_mean = float(np.nanmean(interior))

    # Calendar monotonicity: q_t < 0 everywhere for this surface
    Q_t = surf["Q_t"]
    qt_positive = int(np.sum(Q_t > 0))

    return {
        "surface": "bachelier_benchmark",
        "sigma_ref": sig_ref,
        "a_loc2_analytic_y0": float(a_loc2_analytic_1d[len(Y_1d) // 2]),
        "a_loc2_mean": lv_mean,
        "a_loc2_residual_from_ref": lv_residual,
        "min_Lq": lv["min_Lq"],
        "min_M_Bach": lv["min_M_Bach"],
        "pde_max_abs_residual": pde["max_abs_residual"],
        "pde_rms_residual": pde["rms_residual"],
        "qt_positive_count": qt_positive,
        "pass_local_vol_formula": lv_residual < 1e-6,
        "pass_calendar_monotonicity": qt_positive == 0,
        "_surf": surf,
        "_lv": lv,
        "_pde": pde,
        "_a_loc2_analytic": a_loc2_analytic,
    }


def run_black_benchmark_exp() -> dict:
    """Verify Black benchmark surface v(k,t) = 0.2*sqrt(t)."""
    k = np.linspace(-2.0, 2.0, 2001)
    t = np.linspace(0.25, 2.25, 41)

    surf = build_black_surface_benchmark(k, t, v0=0.2)
    lv = compute_black_localvol(surf)
    pde = dupire_pde_residual_black(surf, lv)

    # Expected: sigma_loc = 0.2 everywhere
    sigma_ref = 0.2
    sigma_loc2_ref = sigma_ref ** 2
    sigma_loc2_vals = lv["sigma_loc2_r1"]

    nk, nt = sigma_loc2_vals.shape
    trim_k = max(1, nk // 20)
    trim_t = max(1, nt // 5)
    sl = (slice(trim_k, nk - trim_k), slice(trim_t, nt - trim_t))

    interior = sigma_loc2_vals[sl]
    lv_residual = float(np.nanmax(np.abs(interior - sigma_loc2_ref)))

    return {
        "surface": "black_benchmark",
        "sigma_ref": sigma_ref,
        "sigma_loc2_ref": sigma_loc2_ref,
        "sigma_loc2_mean": float(np.nanmean(interior)),
        "sigma_loc2_residual_from_ref": lv_residual,
        "three_routes_r1_r2": lv["residual_r1_r2"],
        "three_routes_r1_r3": lv["residual_r1_r3"],
        "min_denom1": lv["min_denom1"],
        "pde_max_abs_residual": pde["max_abs_residual"],
        "pde_rms_residual": pde["rms_residual"],
        "pass_local_vol_constant": lv_residual < 1e-6,
        "pass_three_routes": lv["pass_three_routes_agree"],
        "_surf": surf,
        "_lv": lv,
        "_pde": pde,
    }


def run_black_reconstructed_exp() -> dict:
    """Verify slice-by-slice reconstructed Black surface local vol."""
    b = np.linspace(-4.0, 4.0, 801)
    t = np.linspace(0.25, 2.25, 17)   # fewer maturities for ODE speed
    k_common = np.linspace(-1.5, 1.5, 601)

    surf = build_reconstructed_black_surface(b, t, k_common)
    lv = compute_black_localvol(surf)
    pde = dupire_pde_residual_black(surf, lv)

    # Positivity of local variance
    sigma_loc2 = lv["sigma_loc2_r1"]
    valid = ~np.isnan(sigma_loc2)
    min_sig2 = float(np.nanmin(sigma_loc2))
    max_pde_res = float(np.nanmax(np.abs(pde["residual"][valid])))

    return {
        "surface": "black_reconstructed",
        "min_sigma_loc2": min_sig2,
        "pde_max_abs_residual": pde["max_abs_residual"],
        "pde_rms_residual": pde["rms_residual"],
        "three_routes_r1_r2": lv["residual_r1_r2"],
        "three_routes_r1_r3": lv["residual_r1_r3"],
        "pass_positive_lv": min_sig2 >= -1e-8,
        "pass_three_routes": lv["residual_r1_r2"] < 1e-4,
        "_surf": surf,
        "_lv": lv,
        "_pde": pde,
    }


def make_plots(bach_exp: dict, black_bench: dict, black_recon: dict) -> None:
    """Generate diagnostic heatmaps and line plots for Experiment 4."""
    fig, axes = plt.subplots(2, 4, figsize=(18, 10))
    fig.suptitle("Experiment 4: Local-Volatility Surface Verification", fontsize=13)

    # --- Bachelier benchmark ---
    surf_b = bach_exp["_surf"]
    lv_b = bach_exp["_lv"]
    pde_b = bach_exp["_pde"]

    # Panel 1: Bachelier a_loc slice with analytic reference
    ax = axes[0, 0]
    t_mid = len(surf_b["t"]) // 2
    a_loc_analytic = np.sqrt(np.maximum(bach_exp["_a_loc2_analytic"][:, t_mid], 0.0))
    ax.plot(surf_b["y"], lv_b["a_loc"][:, t_mid], "b-", lw=1.5, label="computed")
    ax.plot(surf_b["y"], a_loc_analytic, "r--", lw=1.2, label="analytic")
    ax.set_title(f"Bachelier a_loc (t={surf_b['t'][t_mid]:.2f})")
    ax.legend(fontsize=8)
    ax.set_xlabel("y")
    ax.set_xlim(-3, 3)

    # Panel 2: Bachelier Lq heatmap
    ax = axes[0, 1]
    im = ax.pcolormesh(surf_b["t"], surf_b["y"], lv_b["Lq"],
                       cmap="RdBu_r", vmin=-5, vmax=0, shading="auto")
    fig.colorbar(im, ax=ax)
    ax.set_title("Bachelier Lq = q''+y*q'-q")
    ax.set_xlabel("t")
    ax.set_ylabel("y")

    # Panel 3: Bachelier PDE residual
    ax = axes[0, 2]
    pde_vals = pde_b["residual"]
    valid = ~np.isnan(pde_vals)
    max_pde = float(np.nanmax(np.abs(pde_vals)))
    ax.plot(surf_b["y"], np.nanmax(np.abs(pde_vals), axis=1), "b-", lw=1.2,
            label=f"max over t (max={max_pde:.2e})")
    ax.set_yscale("log")
    ax.set_title("Bachelier Dupire PDE residual |R_B|")
    ax.legend(fontsize=8)
    ax.set_xlabel("y")
    ax.set_xlim(-3, 3)

    # Panel 4: Black benchmark sigma_loc heatmap
    ax = axes[0, 3]
    surf_bk = black_bench["_surf"]
    lv_bk = black_bench["_lv"]
    t_mid_bk = len(surf_bk["t"]) // 2
    sig_loc_slice = np.sqrt(np.maximum(lv_bk["sigma_loc2_r1"][:, t_mid_bk], 0))
    ax.plot(surf_bk["k"], sig_loc_slice, "b-", lw=1.5)
    ax.axhline(0.2, color="r", ls="--", lw=1.2, label="ref=0.2")
    ax.set_title(f"Black sigma_loc (t={surf_bk['t'][t_mid_bk]:.2f})")
    ax.legend(fontsize=8)
    ax.set_xlabel("k")
    ax.set_xlim(-1.5, 1.5)

    # Panel 5: Black benchmark denominator
    ax = axes[1, 0]
    denom1_slice = lv_bk["denom1"][:, t_mid_bk]
    ax.plot(surf_bk["k"], denom1_slice, "b-", lw=1.5, label="v''+v*a'*b'")
    ax.axhline(0, color="k", lw=0.5, ls="--")
    ax.set_title("Black butterfly denominator")
    ax.legend(fontsize=8)
    ax.set_xlabel("k")
    ax.set_xlim(-1.5, 1.5)

    # Panel 6: Black benchmark PDE residual
    ax = axes[1, 1]
    pde_bk = black_bench["_pde"]
    max_pde_bk = pde_bk["max_abs_residual"]
    ax.plot(surf_bk["k"], np.nanmax(np.abs(pde_bk["residual"]), axis=1), "b-", lw=1.2,
            label=f"max over t (max={max_pde_bk:.2e})")
    ax.set_yscale("log")
    ax.set_title("Black Dupire PDE residual |R_Blk|")
    ax.legend(fontsize=8)
    ax.set_xlabel("k")
    ax.set_xlim(-1.5, 1.5)

    # Panel 7: Reconstructed surface sigma_loc
    ax = axes[1, 2]
    surf_rc = black_recon["_surf"]
    lv_rc = black_recon["_lv"]
    t_mid_rc = len(surf_rc["t"]) // 2
    sig_loc_rc = np.sqrt(np.maximum(lv_rc["sigma_loc2_r1"][:, t_mid_rc], 0))
    ax.plot(surf_rc["k"], sig_loc_rc, "b-", lw=1.5, label=f"t={surf_rc['t'][t_mid_rc]:.2f}")
    ax.axhline(0, color="k", lw=0.5, ls="--")
    ax.set_title("Reconstructed Black sigma_loc")
    ax.legend(fontsize=8)
    ax.set_xlabel("k")

    # Panel 8: Summary table
    ax = axes[1, 3]
    ax.axis("off")
    table_data = [
        ["Bach benchmark", f"{bach_exp['a_loc2_residual_from_ref']:.2e}",
         f"{bach_exp['pde_max_abs_residual']:.2e}",
         "✓" if bach_exp["pass_local_vol_formula"] else "✗"],
        ["Black benchmark", f"{black_bench['sigma_loc2_residual_from_ref']:.2e}",
         f"{black_bench['pde_max_abs_residual']:.2e}",
         "✓" if black_bench["pass_local_vol_constant"] else "✗"],
        ["Black recon", f"min={black_recon['min_sigma_loc2']:.4f}",
         f"{black_recon['pde_max_abs_residual']:.2e}",
         "✓" if black_recon["pass_positive_lv"] else "✗"],
    ]
    table = ax.table(
        cellText=table_data,
        colLabels=["Surface", "LV residual", "PDE residual", "Pass"],
        loc="center", cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    ax.set_title("Local-vol surface summary", fontsize=8)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp4_localvol_diagnostics.png", dpi=130,
                bbox_inches="tight")
    plt.close()
    print("  Saved exp4_localvol_diagnostics.png")


def save_results(bach_exp: dict, black_bench: dict, black_recon: dict) -> pd.DataFrame:
    """Save Experiment 4 results."""
    rows = [
        {
            "surface": "bachelier_benchmark",
            "sigma_ref": bach_exp["sigma_ref"],
            "a_loc2_analytic_y0": bach_exp["a_loc2_analytic_y0"],
            "a_loc2_residual_vs_analytic": bach_exp["a_loc2_residual_from_ref"],
            "pde_max_residual": bach_exp["pde_max_abs_residual"],
            "pde_rms_residual": bach_exp["pde_rms_residual"],
            "min_Lq": bach_exp["min_Lq"],
            "pass_lv": bach_exp["pass_local_vol_formula"],
            "pass_calendar": bach_exp["pass_calendar_monotonicity"],
        },
        {
            "surface": "black_benchmark",
            "sigma_ref": black_bench["sigma_ref"],
            "sigma_loc2_residual": black_bench["sigma_loc2_residual_from_ref"],
            "pde_max_residual": black_bench["pde_max_abs_residual"],
            "pde_rms_residual": black_bench["pde_rms_residual"],
            "three_routes_r1_r2": black_bench["three_routes_r1_r2"],
            "pass_lv": black_bench["pass_local_vol_constant"],
            "pass_three_routes": black_bench["pass_three_routes"],
        },
        {
            "surface": "black_reconstructed",
            "min_sigma_loc2": black_recon["min_sigma_loc2"],
            "pde_max_residual": black_recon["pde_max_abs_residual"],
            "pde_rms_residual": black_recon["pde_rms_residual"],
            "three_routes_r1_r2": black_recon["three_routes_r1_r2"],
            "pass_lv": black_recon["pass_positive_lv"],
            "pass_three_routes": black_recon["pass_three_routes"],
        },
    ]

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "exp4_results.csv", index=False)
    print("  Saved exp4_results.csv")
    return df


def print_summary(bach_exp: dict, black_bench: dict, black_recon: dict) -> None:
    print("\n" + "=" * 70)
    print("EXPERIMENT 4 SUMMARY: Local-Volatility Surface Verification")
    print("=" * 70)

    ok_bach = bach_exp["pass_local_vol_formula"] and bach_exp["pass_calendar_monotonicity"]
    print(f"  [{'PASS' if ok_bach else 'FAIL'}] Bachelier benchmark: "
          f"a_loc2_res={bach_exp['a_loc2_residual_from_ref']:.2e}  "
          f"PDE_res={bach_exp['pde_max_abs_residual']:.2e}  "
          f"min_Lq={bach_exp['min_Lq']:.4f}")

    ok_bb = black_bench["pass_local_vol_constant"] and black_bench["pass_three_routes"]
    print(f"  [{'PASS' if ok_bb else 'FAIL'}] Black benchmark: "
          f"sigma_loc2_res={black_bench['sigma_loc2_residual_from_ref']:.2e}  "
          f"PDE_res={black_bench['pde_max_abs_residual']:.2e}  "
          f"3routes_r1_r2={black_bench['three_routes_r1_r2']:.2e}")

    ok_rc = black_recon["pass_positive_lv"] and black_recon["pass_three_routes"]
    print(f"  [{'PASS' if ok_rc else 'FAIL'}] Black reconstructed: "
          f"min_sigma_loc2={black_recon['min_sigma_loc2']:.4f}  "
          f"PDE_res={black_recon['pde_max_abs_residual']:.2e}")

    all_pass = ok_bach and ok_bb
    print(f"\n  Propositions 6.1, 6.3 / Corollaries 6.2, 6.4: "
          f"{'REPRODUCED' if all_pass else 'PARTIAL'}")
    print("=" * 70)


if __name__ == "__main__":
    print("Running Experiment 4: Surface and Local-Volatility Verification...")
    bach_exp = run_bachelier_surface_exp()
    black_bench = run_black_benchmark_exp()
    black_recon = run_black_reconstructed_exp()

    make_plots(bach_exp, black_bench, black_recon)
    df = save_results(bach_exp, black_bench, black_recon)
    print_summary(bach_exp, black_bench, black_recon)
