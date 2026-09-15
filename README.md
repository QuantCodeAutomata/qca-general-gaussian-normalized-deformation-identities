# QCA — General Gaussian-Normalized Deformation Identities

Numerical verification of the paper's Gaussian-normalized coordinate framework for
options pricing in Bachelier and Black settings. All experiments are **fully synthetic**
(no market data required).

---

## Repository Structure

```
.
├── data/              # Placeholder (no market data — synthetic only)
├── src/               # Core library modules
│   ├── normal_utils.py          # φ, Φ, Mills ratio R(z)
│   ├── gaussian_deformation.py  # η, m, Mills bounds, mass normalization
│   ├── bachelier_utils.py       # Bachelier kernels c/p, reciprocal-scale q
│   ├── black_coords.py          # Black coordinates a/b, h_Q, h_S, density identity
│   ├── reconstruction.py        # ODE smile reconstruction, parametric inversion
│   ├── surfaces_bachelier.py    # Bachelier surface local-vol and Dupire PDE
│   └── surfaces_black.py        # Black surface local-vol and Dupire PDE
├── exp/               # Experiment scripts
│   ├── exp1_gaussian_deformation.py  # Exp 1: Theorem 2.1, Props 2.2–2.3
│   ├── exp2_bachelier_slice.py       # Exp 2: Props 3.1–3.2, Thm 3.3, Prop 3.4
│   ├── exp3_black_verification.py    # Exp 3: Prop 4.1, Thm 4.2, Prop 5.1
│   └── exp4_surface_localvol.py      # Exp 4: Props 6.1, 6.3, Cors 6.2, 6.4
├── tests/             # pytest test suite (100 tests)
│   ├── test_exp1.py
│   ├── test_exp2.py
│   ├── test_exp3.py
│   └── test_exp4.py
├── results/           # Generated outputs (CSV, JSON, PNG)
│   └── RESULTS.md     # Summary of all experiment findings
├── conftest.py
└── README.md
```

---

## Experiments

### Exp 1 — Gaussian-Normalized Deformation Identities
Verifies the core deformation calculus on synthetic CDFs (benchmark Φ, shifted
Gaussian, mixture CDF, zero-density family). Checks:
- `η(z) = (h(z) − Φ(z)) / φ(z)`
- `m(z) = 1 + η′(z) − z η(z)`
- `h′(z) = φ(z) m(z)` (max residual < 1e-12 on analytic cases)
- Mass normalization `∫ m φ dz = 1` (error < 3e-6)
- Mills-ratio bounds (zero violations)

### Exp 2 — Bachelier Slice Verification
Reciprocal-scale parameterisation `q(y) = 1/s(y)`, butterfly operator
`Lq = q″ + y q′ − q`, and equality basis functions `c(y)`, `p(y)`:
- `η(y) = −q′/(q − y q′)` (max residual < 4e-12 on analytic cases)
- `Lc = Lp = 0`, Wronskian `W = φ(y)` (residual 5.5e-17)
- No-arbitrage equivalence `C″ ≥ 0 ↔ Lq ≤ 0`

### Exp 3 — Black Coordinates (Fukasawa)
Fukasawa coordinates `a(k) = k/v − v/2`, `b(k) = k/v + v/2`, pricing- and
share-measure CDFs, density identity, and ODE reconstruction:
- `h_Q = Φ(b) + φ(b) η` (residual 7.8e-16 on benchmark)
- `b′ m_b = a′ m_a = v″ + v a′ b′` (residual 2.7e-15)
- ODE eta-recovery residual 5.4e-8

### Exp 4 — Local-Vol Surfaces
Local-volatility formulas in Bachelier and Black settings; Dupire PDE residuals:
- Bachelier: `a_loc²` vs analytic reference (residual 8.0e-13), PDE residual 9.7e-17
- Black benchmark: `σ_loc = 0.2` constant (residual 6.9e-18), three routes agree
- Black reconstructed: positive `σ_loc²` everywhere admissible

---

## Quick Start

```bash
# Install dependencies (all are standard; no special quant packages needed)
pip install numpy scipy matplotlib pandas

# Run the full test suite
PYTHONPATH=. python -m pytest tests/ -v

# Run individual experiments
PYTHONPATH=. python exp/exp1_gaussian_deformation.py
PYTHONPATH=. python exp/exp2_bachelier_slice.py
PYTHONPATH=. python exp/exp3_black_verification.py
PYTHONPATH=. python exp/exp4_surface_localvol.py
```

All outputs (PNG plots, CSV tables, JSON summaries) are written to `results/`.

---

## Key Mathematical Objects

| Symbol | Definition |
|--------|-----------|
| φ(z) | Standard normal PDF |
| Φ(z) | Standard normal CDF |
| R(z) | Mills ratio = Φ(−z)/φ(z) |
| η(z) | CDF deformation = (h − Φ)/φ |
| m(z) | Density deformation = 1 + η′ − z η |
| q(y) | Reciprocal normal-vol = 1/s(y) (Bachelier) |
| Lq | Butterfly operator = q″ + y q′ − q (Bachelier) |
| a(k), b(k) | Fukasawa coordinates (Black) |
| σ_loc² | Local variance (Dupire) |

---

## Dependencies

- Python ≥ 3.10
- `numpy`, `scipy`, `matplotlib`, `pandas`

No specialized quant library (QuantLib, py_vollib, vectorbt, etc.) is required.
All formulas are implemented from first principles following the paper's methodology.

---

## Test Suite

```
100 passed in 0.67s
```

Tests cover: edge cases (constant vol, zero-density families), mathematical properties
(mass normalization, sign equivalence, Wronskian identity), regression against analytic
closed forms, and robustness across grid resolutions.
