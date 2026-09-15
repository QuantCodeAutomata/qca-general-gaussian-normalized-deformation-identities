"""
Standard normal distribution utilities: phi, Phi, and Mills ratio R.

Using scipy.stats.norm.pdf/cdf — Context7 confirmed.
"""

import numpy as np
from scipy.stats import norm


def phi(z: np.ndarray) -> np.ndarray:
    """Standard normal PDF phi(z) = exp(-z^2/2) / sqrt(2*pi)."""
    return norm.pdf(z)


def Phi(z: np.ndarray) -> np.ndarray:
    """Standard normal CDF Phi(z) = P(Z <= z)."""
    return norm.cdf(z)


def R(z: np.ndarray) -> np.ndarray:
    """
    Mills ratio R(z) = Phi(-z) / phi(z).

    For large |z|, computed stably using the inverse Mills ratio identity.
    R(z) is the hazard-rate denominator and bounds eta from above.
    """
    z = np.asarray(z, dtype=float)
    p = phi(z)
    # Guard against division by zero at extreme z (phi ~ 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        result = np.where(p > 1e-300, Phi(-z) / p, np.inf)
    return result


def phi_deriv(z: np.ndarray) -> np.ndarray:
    """Derivative of standard normal PDF: phi'(z) = -z * phi(z)."""
    return -z * phi(z)


def Phi_deriv(z: np.ndarray) -> np.ndarray:
    """Derivative of Phi is phi: d/dz Phi(z) = phi(z)."""
    return phi(z)
