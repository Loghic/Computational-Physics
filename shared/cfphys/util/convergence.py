import numpy as np


def refine(coarsest: float, levels: int, factor: float = 2.0) -> np.ndarray:
    """Step sizes for a refinement study: coarsest, coarsest/factor, ..."""
    return coarsest / factor ** np.arange(levels)


def observed_order(h, err) -> float:
    """Least-squares slope of log(err) against log(h) — the measured order of accuracy.

    Only meaningful while the errors sit in the asymptotic range: once they reach
    round-off the slope flattens and this number stops meaning anything.
    """
    h = np.asarray(h, dtype=float)
    err = np.asarray(err, dtype=float)
    if np.any(err <= 0):
        raise ValueError("errors must be positive to fit a log-log slope")
    slope, _ = np.polyfit(np.log(h), np.log(err), 1)
    return float(slope)
