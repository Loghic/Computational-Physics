"""The radial distribution function g(r)."""

from __future__ import annotations

import numpy as np

from .lj import minimum_image


def pair_distances(pos: np.ndarray, box: float) -> np.ndarray:
    """All unique pair separations under the minimum image convention."""
    dr = minimum_image(pos[:, None, :] - pos[None, :, :], box)
    r = np.sqrt(np.einsum("ijk,ijk->ij", dr, dr))
    iu = np.triu_indices(len(pos), k=1)        # each pair once
    return r[iu]


def radial_distribution(frames, box: float, n_bins: int = 200):
    """g(r) accumulated over a sequence of configurations.

    Returns (r_centres, g). Only distances below box/2 are meaningful under the minimum
    image convention, so that is the range.

    Normalisation follows Frenkel & Smit §4.4: divide the pair histogram by the number
    of pairs an ideal gas of the same density would put in each spherical shell,
    0.5 * N * rho * V_shell. g -> 1 at large r by construction when the normalisation
    is right, which makes it a built-in check.
    """
    frames = list(frames)
    n_part = len(frames[0])
    r_max = 0.5 * box
    edges = np.linspace(0.0, r_max, n_bins + 1)

    counts = np.zeros(n_bins)
    for pos in frames:
        r = pair_distances(pos, box)
        counts += np.histogram(r[r < r_max], bins=edges)[0]

    rho = n_part / box ** 3
    shell_volume = 4.0 / 3.0 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    ideal = 0.5 * n_part * rho * shell_volume * len(frames)
    centres = 0.5 * (edges[1:] + edges[:-1])
    return centres, counts / ideal


def coordination_number(r, g, box_density: float, r_cut: float) -> float:
    """Number of neighbours within r_cut: the integral 4 pi rho int r^2 g(r) dr."""
    mask = r <= r_cut
    return float(4.0 * np.pi * box_density * np.trapezoid(g[mask] * r[mask] ** 2, r[mask]))
