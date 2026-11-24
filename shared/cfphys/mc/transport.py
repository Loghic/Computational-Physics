"""Monte Carlo particle transport: random walks and single-scattering electron transport."""

from __future__ import annotations

import numpy as np

AVOGADRO = 6.023e23

# (atomic number Z, atomic weight A [g/mol], density [g/cm^3], mean ionisation potential J [keV])
MATERIALS = {
    "Al": (13, 26.98, 2.70, 0.166),
    "Cu": (29, 63.546, 8.92, 0.322),
    "Ag": (47, 107.868, 10.49, 0.487),
    "Au": (79, 196.967, 19.30, 0.790),
    "U": (92, 238.029, 19.05, 0.890),
}


def random_walk(n_walkers: int, n_steps: int, step_length: float = 1.0,
                rng: np.random.Generator | None = None, dim: int = 3) -> np.ndarray:
    """Isotropic fixed-length random walk - the "drunken walk".

    Returns positions with shape (n_walkers, n_steps + 1, dim). Directions are uniform on
    the sphere, which in 3D means cos(theta) uniform on [-1, 1], NOT theta uniform.
    """
    rng = np.random.default_rng() if rng is None else rng
    directions = rng.normal(size=(n_walkers, n_steps, dim))
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    steps = step_length * directions
    out = np.zeros((n_walkers, n_steps + 1, dim))
    out[:, 1:] = np.cumsum(steps, axis=1)
    return out


def screening_parameter(z: int, energy_kev: float):
    """Screening parameter alpha for the screened Rutherford cross section."""
    return 3.4e-3 * z ** 0.67 / energy_kev


def rutherford_cross_section(z: int, energy_kev: float):
    """Screened Rutherford elastic cross section in cm^2, with a relativistic correction."""
    alpha = screening_parameter(z, energy_kev)
    return (5.21e-21 * (z / energy_kev) ** 2 * 4.0 * np.pi / (alpha * (1.0 + alpha))
            * ((energy_kev + 511.0) / (energy_kev + 1024.0)) ** 2)


def mean_free_path(material: str, energy_kev: float) -> float:
    """Elastic mean free path in cm: lambda = A / (N_A rho sigma)."""
    z, a, rho, _ = MATERIALS[material]
    return a / (AVOGADRO * rho * rutherford_cross_section(z, energy_kev))


def stopping_power(material: str, energy_kev: float) -> float:
    """Bethe stopping power in the Joy-Luo form, keV/cm (positive = energy lost)."""
    z, a, rho, j = MATERIALS[material]
    return 78500.0 * z / (a * energy_kev) * np.log(1.166 * (energy_kev + 0.85 * j) / j) * rho


def simulate_electrons(material: str, energy_kev: float, n_electrons: int,
                       e_cut_kev: float = 0.5, rng: np.random.Generator | None = None,
                       max_steps: int = 20000):
    """Single-scattering electron transport into a semi-infinite target at z >= 0.

    Electrons enter at the origin travelling along +z. Each step samples an exponential
    free path, deflects by a screened-Rutherford angle, and loses energy continuously.
    An electron that returns through z < 0 is backscattered.

    Returns a dict with the backscatter coefficient, the depth-dose profile, the final
    depths, and one example trajectory.

    ponytail: one electron at a time in a Python loop, which is what makes the algorithm
    legible. Production codes (PENELOPE, Geant4) vectorise and use condensed history.
    """
    rng = np.random.default_rng() if rng is None else rng
    z_num, a, rho, j = MATERIALS[material]

    n_bins = 200
    max_depth_cm = 0.0
    backscattered = 0
    depths = np.zeros(n_bins)
    dose = np.zeros(n_bins)
    final_depth = []
    example = None

    # estimate a plotting range from the continuous-slowing-down range
    e_grid = np.linspace(e_cut_kev, energy_kev, 400)
    csda_range = float(np.trapezoid(1.0 / stopping_power(material, e_grid), e_grid))
    bin_width = 1.2 * csda_range / n_bins

    for electron in range(n_electrons):
        pos = np.zeros(3)
        direction = np.array([0.0, 0.0, 1.0])
        energy = energy_kev
        track = [pos.copy()]

        for _ in range(max_steps):
            alpha = screening_parameter(z_num, energy)
            sigma = rutherford_cross_section(z_num, energy)
            lam = a / (AVOGADRO * rho * sigma)
            step = -lam * np.log(rng.random())

            new_pos = pos + step * direction
            de = stopping_power(material, energy) * step        # keV lost over this step

            # deposit into the depth bin of the step midpoint
            mid_z = 0.5 * (pos[2] + new_pos[2])
            if mid_z >= 0.0:
                b = int(mid_z / bin_width)
                if b < n_bins:
                    dose[b] += min(de, energy)

            pos = new_pos
            energy -= de

            if pos[2] < 0.0:                   # left through the entrance surface
                backscattered += 1
                break
            if energy <= e_cut_kev:
                final_depth.append(pos[2])
                break

            # new direction: polar angle from the screened Rutherford distribution
            r = rng.random()
            cos_theta = 1.0 - 2.0 * alpha * r / (1.0 + alpha - r)
            sin_theta = np.sqrt(max(0.0, 1.0 - cos_theta ** 2))
            phi = 2.0 * np.pi * rng.random()

            # rotate the scattering angles into the lab frame about `direction`
            dz = direction[2]
            if abs(dz) > 0.99999:
                perp = np.array([1.0, 0.0, 0.0])
            else:
                perp = np.cross(direction, [0.0, 0.0, 1.0])
                perp /= np.linalg.norm(perp)
            perp2 = np.cross(direction, perp)
            direction = (cos_theta * direction
                         + sin_theta * np.cos(phi) * perp
                         + sin_theta * np.sin(phi) * perp2)
            direction /= np.linalg.norm(direction)
            track.append(pos.copy())
            max_depth_cm = max(max_depth_cm, pos[2])

        if example is None and electron == 0:
            example = np.array(track)

    edges = (np.arange(n_bins) + 0.5) * bin_width
    return {
        "backscatter": backscattered / n_electrons,
        "depth_cm": edges,
        "dose_kev": dose / n_electrons,
        "final_depth": np.array(final_depth),
        "csda_range_cm": csda_range,
        "example_track": example,
        "bin_width": bin_width,
    }


def russian_roulette(weights: np.ndarray, threshold: float, survival: float,
                     rng: np.random.Generator):
    """Kill low-weight particles fairly: survivors get their weight boosted by 1/survival.

    Unbiased because the expected weight is preserved: a particle of weight w either dies
    (probability 1 - survival) or survives with weight w / survival.
    """
    weights = np.asarray(weights, dtype=float).copy()
    low = weights < threshold
    killed = low & (rng.random(weights.shape) > survival)
    weights[low & ~killed] /= survival
    weights[killed] = 0.0
    return weights
