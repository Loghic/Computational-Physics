"""1D electrostatic Particle-in-Cell.

Normalised units: electron charge -1, mass 1, permittivity 1, so the plasma frequency of
a background of density n0 is omega_p = sqrt(n0) = 1 when n0 = 1.

Follows the convention of the course reference (refs/2025/Priklady/PIC/pic.py):
    laplacian(phi) = n - n0,   E = -grad(phi),   a = -E
"""

from __future__ import annotations

import numpy as np


def deposit_cic(pos: np.ndarray, n_cells: int, box: float, n0: float = 1.0) -> np.ndarray:
    """Cloud-in-cell charge deposition: each particle splits between its two nearest nodes.

    This is the "particle shape" - CIC is a top-hat of one cell width, giving a linear
    weighting. A nearest-grid-point scheme (shape = delta function) is cheaper and much
    noisier; higher-order shapes are smoother and more expensive.
    """
    dx = box / n_cells
    j = np.floor(pos / dx).astype(int)
    w_right = (pos - j * dx) / dx
    j = np.mod(j, n_cells)
    jp1 = np.mod(j + 1, n_cells)
    n = np.bincount(j, weights=1.0 - w_right, minlength=n_cells)
    n += np.bincount(jp1, weights=w_right, minlength=n_cells)
    return n * n0 * box / len(pos) / dx


def solve_poisson_1d(rho: np.ndarray, box: float) -> tuple[np.ndarray, np.ndarray]:
    """Solve laplacian(phi) = rho on a periodic 1D grid by FFT. Returns (phi, E).

    Spectral differentiation is exact for a periodic grid and O(n log n), so the field
    solve is never the bottleneck - the particle loop is.
    """
    n_cells = rho.size
    k = 2.0 * np.pi * np.fft.fftfreq(n_cells, d=box / n_cells)
    rho_k = np.fft.fft(rho - rho.mean())            # drop k = 0: no net charge allowed
    k2 = k ** 2
    k2[0] = 1.0
    phi_k = -rho_k / k2
    phi_k[0] = 0.0
    phi = np.real(np.fft.ifft(phi_k))
    e_field = np.real(np.fft.ifft(-1j * k * phi_k))
    return phi, e_field


def interpolate_cic(grid: np.ndarray, pos: np.ndarray, box: float) -> np.ndarray:
    """Interpolate a grid quantity to particle positions, same weights as the deposit.

    Using the SAME shape for deposition and interpolation is not optional: it is what
    makes the scheme free of self-forces. Mismatched shapes give every particle a
    spurious force from its own charge.
    """
    n_cells = grid.size
    dx = box / n_cells
    j = np.floor(pos / dx).astype(int)
    w_right = (pos - j * dx) / dx
    j = np.mod(j, n_cells)
    jp1 = np.mod(j + 1, n_cells)
    return (1.0 - w_right) * grid[j] + w_right * grid[jp1]


def field_energy(e_field: np.ndarray, box: float) -> float:
    """Electrostatic field energy, 0.5 * integral E^2 dx."""
    return 0.5 * float(np.sum(e_field ** 2)) * box / e_field.size


def two_stream_init(n_particles: int, box: float, v_beam: float = 3.0,
                    v_thermal: float = 0.0, perturbation: float = 1e-3,
                    mode: int = 1, rng: np.random.Generator | None = None):
    """Two counter-streaming electron beams with a small sinusoidal velocity perturbation."""
    rng = np.random.default_rng() if rng is None else rng
    pos = np.linspace(0.0, box, n_particles, endpoint=False)
    vel = np.where(np.arange(n_particles) % 2 == 0, v_beam, -v_beam).astype(float)
    if v_thermal > 0.0:
        vel += rng.normal(0.0, v_thermal, n_particles)
    vel += perturbation * np.sin(2.0 * np.pi * mode * pos / box)
    return pos, vel


def pic_run(pos, vel, box, n_cells, dt, steps, n0=1.0, sample_every=1):
    """Leapfrog PIC: deposit, solve, interpolate, push - repeat.

    Returns (pos, vel, history) with 'step', 'field_energy', 'kinetic_energy'.
    """
    pos = pos.copy()
    vel = vel.copy()
    rows, snapshots = [], []

    rho = deposit_cic(pos, n_cells, box, n0)
    _, e_field = solve_poisson_1d(rho - n0, box)
    acc = -interpolate_cic(e_field, pos, box)        # a = -E for electrons

    for step in range(steps + 1):
        if step % sample_every == 0:
            rows.append((step, field_energy(e_field, box), 0.5 * float(vel @ vel) / len(vel)))
            snapshots.append((pos.copy(), vel.copy()))
        if step < steps:
            vel += 0.5 * dt * acc
            pos = np.mod(pos + dt * vel, box)
            rho = deposit_cic(pos, n_cells, box, n0)
            _, e_field = solve_poisson_1d(rho - n0, box)
            acc = -interpolate_cic(e_field, pos, box)
            vel += 0.5 * dt * acc

    data = np.array(rows)
    return pos, vel, {"step": data[:, 0], "field_energy": data[:, 1],
                      "kinetic_energy": data[:, 2], "snapshots": snapshots}
