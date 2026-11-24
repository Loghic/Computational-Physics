"""Velocity Verlet integration."""

from __future__ import annotations

from typing import Callable

import numpy as np


def kinetic_energy(vel: np.ndarray) -> float:
    """Total kinetic energy, unit masses."""
    return 0.5 * float(np.einsum("ij,ij->", vel, vel))


def velocity_verlet(pos, vel, forces, dt, force_fn):
    """Advance one step. force_fn(pos) -> (forces, potential energy).

    Half-kick, drift, recompute forces, half-kick. Symplectic: the energy error
    oscillates about a constant instead of growing without bound.
    """
    vel_half = vel + 0.5 * dt * forces
    pos = pos + dt * vel_half
    forces, potential = force_fn(pos)
    vel = vel_half + 0.5 * dt * forces
    return pos, vel, forces, potential


def run(pos, vel, dt, steps, force_fn, sample_every=1, callback=None, thermostat=None):
    """Integrate `steps` steps, recording energies every `sample_every` steps.

    Returns (pos, vel, history) where history has keys 'step', 'kinetic',
    'potential', 'total'.

    `callback(step, pos, vel)` runs at each sample - use it to collect frames.
    `thermostat(vel, dt)` runs after each step and returns the new velocities.
    """
    forces, potential = force_fn(pos)
    rows = []
    for step in range(steps + 1):
        if step % sample_every == 0:
            k = kinetic_energy(vel)
            rows.append((step, k, potential, k + potential))
            if callback is not None:
                callback(step, pos, vel)
        if step < steps:
            pos, vel, forces, potential = velocity_verlet(pos, vel, forces, dt, force_fn)
            if thermostat is not None:
                vel = thermostat(vel, dt)
    data = np.array(rows)
    history = {
        "step": data[:, 0], "kinetic": data[:, 1],
        "potential": data[:, 2], "total": data[:, 3],
    }
    return pos, vel, history
