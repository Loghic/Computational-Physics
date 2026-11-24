// Lennard-Jones molecular dynamics in reduced units (epsilon = sigma = m = 1).
//
// The same algorithm as cfphys/md/{lj,verlet}.py, so the two can be compared directly:
// identical initial conditions produce identical trajectories.
//
//   ./lj_md <n_side> <steps>        run and report energy
//   ./lj_md <n_side> <steps> bench  also report time per force evaluation

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <string>
#include <vector>

namespace {

constexpr double kCutoff = 2.5;
constexpr int kDim = 3;

struct System {
    int n = 0;
    double box = 0.0;
    std::vector<double> pos;  // n * kDim, flat
    std::vector<double> vel;
    std::vector<double> force;
};

// Simple cubic lattice at the given number density, then a deterministic displacement.
// Deterministic matters: Python must be able to reproduce it exactly for the comparison.
System make_system(int n_side, double density) {
    System s;
    s.n = n_side * n_side * n_side;
    s.box = std::cbrt(static_cast<double>(s.n) / density);
    s.pos.assign(s.n * kDim, 0.0);
    s.vel.assign(s.n * kDim, 0.0);
    s.force.assign(s.n * kDim, 0.0);

    const double spacing = s.box / n_side;
    int i = 0;
    for (int ix = 0; ix < n_side; ++ix)
        for (int iy = 0; iy < n_side; ++iy)
            for (int iz = 0; iz < n_side; ++iz, ++i) {
                s.pos[i * kDim + 0] = (ix + 0.5) * spacing;
                s.pos[i * kDim + 1] = (iy + 0.5) * spacing;
                s.pos[i * kDim + 2] = (iz + 0.5) * spacing;
            }

    // A perfect lattice has zero net force on every particle by symmetry, so nothing
    // would ever move. Break it reproducibly.
    for (int p = 0; p < s.n; ++p)
        for (int d = 0; d < kDim; ++d)
            s.pos[p * kDim + d] += 0.05 * std::sin(3.0 * p + d);

    return s;
}

// All-pairs force evaluation. This loop is the whole cost of the program and the
// target for the profiler in notebook 04.
double compute_forces(System& s) {
    const double rc2 = kCutoff * kCutoff;
    const double c6 = std::pow(kCutoff, -6.0);
    const double u_shift = 4.0 * c6 * (c6 - 1.0);

    std::fill(s.force.begin(), s.force.end(), 0.0);
    double potential = 0.0;

    for (int i = 0; i < s.n; ++i) {
        for (int j = i + 1; j < s.n; ++j) {
            double dr[kDim];
            double r2 = 0.0;
            for (int d = 0; d < kDim; ++d) {
                double x = s.pos[i * kDim + d] - s.pos[j * kDim + d];
                x -= s.box * std::nearbyint(x / s.box);  // minimum image
                dr[d] = x;
                r2 += x * x;
            }
            if (r2 >= rc2 || r2 == 0.0) continue;

            const double inv2 = 1.0 / r2;
            const double inv6 = inv2 * inv2 * inv2;
            const double coef = 24.0 * inv2 * inv6 * (2.0 * inv6 - 1.0);

            for (int d = 0; d < kDim; ++d) {
                s.force[i * kDim + d] += coef * dr[d];
                s.force[j * kDim + d] -= coef * dr[d];  // Newton's third law: one pair, two updates
            }
            potential += 4.0 * inv6 * (inv6 - 1.0) - u_shift;
        }
    }
    return potential;
}

double kinetic_energy(const System& s) {
    double k = 0.0;
    for (double v : s.vel) k += v * v;
    return 0.5 * k;
}

void velocity_verlet(System& s, double dt, double& potential) {
    const int total = s.n * kDim;
    for (int k = 0; k < total; ++k) {
        s.vel[k] += 0.5 * dt * s.force[k];
        s.pos[k] += dt * s.vel[k];
    }
    potential = compute_forces(s);
    for (int k = 0; k < total; ++k) s.vel[k] += 0.5 * dt * s.force[k];
}

}  // namespace

int main(int argc, char** argv) {
    const int n_side = (argc > 1) ? std::atoi(argv[1]) : 6;
    const int steps = (argc > 2) ? std::atoi(argv[2]) : 1000;
    const bool bench = (argc > 3) && std::string(argv[3]) == "bench";
    const double density = 0.8, dt = 0.004;

    System s = make_system(n_side, density);
    double potential = compute_forces(s);
    const double e0 = kinetic_energy(s) + potential;

    const auto t0 = std::chrono::steady_clock::now();
    for (int step = 0; step < steps; ++step) velocity_verlet(s, dt, potential);
    const auto t1 = std::chrono::steady_clock::now();

    const double e1 = kinetic_energy(s) + potential;
    const double seconds = std::chrono::duration<double>(t1 - t0).count();

    std::printf("n_particles   %d\n", s.n);
    std::printf("box           %.12f\n", s.box);
    std::printf("steps         %d\n", steps);
    std::printf("energy_start  %.12f\n", e0);
    std::printf("energy_final  %.12f\n", e1);
    std::printf("drift_rel     %.6e\n", std::abs(e1 - e0) / std::abs(e0));
    if (bench) {
        std::printf("seconds_total %.6f\n", seconds);
        std::printf("seconds_force %.9f\n", seconds / steps);
    }
    return 0;
}
