// A deliberately broken Lennard-Jones MD step, for notebook 04.
//
// Two planted bugs, both of the kind that does NOT crash reliably:
//
//   BUG 1  off-by-one heap write in accumulate_forces  (<= n instead of < n)
//   BUG 2  the force array is never freed               (new[] with no delete[])
//
// Built without sanitizers it usually prints plausible numbers and exits 0. That is the
// point: run it under AddressSanitizer and `leaks` and watch both appear instantly.
//
//   ./md_buggy          plausible output, silent corruption
//   ./md_buggy_asan     AddressSanitizer reports the heap overflow
//   leaks --atExit -- ./md_buggy    reports the leaked block

#include <cmath>
#include <cstdio>

namespace {

constexpr int kDim = 3;

// BUG 1 lives here. The loop bound is `<= n`, so the last iteration writes one element
// past the end of every row of `force`. On the heap that silently corrupts whatever
// allocation happens to sit next door.
void accumulate_forces(const double* pos, double* force, int n, double box) {
    for (int i = 0; i <= n; ++i) {            // <-- should be i < n
        for (int d = 0; d < kDim; ++d) force[i * kDim + d] = 0.0;
    }

    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            double r2 = 0.0, dr[kDim];
            for (int d = 0; d < kDim; ++d) {
                double x = pos[i * kDim + d] - pos[j * kDim + d];
                x -= box * std::nearbyint(x / box);
                dr[d] = x;
                r2 += x * x;
            }
            if (r2 >= 6.25 || r2 == 0.0) continue;
            const double inv2 = 1.0 / r2;
            const double inv6 = inv2 * inv2 * inv2;
            const double coef = 24.0 * inv2 * inv6 * (2.0 * inv6 - 1.0);
            for (int d = 0; d < kDim; ++d) {
                force[i * kDim + d] += coef * dr[d];
                force[j * kDim + d] -= coef * dr[d];
            }
        }
    }
}

}  // namespace

int main() {
    const int n_side = 5;
    const int n = n_side * n_side * n_side;
    const double density = 0.8;
    const double box = std::cbrt(static_cast<double>(n) / density);
    const double spacing = box / n_side;

    double* pos = new double[n * kDim];
    double* force = new double[n * kDim];     // BUG 2: never deleted

    int p = 0;
    for (int ix = 0; ix < n_side; ++ix)
        for (int iy = 0; iy < n_side; ++iy)
            for (int iz = 0; iz < n_side; ++iz, ++p) {
                pos[p * kDim + 0] = (ix + 0.5) * spacing;
                pos[p * kDim + 1] = (iy + 0.5) * spacing;
                pos[p * kDim + 2] = (iz + 0.5) * spacing;
            }
    for (int i = 0; i < n; ++i)
        for (int d = 0; d < kDim; ++d) pos[i * kDim + d] += 0.05 * std::sin(3.0 * i + d);

    accumulate_forces(pos, force, n, box);

    double net[kDim] = {0.0, 0.0, 0.0};
    for (int i = 0; i < n; ++i)
        for (int d = 0; d < kDim; ++d) net[d] += force[i * kDim + d];

    std::printf("n_particles  %d\n", n);
    std::printf("net_force    %.3e %.3e %.3e   (Newton's third law says ~0)\n",
                net[0], net[1], net[2]);
    std::printf("force[0]     %.6f %.6f %.6f\n", force[0], force[1], force[2]);
    std::printf("exit         0   (looks fine, doesn't it)\n");

    delete[] pos;
    // delete[] force;   <-- BUG 2
    return 0;
}
