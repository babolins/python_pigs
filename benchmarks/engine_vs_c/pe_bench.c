/* Time the energy plugin call alone: PigsEnergyTerm.particle_energy of every plugin in a list,
 * for particle p of a slice placed at its own position (as an old-energy lookup would), cycling
 * over the slices and particles of a path x (M, N, d).  No Python per call.  Returns the sum so
 * the calls are not optimised away. */
#include <stdint.h>
#include <stdlib.h>

#include "pigs/abi.h"

double bench_pe(int n_terms, const uint64_t *addresses, const double *x, const int64_t *species,
                int64_t M, int64_t N, int64_t d, int64_t n_calls) {
    double work[PIGS_WORK_SIZE], u[1] = {0.0}, total = 0.0;
    double *pair_out = malloc(sizeof(double) * N);
    for (int64_t i = 0; i < n_calls; i++) {
        int64_t s = (i * 7) % M, p = (i * 13) % N;
        const double *xs = x + s * N * d;
        for (int t = 0; t < n_terms; t++) {
            const PigsEnergyTerm *term = (const PigsEnergyTerm *)(uintptr_t)addresses[t];
            total += term->particle_energy(term->ctx, xs, u, species, N, d, 0, p, xs + p * d, u,
                                           pair_out, work);
        }
    }
    free(pair_out);
    return total;
}
