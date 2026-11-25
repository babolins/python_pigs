/* pigs physics plugin ABI: how the C++ engine calls potentials and trial wavefunctions.
 *
 * A plugin is a table of plain C function pointers plus an opaque context. The engine calls
 * them once per bead (never per pair). Implementations: Numba cfuncs built from @njit terms
 * (pigs._plugins), and C++ terms compiled into pigs._core or at run time (phase B4).
 *
 * Arrays are row-major float64: slice positions x (n, d), orientations u (n, w) with w in
 * {0, 3}, species int64 (n,). `work` is caller scratch of at least PIGS_WORK_SIZE doubles.
 * No exceptions and no Python calls cross this boundary; a non-finite result signals an
 * invalid configuration (the proposal is rejected).
 */
#ifndef PIGS_ABI_H
#define PIGS_ABI_H

#include <stdint.h>

#include "version.h"

#define PIGS_WORK_SIZE 16

#ifdef __cplusplus
extern "C" {
#endif

/* Energy of particle p placed at (xp, up) among the other particles of the slice. If the
 * term has pair interactions (has_pair), WRITES pair_out[j] for every j != p (its pair
 * contributions); otherwise leaves pair_out untouched. */
typedef double (*pigs_particle_energy_fn)(void* ctx, const double* x, const double* u,
                                          const int64_t* species, int64_t n, int64_t d,
                                          int64_t w, int64_t p, const double* xp,
                                          const double* up, double* pair_out, double* work);

/* Total energy of the slice (each pair once); WRITES e_out[p] = one-body energy of p plus all
 * of p's pair terms. */
typedef double (*pigs_slice_energy_fn)(void* ctx, const double* x, const double* u,
                                       const int64_t* species, int64_t n, int64_t d, int64_t w,
                                       double* e_out, double* work);

/* ln Psi(new) - ln Psi(old) when particle p of an end slice moves to (xp, up). */
typedef double (*pigs_log_ratio_fn)(void* ctx, const double* x_end, const double* u_end,
                                    const int64_t* species, int64_t n, int64_t d, int64_t w,
                                    int64_t p, const double* xp, const double* up, double* work);

/* sum_i (-lam_i nabla_i^2 + B_i L_i^2) Psi / Psi at an end slice. */
typedef double (*pigs_kinetic_local_fn)(void* ctx, const double* x_end, const double* u_end,
                                        const int64_t* species, int64_t n, int64_t d, int64_t w,
                                        const double* lam, const double* B);

typedef struct {
    int32_t abi_version; /* PIGS_ABI_VERSION of the plugin */
    int32_t has_pair;    /* particle_energy writes pair_out */
    int32_t pairwise;    /* 0 for many-body terms: only the "none" cache strategy applies */
    void* ctx;
    pigs_particle_energy_fn particle_energy;
    pigs_slice_energy_fn slice_energy;
} PigsEnergyTerm;

typedef struct {
    int32_t abi_version;
    void* ctx;
    pigs_log_ratio_fn log_ratio;
    pigs_kinetic_local_fn kinetic_local;
} PigsTrialTerm;

#ifdef __cplusplus
}
#endif

#endif /* PIGS_ABI_H */
