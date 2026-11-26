/* pigs physics plugin ABI: how the C++ engine calls potentials and trial wavefunctions.
 *
 * A plugin is a table of plain C function pointers plus an opaque context. The engine calls
 * them once per bead (never per pair). Implementations: Numba cfuncs built from @njit terms
 * (pigs._plugins), C++ terms precompiled into pigs._core (the built-ins), and C++ terms compiled
 * at run time (modules exporting the symbols at the end of this file).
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

/* sum_i (-lam_i nabla_i^2 + B_i L_i^2) Psi / Psi at an end slice. Only for terms that cannot
 * be combined with others (CustomTrial); composable terms provide derivs instead. */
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

/* Derivatives of F = ln Psi at an end slice, ADDED into the caller's arrays: grad_x (n, d),
 * grad_u (n, w) (tangential), lap_x (n,), lap_u (n,) (Laplace-Beltrami on the sphere). The
 * engine sums them over the terms of a product and assembles
 *   kinetic_local = sum_i [ -lam_i (lap_x_i + |grad_x_i|^2) - B_i (lap_u_i + |grad_u_i|^2) ],
 * skipping the translational (rotational) part of particles with lam_i == 0 (B_i == 0). */
typedef void (*pigs_trial_derivs_fn)(void* ctx, const double* x_end, const double* u_end,
                                     const int64_t* species, int64_t n, int64_t d, int64_t w,
                                     double* grad_x, double* grad_u, double* lap_x,
                                     double* lap_u);

/* Exactly one of derivs (composable: a TrialWavefunction term or product) and kinetic_local (a
 * CustomTrial, which is the only trial term of a simulation) is non-null. */
typedef struct {
    int32_t abi_version;
    void* ctx;
    pigs_log_ratio_fn log_ratio;
    pigs_trial_derivs_fn derivs;
    pigs_kinetic_local_fn kinetic_local;
} PigsTrialTerm;

/* ---- C++ terms: parameters and runtime-compiled modules -------------------------------
 *
 * A C++ term is a struct whose fields are its parameters: each a float64 scalar or a
 * float64 array of runtime shape (pigs::Array). Their values are read through these pointers
 * on every call, so changing them from Python needs no recompilation. */

typedef struct {
    const char* name;
    int32_t ndim; /* 0: scalar; k >= 1: array with k dimensions (pigs::ArrayN<k>); -1: array of
                   * any number of dimensions (pigs::Array) */
} PigsField;

enum { PIGS_POTENTIAL_TERM = 0, PIGS_CUSTOM_POTENTIAL = 1, PIGS_TRIAL_TERM = 2 };

typedef struct {
    const char* name; /* the struct's name */
    int32_t kind;     /* PIGS_POTENTIAL_TERM, PIGS_CUSTOM_POTENTIAL or PIGS_TRIAL_TERM */
    int32_t has_one_body, has_pair, pairwise;
    int32_t n_fields;
    const PigsField* fields;
} PigsTermInfo;

/* Live parameter values of one term, one entry per field in declaration order. */
typedef struct {
    const double* const* data;  /* data[k]: the field's buffer */
    const int64_t* const* shape; /* shape[k]: its shape (fields[k].ndim entries; unused if 0) */
} PigsTermParams;

/* What a module needs to build its plugin. The spatial dimension and the kind of boundary
 * (open / periodic in some dimension) are compiled into the module; box lengths are not. */
typedef struct {
    int32_t abi_version;
    int32_t ndim;
    const double* box;           /* (ndim,) box lengths; +inf in open dimensions */
    int32_t n_terms;
    const PigsTermParams* params; /* (n_terms,) */
    const double* cutoffs;       /* (n_terms,) pair cutoff of each term; +inf for none */
} PigsSetup;

/* Symbols exported (extern "C") by a runtime-compiled module; pigs/plugin.h generates them. All
 * terms of a module are of one family (energy or trial) and are summed (energy) or multiplied
 * (trial) into ONE plugin; the make functions return 0 on success, or nonzero after writing a
 * message to err (at most err_size bytes, NUL-terminated). The plugin's ctx is owned by the
 * module and released with pigs_free_ctx.
 *
 *   int32_t pigs_module_abi_version(void);
 *   int32_t pigs_module_terms(const PigsTermInfo** terms);   returns the number of terms
 *   int32_t pigs_make_energy(const PigsSetup*, PigsEnergyTerm* out, char* err, int64_t err_size);
 *   int32_t pigs_make_trial(const PigsSetup*, PigsTrialTerm* out, char* err, int64_t err_size);
 *   void pigs_free_ctx(void* ctx);
 */

#ifdef __cplusplus
}
#endif

#endif /* PIGS_ABI_H */
