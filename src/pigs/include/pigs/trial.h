// C++ trial-wavefunction terms (a factor of Psi; ln Psi is the sum over the terms). Scalar
// terms only: trials are evaluated at the end slices. Fields as in pigs/potential.h.
//
//   struct Gaussian {
//       double alpha;
//       double one_body(const pigs::Bead& b) const;   // ln phi
//       pigs::Laplacians one_body_derivs(const pigs::Bead& b, double* grad_x,
//                                        double* grad_u) const;
//       double pair(const pigs::Pair<double>&) const;  // ln phi_ij, symmetric
//       pigs::PairLaplacians pair_derivs(const pigs::Pair<double>&, double* grad_dr,
//                                        double* grad_ui, double* grad_uj) const;
//   };
//   PIGS_TRIAL(Gaussian, alpha)
//
// The derivative functions ADD the gradient of ln phi into the arrays (grad_x: d components
// for the position, grad_u: 3 for the tangential orientation gradient; for pairs grad_dr is
// the gradient with respect to dr = x_i - x_j, so x_i gets +grad_dr and x_j gets -grad_dr) and
// return the Laplacians: the Euclidean one in x and the Laplace-Beltrami one on the sphere in u.
// Pair terms see the minimum-image dr; Pair::r2 is |dr|^2.
#pragma once

#include "potential.h"

namespace pigs {

struct Laplacians {
    double lap_x, lap_u;
};
// Laplacians of ln phi_ij with respect to x_i (and x_j: the same), u_i and u_j.
struct PairLaplacians {
    double lap_dr, lap_ui, lap_uj;
};

template <class T>
concept HasOneBodyDerivs = HasOneBody<T> && requires(const T& t, const Bead& b, double* g) {
    { t.one_body_derivs(b, g, g) } -> std::convertible_to<Laplacians>;
};
template <class T>
concept HasPairDerivs = HasScalarPair<T> && requires(const T& t, const Pair<double>& q, double* g) {
    { t.pair_derivs(q, g, g, g) } -> std::convertible_to<PairLaplacians>;
};

}  // namespace pigs

#define PIGS_TRIAL(Name, ...) PIGS_TERM_(PIGS_TRIAL_TERM, Name, __VA_ARGS__)
