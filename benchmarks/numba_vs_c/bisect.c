/* Hand-written reference for the pigs translation Bisection move (L = 3, d = 3, primitive
 * action, ConstantTrial, "particle" energy cache), following the algorithm in the
 * docstring of pigs.moves.bisection.Bisection step by step.  Pair potential
 * eps*exp(-r^2/s^2) with a cutoff (minimum image under PERIODIC), plus a harmonic trap
 * k|x|^2/2 when open.  Build once per boundary: -DPERIODIC=0 or -DPERIODIC=1. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifndef PERIODIC
#define PERIODIC 0
#endif
#ifndef SKIP_LOG1 /* variant: skip log(images) when no image was added */
#define SKIP_LOG1 0
#endif
#ifdef RUNTIME_D /* variant: dimension unknown at compile time, as in the Numba kernels */
#define D (c->d)
#define DMAX 8
#else
#define D 3
#endif
#define LV 3
#define NSEG (1 << LV)

/* ---- RNG: xoshiro256** + Marsaglia polar ---- */
typedef struct { uint64_t s[4]; double spare; int has_spare; } Rng;
static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t next_u64(Rng *r) {
    uint64_t *s = r->s, res = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45);
    return res;
}
static void seed_rng(Rng *r, uint64_t seed) {
    for (int i = 0; i < 4; i++) {
        uint64_t z = (seed += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        r->s[i] = z ^ (z >> 31);
    }
    r->has_spare = 0;
}
static inline double uniform(Rng *r) { return (next_u64(r) >> 11) * 0x1.0p-53; }
static inline double normal(Rng *r) {
    if (r->has_spare) { r->has_spare = 0; return r->spare; }
    double u, v, q;
    do { u = 2 * uniform(r) - 1; v = 2 * uniform(r) - 1; q = u * u + v * v; } while (q >= 1 || q == 0);
    double f = sqrt(-2 * log(q) / q);
    r->spare = v * f; r->has_spare = 1;
    return u * f;
}
static inline int rand_index(Rng *r, int n) { int i = (int)(uniform(r) * n); return i < n - 1 ? i : n - 1; }

/* ---- system ---- */
typedef struct {
    int N, M, d;
    double box, eps, inv_s2, cutoff2, ktrap;
    double sig_bridge[LV + 1], sig_link[LV + 1], link_coef[LV + 1];
    double tau;
    double *x, *e, *v;                  /* (M,N,D), (M,N), (M) : path and "particle" cache */
    double *y, *vnew, *dv, *pair_rows;  /* (M,D), (M), (M), (M,N) : scratch */
    double *pair_tmp;                   /* (N) */
    Rng rng;
} Sys;

static inline double min_image(const Sys *c, double d) {
#if PERIODIC
    return d - c->box * rint(d / c->box);
#else
    (void)c; return d;
#endif
}
static inline void wrap(const Sys *c, double *x) {
#if PERIODIC
    for (int a = 0; a < D; a++) {
        double L = c->box, r = x[a] - L * floor(x[a] / L);
        if (r < 0.0) r += L;
        if (r >= L) r -= L;
        x[a] = r;
    }
#else
    (void)c; (void)x;
#endif
}

static inline double pair_term(const Sys *c, double r2) {
    return r2 > c->cutoff2 ? 0.0 : c->eps * exp(-r2 * c->inv_s2);
}

/* energy of particle p placed at xp among slice xs (N,D); writes pair terms to out[j] */
static inline double particle_energy(const Sys *c, const double *xs, int p, const double *xp, double *out) {
    double e = 0.0;
#if !PERIODIC
    e = 0.5 * c->ktrap * (xp[0] * xp[0] + xp[1] * xp[1] + xp[2] * xp[2]);
#endif
    for (int j = 0; j < c->N; j++) {
        if (j == p) continue;
        double r2 = 0.0;
        for (int a = 0; a < D; a++) { double d = min_image(c, xp[a] - xs[j * D + a]); r2 += d * d; }
        double v = pair_term(c, r2);
        out[j] = v; e += v;
    }
    return e;
}

/* energy.delta for slice s, particle p -> y[s]; fills dv[s], pair_rows[s], vnew[s] */
static inline void new_slice_energy(Sys *c, int s, int p) {
    const double *xs = c->x + (size_t)s * c->N * D;
    double dv = particle_energy(c, xs, p, c->y + s * D, c->pair_rows + (size_t)s * c->N) - c->e[(size_t)s * c->N + p];
    c->dv[s] = dv; c->vnew[s] = c->v[s] + dv;
}
/* energy.commit */
static inline void commit(Sys *c, int s, int p) {
    int N = c->N;
    double *xs = c->x + (size_t)s * N * D, *es = c->e + (size_t)s * N, *pr = c->pair_rows + (size_t)s * N;
    c->v[s] += c->dv[s];
    es[p] += c->dv[s];
    for (int j = 0; j < N; j++) if (j != p) es[j] += pr[j];
    particle_energy(c, xs, p, xs + p * D, c->pair_tmp);   /* old terms */
    for (int j = 0; j < N; j++) if (j != p) es[j] -= c->pair_tmp[j];
    for (int a = 0; a < D; a++) xs[p * D + a] = c->y[s * D + a];
}

/* ---- DOF kernels ---- */
static inline double log_link(const Sys *c, const double *a, const double *b, int k) {
    double s = 0.0;
    for (int i = 0; i < D; i++) { double d = min_image(c, a[i] - b[i]); s += d * d; }
    return -c->link_coef[k] * s;
}
static inline double log_gauss(const Sys *c, double q, double inv) {
    double value = -q * q * inv;
#if PERIODIC
    double aq = fabs(q), images = 1.0, shift = c->box;
    for (;;) {
        double near = shift * (shift - 2.0 * aq) * inv;
        if (near > 40.0) break;
        images += exp(-near) + exp(-shift * (shift + 2.0 * aq) * inv);
        shift += c->box;
    }
#if SKIP_LOG1
    if (images != 1.0)
#endif
    value += log(images);
#else
    (void)c;
#endif
    return value;
}
static inline double log_near(const Sys *c, const double *x, const double *ctr, double sigma) {
    double inv = 0.5 / (sigma * sigma), t = 0.0;
    for (int i = 0; i < D; i++) t += log_gauss(c, min_image(c, x[i] - ctr[i]), inv);
    return t;
}
static inline double log_bridge(const Sys *c, const double *x, const double *a, const double *b, double sigma) {
    double inv = 0.5 / (sigma * sigma), t = 0.0;
    for (int i = 0; i < D; i++) {
        double mid = a[i] - 0.5 * min_image(c, a[i] - b[i]);
        t += log_gauss(c, min_image(c, x[i] - mid), inv);
    }
    return t;
}
static inline void sample_near(Sys *c, const double *old, double sigma, double *out) {
    for (int i = 0; i < D; i++) out[i] = old[i] + sigma * normal(&c->rng);
    wrap(c, out);
}
static inline void sample_bridge(Sys *c, const double *a, const double *b, double sigma, double *out) {
    for (int i = 0; i < D; i++) {
        double mid = a[i] - 0.5 * min_image(c, a[i] - b[i]);
        out[i] = mid + sigma * normal(&c->rng);
    }
    wrap(c, out);
}
/* z holds one particle's path; slice s starts at z + s*st (st = D for y, N*D inside c->x) */
static inline double free_part(const Sys *c, const double *z, size_t st, int s, int h, int k) {
    return log_link(c, z + (s - h) * st, z + s * st, k) + log_link(c, z + s * st, z + (s + h) * st, k)
         - log_link(c, z + (s - h) * st, z + (s + h) * st, k + 1);
}
static inline double delta_coarse(const Sys *c, int s0, int s1, int k) {
    int h = 1 << k, last = c->M - 1;
    double total = 0.0;
    for (int s = s0; s <= s1; s += h) {
        double d = c->vnew[s] - c->v[s];
        if (s == 0 || s == last) d *= 0.5;
        total += d;
    }
    return -(h * c->tau) * total;
}

/* One attempt.  att[l], acc[l] count per level (l = 0..LV). */
static inline void bisection_move(Sys *c, long *att, long *acc) {
    int N = c->N, M = c->M, last = M - 1;
    int p = rand_index(&c->rng, N);
    int s0 = rand_index(&c->rng, M - NSEG), s1 = s0 + NSEG;
    /* old path of particle p, strided by N*D in c->x */
    const double *oldb = c->x + (size_t)p * D;
    const size_t sd = (size_t)N * D;
#define OLD(s) (oldb + (size_t)(s) * sd)
    double *y = c->y;
    memcpy(y + s0 * D, OLD(s0), D * sizeof(double));
    memcpy(y + s1 * D, OLD(s1), D * sizeof(double));
    int ms = s0 == 0, me = s1 == last;
    double prev = 0.0, log_a;
    c->vnew[s0] = c->v[s0]; c->vnew[s1] = c->v[s1];
    if (ms || me) {
        att[0]++;
        double sig0 = c->sig_link[LV];
        if (ms) sample_near(c, OLD(s1), sig0, y);
        if (me) sample_near(c, y + s0 * D, sig0, y + last * D);
        log_a = log_link(c, y + s0 * D, y + s1 * D, LV) - log_link(c, OLD(s0), OLD(s1), LV);
        if (ms) {
            log_a += log_near(c, OLD(0), y + s1 * D, sig0) - log_near(c, y, OLD(s1), sig0);
            new_slice_energy(c, 0, p);
        }
        if (me) {
            log_a += log_near(c, OLD(last), OLD(s0), sig0) - log_near(c, y + last * D, y + s0 * D, sig0);
            new_slice_energy(c, last, p);
        }
        prev = delta_coarse(c, s0, s1, LV);
        log_a += prev;
        if (!(log(uniform(&c->rng)) < log_a)) return;
        acc[0]++;
    }
    for (int level = 1; level <= LV; level++) {
        att[level]++;
        int k = LV - level, h = 1 << k;
        double sig = c->sig_bridge[k];
        log_a = 0.0;
        for (int s = s0 + h; s < s1; s += 2 * h) sample_bridge(c, y + (s - h) * D, y + (s + h) * D, sig, y + s * D);
        for (int s = s0 + h; s < s1; s += 2 * h) {
            log_a += free_part(c, y, D, s, h, k) - free_part(c, oldb, sd, s, h, k);
            log_a += log_bridge(c, OLD(s), OLD((s - h)), OLD((s + h)), sig);
            log_a -= log_bridge(c, y + s * D, y + (s - h) * D, y + (s + h) * D, sig);
            new_slice_energy(c, s, p);
        }
        double cur = delta_coarse(c, s0, s1, k);   /* level L: delta_full == delta_coarse(k = 0) */
        log_a += cur - prev; prev = cur;
        if (!(log(uniform(&c->rng)) < log_a)) return;
        acc[level]++;
    }
    for (int s = s0; s <= s1; s++)
        if ((s > s0 && s < s1) || (s == 0 && ms) || (s == last && me)) commit(c, s, p);
}

static void init(Sys *c, int N, int M, double lam, double beta, double box, double eps, double s2, double cutoff,
                 double ktrap, double *x, double *e, double *v, uint64_t seed) {
    c->N = N; c->M = M; c->d = 3; c->box = box; c->eps = eps; c->inv_s2 = 1.0 / s2; c->cutoff2 = cutoff * cutoff; c->ktrap = ktrap;
    c->tau = beta / (M - 1);
    for (int k = 0; k <= LV; k++) {
        double t = c->tau * (double)(1 << k);
        c->sig_bridge[k] = sqrt(lam * t); c->sig_link[k] = sqrt(2.0 * lam * t); c->link_coef[k] = 0.25 / (lam * t);
    }
    c->x = x; c->e = e; c->v = v;
    c->y = malloc(sizeof(double) * M * D); c->vnew = malloc(sizeof(double) * M); c->dv = malloc(sizeof(double) * M);
    c->pair_rows = malloc(sizeof(double) * (size_t)M * N); c->pair_tmp = malloc(sizeof(double) * N);
    seed_rng(&c->rng, seed);
}
static void release(Sys *c) { free(c->y); free(c->vnew); free(c->dv); free(c->pair_rows); free(c->pair_tmp); }

/* Run n_moves attempts on the caller's path/cache arrays.  att, acc: long[LV+1]. */
void run(int N, int M, double lam, double beta, double box, double eps, double s2, double cutoff, double ktrap,
         double *x, double *e, double *v, uint64_t seed, long n_moves, long *att, long *acc) {
    Sys c; init(&c, N, M, lam, beta, box, eps, s2, cutoff, ktrap, x, e, v, seed);
    for (long i = 0; i < n_moves; i++) bisection_move(&c, att, acc);
    release(&c);
}

/* Largest |cache - recomputed| over e and v (consistency check of the hand-written commit). */
double drift(int N, int M, double box, double eps, double s2, double cutoff, double ktrap,
             const double *x, const double *e, const double *v) {
    Sys cs; memset(&cs, 0, sizeof cs); Sys *c = &cs;
    c->N = N; c->M = M; c->d = 3; c->box = box; c->eps = eps; c->inv_s2 = 1.0 / s2; c->cutoff2 = cutoff * cutoff; c->ktrap = ktrap;
    double *tmp = malloc(sizeof(double) * N), worst = 0.0;
    for (int s = 0; s < M; s++) {
        const double *xs = x + (size_t)s * N * D;
        double tot = 0.0;
        for (int p = 0; p < N; p++) {
            double ep = particle_energy(c, xs, p, xs + p * D, tmp);
            worst = fmax(worst, fabs(ep - e[(size_t)s * N + p]));
            /* one-body once, pair terms half-counted in the total */
            double one = 0.0;
#if !PERIODIC
            one = 0.5 * ktrap * (xs[p*D]*xs[p*D] + xs[p*D+1]*xs[p*D+1] + xs[p*D+2]*xs[p*D+2]);
#endif
            tot += one + 0.5 * (ep - one);
        }
        worst = fmax(worst, fabs(tot - v[s]));
    }
    free(tmp);
    return worst;
}

/* RNG cost: n normals; returns their sum so the loop is not optimised away. */
double bench_normals(long n, uint64_t seed) {
    Rng r; seed_rng(&r, seed); double s = 0;
    for (long i = 0; i < n; i++) s += normal(&r);
    return s;
}
double bench_uniforms(long n, uint64_t seed) {
    Rng r; seed_rng(&r, seed); double s = 0;
    for (long i = 0; i < n; i++) s += uniform(&r);
    return s;
}

/* Micro-benchmarks of single DOF kernels on a ring of 64 random points (box L, or open).
 * which: 0 log_link, 1 log_bridge_density, 2 sample_bridge, 3 log_near_density. */
double bench_dof(int which, long n, double box, double lam, double beta, uint64_t seed) {
    Sys cs; memset(&cs, 0, sizeof cs); Sys *c = &cs;
    init(c, 1, 33, lam, beta, box, 1, 1, 1, 0, NULL, NULL, NULL, seed);
    double pts[64 * 3], out[3], acc = 0.0;
    for (int i = 0; i < 64 * 3; i++) pts[i] = uniform(&c->rng) * 0.4; /* nearby points: realistic small displacements */
    for (long i = 0; i < n; i++) {
        const double *a = pts + 3 * (i & 63), *b = pts + 3 * ((i * 7 + 1) & 63), *z = pts + 3 * ((i * 13 + 5) & 63);
        switch (which) {
        case 0: acc += log_link(c, a, b, 1); break;
        case 1: acc += log_bridge(c, z, a, b, c->sig_bridge[2]); break;
        case 2: sample_bridge(c, a, b, c->sig_bridge[2], out); acc += out[0]; break;
        default: acc += log_near(c, z, a, c->sig_link[3]); break;
        }
    }
    release(c);
    return acc;
}

/* Cost of one energy.delta (particle_energy of a proposal + cache lookup) on a random slice/particle. */
double bench_delta(int N, int M, double box, double eps, double s2, double cutoff, double ktrap,
                   double *x, double *e, double *v, long n, uint64_t seed) {
    Sys cs; memset(&cs, 0, sizeof cs); Sys *c = &cs;
    init(c, N, M, 0.5, 1.0, box, eps, s2, cutoff, ktrap, x, e, v, seed);
    double acc = 0.0;
    for (long i = 0; i < n; i++) {
        int s = (int)(i * 7 % M), p = (int)(i * 13 % N);
        for (int a = 0; a < 3; a++) c->y[s * 3 + a] = x[((size_t)s * N + p) * 3 + a] + 0.01 * (i & 7);
        new_slice_energy(c, s, p);
        acc += c->dv[s];
    }
    release(c);
    return acc;
}
