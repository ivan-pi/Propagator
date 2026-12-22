// bench_kernel.cpp — hand-written kernels for
//
//     y = (i*s) * ( diag(E) + i*A*W ) * x
//       = i*s*E∘x + g*W*x,        g = -s*A,   W real skew-symmetric, column-major
//
// Variants:
//   dgemv x2      Accelerate baseline, row-blocked across threads   16 N^2 bytes
//   fused_full    hand kernel, full W read once, row-blocked         8 N^2 bytes
//   fused_skew    hand kernel, upper triangle only (W_kj = -W_jk)    4 N^2 bytes
//
// Build (serial):
//   clang++ -O3 -std=c++17 bench_kernel.cpp -framework Accelerate -o bench_kernel
// Build (OpenMP):
//   clang++ -O3 -std=c++17 -Xpreprocessor -fopenmp \
//     -I$(brew --prefix libomp)/include -L$(brew --prefix libomp)/lib -lomp \
//     bench_kernel.cpp -framework Accelerate -o bench_kernel
// Run:
//   VECLIB_MAXIMUM_THREADS=1 ./bench_kernel [N] [nrep] [BJ]

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
static int max_threads() { return omp_get_max_threads(); }
static int thread_id()   { return omp_get_thread_num(); }
#else
static int max_threads() { return 1; }
static int thread_id()   { return 0; }
#endif

// lets clang vectorize the dot-product reductions in fused_skew without
// global -ffast-math. Other compilers: reductions stay scalar, results identical.
#if defined(__clang__)
#define FP_REASSOC _Pragma("clang fp reassociate(on)")
#else
#define FP_REASSOC
#endif

using cxd = std::complex<double>;
using clk = std::chrono::steady_clock;

static double seconds_since(clk::time_point t0) {
    return std::chrono::duration<double>(clk::now() - t0).count();
}

// ------------------------------------------------------------ workspace

struct Workspace {
    int N, nthreads;
    std::vector<double> ar, ai;   // g * x, split real/imag
    std::vector<double> yr, yi;   // g * W * x, split
    std::vector<double> tr, ti;   // per-thread partials, nthreads * N

    explicit Workspace(int N_)
        : N(N_), nthreads(max_threads()),
          ar(N), ai(N), yr(N), yi(N),
          tr((size_t)nthreads * N), ti((size_t)nthreads * N) {}
};

// ar = g*Re(x), ai = g*Im(x)
static void split_scaled(int N, double g, const cxd* __restrict x,
                         double* __restrict ar, double* __restrict ai)
{
    for (int j = 0; j < N; ++j) { ar[j] = g * x[j].real(); ai[j] = g * x[j].imag(); }
}

// y = i*s*E∘x + (yr + i*yi)
static void finish(int N, double s, const double* __restrict E, const cxd* __restrict x,
                   const double* __restrict yr, const double* __restrict yi,
                   cxd* __restrict y)
{
    for (int j = 0; j < N; ++j) {
        const double e = s * E[j];
        y[j] = cxd{-e * x[j].imag() + yr[j], e * x[j].real() + yi[j]};
    }
}

// ------------------------------------------------------- 0. baseline

// two dgemv, stride-2 into interleaved complex, row-blocked across threads
static void apply_dgemv2(int N, double A, double s, const double* E, const double* W,
                         const cxd* x, cxd* y)
{
    const double* xp = reinterpret_cast<const double*>(x);
    double*       yp = reinterpret_cast<double*>(y);
    const double  g  = -s * A;

    for (int j = 0; j < N; ++j) {
        const double e = s * E[j];
        y[j] = cxd{-e * x[j].imag(), e * x[j].real()};
    }
#ifdef _OPENMP
    #pragma omp parallel
    {
        const int nt = omp_get_num_threads(), id = omp_get_thread_num();
        const int i0 = (int)((long long)N * id / nt);
        const int i1 = (int)((long long)N * (id + 1) / nt);
        const int m  = i1 - i0;
        if (m > 0) {
            cblas_dgemv(CblasColMajor, CblasNoTrans, m, N, g, W + i0, N, xp,     2, 1.0, yp + 2*(size_t)i0,     2);
            cblas_dgemv(CblasColMajor, CblasNoTrans, m, N, g, W + i0, N, xp + 1, 2, 1.0, yp + 2*(size_t)i0 + 1, 2);
        }
    }
#else
    cblas_dgemv(CblasColMajor, CblasNoTrans, N, N, g, W, N, xp,     2, 1.0, yp,     2);
    cblas_dgemv(CblasColMajor, CblasNoTrans, N, N, g, W, N, xp + 1, 2, 1.0, yp + 1, 2);
#endif
}

// ------------------------------------------------- 1. fused, full W

// yr[j] = sum_k W[j,k]*ar[k], yi[j] = sum_k W[j,k]*ai[k].
// Row block [j0,j1) stays in L1 while all N columns stream past, four at a time.
static void fused_full(int N, const double* __restrict W, int BJ,
                       const double* __restrict ar, const double* __restrict ai,
                       double* __restrict yr, double* __restrict yi)
{
    const int nblk = (N + BJ - 1) / BJ;

    #pragma omp parallel for schedule(dynamic)
    for (int b = 0; b < nblk; ++b) {
        const int j0 = b * BJ, j1 = std::min(j0 + BJ, N), m = j1 - j0;
        double* __restrict yrb = yr + j0;
        double* __restrict yib = yi + j0;
        for (int j = 0; j < m; ++j) { yrb[j] = 0.0; yib[j] = 0.0; }

        int k = 0;
        for (; k + 4 <= N; k += 4) {
            const double* __restrict w0 = W + j0 + (size_t)(k    ) * N;
            const double* __restrict w1 = W + j0 + (size_t)(k + 1) * N;
            const double* __restrict w2 = W + j0 + (size_t)(k + 2) * N;
            const double* __restrict w3 = W + j0 + (size_t)(k + 3) * N;
            const double a0 = ar[k], a1 = ar[k+1], a2 = ar[k+2], a3 = ar[k+3];
            const double b0 = ai[k], b1 = ai[k+1], b2 = ai[k+2], b3 = ai[k+3];
            for (int j = 0; j < m; ++j) {
                const double x0 = w0[j], x1 = w1[j], x2 = w2[j], x3 = w3[j];
                yrb[j] += x0*a0 + x1*a1 + x2*a2 + x3*a3;
                yib[j] += x0*b0 + x1*b1 + x2*b2 + x3*b3;
            }
        }
        for (; k < N; ++k) {
            const double* __restrict w0 = W + j0 + (size_t)k * N;
            const double a0 = ar[k], b0 = ai[k];
            for (int j = 0; j < m; ++j) { yrb[j] += w0[j]*a0; yib[j] += w0[j]*b0; }
        }
    }
}

static void apply_fused_full(int N, double A, double s, const double* E, const double* W,
                             const cxd* x, cxd* y, Workspace& ws, int BJ)
{
    const double g = -s * A;
    split_scaled(N, g, x, ws.ar.data(), ws.ai.data());
    fused_full(N, W, BJ, ws.ar.data(), ws.ai.data(), ws.yr.data(), ws.yi.data());
    finish(N, s, E, x, ws.yr.data(), ws.yi.data(), y);
}

// ------------------------------------------ 2. fused, upper triangle

// Uses W[k,j] = -W[j,k]. For each stored U[j,k] = W[j,k], j < k:
//   y[j] += U[j,k] * a[k]          (axpy along the column)
//   y[k] -= U[j,k] * a[j]          (dot down the column)
// where a = g*x. Columns are processed four at a time; each thread accumulates
// into a private buffer because the dot part lands in rows other threads own.
static void fused_skew(int N, const double* __restrict W,
                       const double* __restrict ar, const double* __restrict ai,
                       double* __restrict yr, double* __restrict yi,
                       double* __restrict tr, double* __restrict ti, int nthreads)
{
    const int nq = (N + 3) / 4;
    const size_t total = (size_t)nthreads * N;

    #pragma omp parallel
    {
        #pragma omp for
        for (size_t i = 0; i < total; ++i) { tr[i] = 0.0; ti[i] = 0.0; }

        double* __restrict pr = tr + (size_t)thread_id() * N;
        double* __restrict pi = ti + (size_t)thread_id() * N;

        #pragma omp for schedule(dynamic, 8)
        for (int q = 0; q < nq; ++q) {
            const int k  = 4 * q;
            const int kc = std::min(4, N - k);

            if (kc == 4) {
                const double* __restrict w0 = W + (size_t)(k    ) * N;
                const double* __restrict w1 = W + (size_t)(k + 1) * N;
                const double* __restrict w2 = W + (size_t)(k + 2) * N;
                const double* __restrict w3 = W + (size_t)(k + 3) * N;
                const double a0 = ar[k], a1 = ar[k+1], a2 = ar[k+2], a3 = ar[k+3];
                const double b0 = ai[k], b1 = ai[k+1], b2 = ai[k+2], b3 = ai[k+3];
                double d0r = 0, d0i = 0, d1r = 0, d1i = 0;
                double d2r = 0, d2i = 0, d3r = 0, d3i = 0;

                // rectangular part: rows [0, k) lie above all four columns
                for (int j = 0; j < k; ++j) {
                    FP_REASSOC
                    const double x0 = w0[j], x1 = w1[j], x2 = w2[j], x3 = w3[j];
                    const double xr = ar[j], xi = ai[j];
                    pr[j] += x0*a0 + x1*a1 + x2*a2 + x3*a3;
                    pi[j] += x0*b0 + x1*b1 + x2*b2 + x3*b3;
                    d0r += x0*xr; d0i += x0*xi;
                    d1r += x1*xr; d1i += x1*xi;
                    d2r += x2*xr; d2i += x2*xi;
                    d3r += x3*xr; d3i += x3*xi;
                }
                // triangular tail: rows [k, k+4), only j < column
                {
                    const int j = k;
                    pr[j] += w1[j]*a1; pi[j] += w1[j]*b1; d1r += w1[j]*ar[j]; d1i += w1[j]*ai[j];
                }
                for (int j = k; j < k + 2; ++j) {
                    pr[j] += w2[j]*a2; pi[j] += w2[j]*b2; d2r += w2[j]*ar[j]; d2i += w2[j]*ai[j];
                }
                for (int j = k; j < k + 3; ++j) {
                    pr[j] += w3[j]*a3; pi[j] += w3[j]*b3; d3r += w3[j]*ar[j]; d3i += w3[j]*ai[j];
                }
                pr[k]   -= d0r; pi[k]   -= d0i;
                pr[k+1] -= d1r; pi[k+1] -= d1i;
                pr[k+2] -= d2r; pi[k+2] -= d2i;
                pr[k+3] -= d3r; pi[k+3] -= d3i;
            } else {
                for (int c = 0; c < kc; ++c) {
                    const int kk = k + c;
                    const double* __restrict w = W + (size_t)kk * N;
                    const double a = ar[kk], b = ai[kk];
                    double dr = 0, di = 0;
                    for (int j = 0; j < kk; ++j) {
                        FP_REASSOC
                        pr[j] += w[j]*a; pi[j] += w[j]*b;
                        dr += w[j]*ar[j]; di += w[j]*ai[j];
                    }
                    pr[kk] -= dr; pi[kk] -= di;
                }
            }
        }
    }

    // reduce the per-thread partials
    #pragma omp parallel for schedule(static)
    for (int j = 0; j < N; ++j) {
        double sr = 0.0, si = 0.0;
        for (int t = 0; t < nthreads; ++t) {
            sr += tr[(size_t)t * N + j];
            si += ti[(size_t)t * N + j];
        }
        yr[j] = sr; yi[j] = si;
    }
}

static void apply_fused_skew(int N, double A, double s, const double* E, const double* W,
                             const cxd* x, cxd* y, Workspace& ws)
{
    const double g = -s * A;
    split_scaled(N, g, x, ws.ar.data(), ws.ai.data());
    fused_skew(N, W, ws.ar.data(), ws.ai.data(), ws.yr.data(), ws.yi.data(),
               ws.tr.data(), ws.ti.data(), ws.nthreads);
    finish(N, s, E, x, ws.yr.data(), ws.yi.data(), y);
}

// ------------------------------------------------------------ reference

static void apply_naive(int N, double A, double s, const double* E, const double* W,
                        const cxd* x, cxd* y)
{
    const double g = -s * A;
    for (int j = 0; j < N; ++j) {
        cxd acc{0.0, 0.0};
        for (int k = 0; k < N; ++k) acc += W[j + (size_t)k * N] * x[k];
        y[j] = cxd{0.0, s} * (E[j] * x[j]) + g * acc;
    }
}

// ------------------------------------------------------------------ main

int main(int argc, char** argv)
{
    const int N    = (argc > 1) ? std::atoi(argv[1]) : 2000;
    const int nrep = (argc > 2) ? std::atoi(argv[2]) : 20;
    const int BJ   = (argc > 3) ? std::atoi(argv[3]) : 256;
    const size_t NN = (size_t)N * N;

    std::printf("N = %d, nrep = %d, row block BJ = %d, threads = %d\n",
                N, nrep, BJ, max_threads());
    std::printf("W footprint %.1f MB\n\n", 8.0 * NN / 1048576.0);

    std::mt19937_64 rng(12345);
    std::uniform_real_distribution<double> uni(-1.0, 1.0);

    std::vector<double> E(N);
    for (int j = 0; j < N; ++j) E[j] = uni(rng);
    std::sort(E.begin(), E.end());

    std::vector<double> W(NN, 0.0);
    for (int k = 0; k < N; ++k)
        for (int j = 0; j < k; ++j) {
            const double w = (E[j] - E[k]) * uni(rng);
            W[j + (size_t)k * N] =  w;
            W[k + (size_t)j * N] = -w;
        }

    std::vector<cxd> x(N), y(N), ref(N);
    for (int j = 0; j < N; ++j) x[j] = cxd{uni(rng), uni(rng)};

    const double A = 0.37, s = -0.1 / 7.0;     // s = -dt/n for some dt, n
    Workspace ws(N);

    apply_naive(N, A, s, E.data(), W.data(), x.data(), ref.data());
    auto rel_err = [&]{
        double e = 0.0, r = 0.0;
        for (int j = 0; j < N; ++j) {
            e = std::max(e, std::abs(y[j] - ref[j]));
            r = std::max(r, std::abs(ref[j]));
        }
        return e / r;
    };

    auto bench = [&](const char* name, double bytes, auto&& f) {
        for (int r = 0; r < 3; ++r) f();
        double best = 1e300;
        for (int r = 0; r < nrep; ++r) {
            auto t0 = clk::now();
            f();
            best = std::min(best, seconds_since(t0));
        }
        std::printf("  %-14s %8.2f ms   %7.1f GB/s   rel.err %.2e\n",
                    name, best * 1e3, bytes / best / 1e9, rel_err());
    };

    bench("dgemv x2",   16.0 * NN,          [&]{ apply_dgemv2    (N, A, s, E.data(), W.data(), x.data(), y.data()); });
    bench("fused_full",  8.0 * NN,          [&]{ apply_fused_full(N, A, s, E.data(), W.data(), x.data(), y.data(), ws, BJ); });
    bench("fused_skew",  4.0 * N * (N-1.0), [&]{ apply_fused_skew(N, A, s, E.data(), W.data(), x.data(), y.data(), ws); });

    std::printf("\nGB/s is each kernel's own required traffic; compare on ms.\n");
    return 0;
}
