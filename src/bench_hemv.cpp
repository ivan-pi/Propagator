// bench_hemv.cpp — which BLAS route is fastest for y = E.x + A*(i*W)*x ?
//
//   clang++ -O3 -std=c++17 bench_hemv.cpp -framework Accelerate -o bench_hemv
//   ./bench_hemv [N] [nrep]
//
// W is real skew-symmetric, W[j+k*N] = (E_j - E_k) * D_jk, so M = i*W is
// complex Hermitian. Four ways to apply it:
//
//   1. zhemv   — one call, upper triangle of M          8*N*(N+1) bytes
//   2. zgemv   — one call, full complex M               16*N*N    bytes
//   3. dgemv x2, stride-2 into the interleaved complex  16*N*N    bytes
//   4. dgemv x2, unit-stride scratch (unpack/repack)    16*N*N    bytes
//
// The dgemv routes move twice the bytes of zhemv but hit a far better-tuned
// kernel, so the comparison is not decided by traffic alone.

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

using cxd = std::complex<double>;
using clk = std::chrono::steady_clock;

static double seconds_since(clk::time_point t0) {
    return std::chrono::duration<double>(clk::now() - t0).count();
}

// ---------------------------------------------------------------- variants

// 1. one zhemv, upper triangle only
static void apply_zhemv(int N, double A, const double* E, const cxd* M,
                        const cxd* x, cxd* y)
{
    const cxd alpha{A, 0.0}, one{1.0, 0.0};
    for (int j = 0; j < N; ++j) y[j] = E[j] * x[j];
    cblas_zhemv(CblasColMajor, CblasUpper, N, &alpha, M, N, x, 1, &one, y, 1);
}

// 2. one zgemv, full complex matrix
static void apply_zgemv(int N, double A, const double* E, const cxd* M,
                        const cxd* x, cxd* y)
{
    const cxd alpha{A, 0.0}, one{1.0, 0.0};
    for (int j = 0; j < N; ++j) y[j] = E[j] * x[j];
    cblas_zgemv(CblasColMajor, CblasNoTrans, N, N, &alpha, M, N, x, 1, &one, y, 1);
}

// 3. two dgemv with incx = incy = 2, straight into the interleaved arrays.
//    Re(y) += -A*W*Im(x),  Im(y) += +A*W*Re(x)
static void apply_dgemv_strided(int N, double A, const double* E, const double* W,
                                const cxd* x, cxd* y)
{
    const double* xp = reinterpret_cast<const double*>(x);
    double*       yp = reinterpret_cast<double*>(y);
    for (int j = 0; j < N; ++j) y[j] = E[j] * x[j];
    cblas_dgemv(CblasColMajor, CblasNoTrans, N, N, -A, W, N, xp + 1, 2, 1.0, yp,     2);
    cblas_dgemv(CblasColMajor, CblasNoTrans, N, N,  A, W, N, xp,     2, 1.0, yp + 1, 2);
}

// 4. same, but unpacked into unit-stride scratch first
static void apply_dgemv_unit(int N, double A, const double* E, const double* W,
                             const cxd* x, cxd* y,
                             double* xr, double* xi, double* yr, double* yi)
{
    for (int j = 0; j < N; ++j) { xr[j] = x[j].real(); xi[j] = x[j].imag(); }
    for (int j = 0; j < N; ++j) { yr[j] = E[j] * xr[j]; yi[j] = E[j] * xi[j]; }
    cblas_dgemv(CblasColMajor, CblasNoTrans, N, N, -A, W, N, xi, 1, 1.0, yr, 1);
    cblas_dgemv(CblasColMajor, CblasNoTrans, N, N,  A, W, N, xr, 1, 1.0, yi, 1);
    for (int j = 0; j < N; ++j) y[j] = cxd{yr[j], yi[j]};
}

// naive O(N^2) reference, for the correctness check only
static void apply_naive(int N, double A, const double* E, const double* W,
                        const cxd* x, cxd* y)
{
    for (int j = 0; j < N; ++j) {
        cxd s = E[j] * x[j];
        for (int k = 0; k < N; ++k) s += cxd{0.0, A * W[j + (size_t)k*N]} * x[k];
        y[j] = s;
    }
}

// ------------------------------------------------------------------- main

int main(int argc, char** argv)
{
    const int N    = (argc > 1) ? std::atoi(argv[1]) : 2000;
    const int nrep = (argc > 2) ? std::atoi(argv[2]) : 20;
    const size_t NN = (size_t)N * N;

    std::printf("N = %d, %d repetitions\n\n", N, nrep);

    // ---- build E, symmetric D, W = (E_j - E_k) D_jk, M = i W
    std::mt19937_64 rng(12345);
    std::uniform_real_distribution<double> uni(-1.0, 1.0);

    std::vector<double> E(N);
    for (int j = 0; j < N; ++j) E[j] = uni(rng);
    std::sort(E.begin(), E.end());

    std::vector<double> W(NN);
    std::vector<cxd>    M(NN, cxd{0.0, 0.0});
    for (int k = 0; k < N; ++k)
        for (int j = 0; j <= k; ++j) {
            const double d = uni(rng);                       // D symmetric
            const double w = (E[j] - E[k]) * d;              // W skew-symmetric
            W[j + (size_t)k*N] =  w;
            W[k + (size_t)j*N] = -w;
            M[j + (size_t)k*N] = cxd{0.0, w};                // upper triangle
            M[k + (size_t)j*N] = cxd{0.0, -w};               // lower, for zgemv
        }

    std::vector<cxd> x(N), y(N), ref(N);
    for (int j = 0; j < N; ++j) x[j] = cxd{uni(rng), uni(rng)};
    std::vector<double> xr(N), xi(N), yr(N), yi(N);

    const double A = 0.37;

    // ---- correctness
    apply_naive(N, A, E.data(), W.data(), x.data(), ref.data());

    auto max_err = [&](const std::vector<cxd>& v) {
        double e = 0.0, s = 0.0;
        for (int j = 0; j < N; ++j) {
            e = std::max(e, std::abs(v[j] - ref[j]));
            s = std::max(s, std::abs(ref[j]));
        }
        return e / s;
    };

    // ---- timing harness: report the minimum over nrep calls
    auto bench = [&](const char* name, double bytes, auto&& f) {
        for (int r = 0; r < 3; ++r) f();                     // warm up
        double best = 1e300;
        for (int r = 0; r < nrep; ++r) {
            auto t0 = clk::now();
            f();
            best = std::min(best, seconds_since(t0));
        }
        std::printf("  %-22s %8.2f ms   %7.1f GB/s   rel.err %.2e\n",
                    name, best * 1e3, bytes / best / 1e9, max_err(y));
    };

    const double bytes_herm = 16.0 * (0.5 * N * (N + 1.0));  // triangle
    const double bytes_full = 16.0 * (double)N * N;          // complex N*N
    const double bytes_real2 = 2.0 * 8.0 * (double)N * N;    // real N*N, twice

    std::printf("matrix footprint: %.1f MB (complex full), %.1f MB (real full)\n\n",
                16.0 * NN / 1048576.0, 8.0 * NN / 1048576.0);

    bench("zhemv", bytes_herm, [&]{
        apply_zhemv(N, A, E.data(), M.data(), x.data(), y.data()); });

    bench("zgemv", bytes_full, [&]{
        apply_zgemv(N, A, E.data(), M.data(), x.data(), y.data()); });

    bench("dgemv x2 (stride 2)", bytes_real2, [&]{
        apply_dgemv_strided(N, A, E.data(), W.data(), x.data(), y.data()); });

    bench("dgemv x2 (unit)", bytes_real2, [&]{
        apply_dgemv_unit(N, A, E.data(), W.data(), x.data(), y.data(),
                         xr.data(), xi.data(), yr.data(), yi.data()); });

    std::printf("\nGB/s counts only the traffic each route requires;\n"
                "the ms column is what decides which one to use.\n");
    return 0;
}
