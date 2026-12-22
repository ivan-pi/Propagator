//propagate.cpp
#include <algorithm>
#include <complex>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>
#include <chrono>
#include <format> // C++20
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h> // BLAS

#include "propagate.hpp"

using cxd = std::complex<double>;

//–––––––– physical constants
constexpr double au_time_fs = 0.02418884326505;// 1 a.u. time  in fs
constexpr double I0_Wpcm2   = 3.50944506e16;

//–––––––– pulse shape
double laser_pulse(double t_au,double I_Wpcm2, double T_au, double omega){
    double F0 = std::sqrt(I_Wpcm2/I0_Wpcm2);
    double A0 = F0/omega;
    double x = t_au/T_au;
    return A0*std::exp(-x*x)*std::cos(omega*t_au);
}

//–––––––––––––– helpers ––––––––––––––
double l2norm(const std::vector<cxd>& v) {
    int sz = static_cast<int>(v.size());
    return cblas_dznrm2(sz, v.data(), 1);
}

#ifdef _OPENMP
static int max_threads() { return omp_get_max_threads(); }
static int thread_id()   { return omp_get_thread_num(); }
#else
static int max_threads() { return 1; }
static int thread_id()   { return 0; }
#endif

// Lets clang vectorize the dot-product reductions in fused_skew without a
// global -ffast-math. Other compilers: the reductions stay scalar; results
// are identical, only slower.
#if defined(__clang__)
#define FP_REASSOC _Pragma("clang fp reassociate(on)")
#else
#define FP_REASSOC
#endif

//–––––––––––––– fused skew-symmetric kernel ––––––––––––––
//
// Computes yr + i*yi = g * W * x for real skew-symmetric W (column-major),
// reading only the upper triangle. For each stored U[j,k] = W[j,k], j < k:
//     y[j] += U[j,k] * a[k]         (axpy along the column)
//     y[k] -= U[j,k] * a[j]         (dot down the column, using W[k,j] = -W[j,k])
// with a = g*x. Columns go four at a time; each thread accumulates into a
// private buffer because the dot part lands in rows other threads own.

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

enum class Kernel { Blas, Skew };

#ifdef PROPAGATE_USE_BLAS_KERNEL
constexpr Kernel default_kernel = Kernel::Blas;
#else
constexpr Kernel default_kernel = Kernel::Skew;
#endif

struct Hamiltonian {
public:
    // D: column-major N*N, symmetric.
    Hamiltonian(std::vector<double> E_, const std::vector<double>& D,
                double I_Wpcm2_, double T_au_, double omega_,
                Kernel kernel_ = default_kernel)
        : N(static_cast<int>(E_.size())), E(std::move(E_)),
          W(static_cast<size_t>(N)*N),
          I_Wpcm2(I_Wpcm2_), T_au(T_au_), omega(omega_),
          kernel(kernel_), ws(N)
    {
        // Full matrix: the BLAS path reads both triangles, the skew kernel
        // only the upper one. Filling both keeps the two interchangeable.
        for (int k = 0; k < N; ++k) {
            for (int j = 0; j < N; ++j) {
                W[j + (size_t)k*N] = (E[j] - E[k]) * D[j + (size_t)k*N];
            }
        }
    }

    int size() const { return N; }

    Kernel      get_kernel() const   { return kernel; }
    void        set_kernel(Kernel k) { kernel = k; }
    const char* kernel_name() const  { return kernel == Kernel::Skew ? "fused skew" : "BLAS dgemv"; }

private:
    // y_slice += alpha * W_slice * x_strided
    void mv(int m, int i0, double alpha, const double* xs, double* ys) const {
        cblas_dgemv(CblasColMajor, CblasNoTrans, m, N, alpha, W.data() + i0, N,
                    xs, 2, 1.0, ys + 2*(size_t)i0, 2);
    }

    template <class F>
    static void row_blocks(int N, F&& f) {
#ifdef _OPENMP
        #pragma omp parallel
        {
            const int nt = omp_get_num_threads(), id = omp_get_thread_num();
            const int i0 = (int)((long long)N * id / nt);
            const int i1 = (int)((long long)N * (id + 1) / nt);
            if (i1 > i0) f(i0, i1 - i0);
        }
#else
        f(0,N);
#endif
    }

    // scale = i*s, BLAS — two dgemv passes over the full W
    void apply_imag_blas(double A, double s, const cxd* x, cxd* y) const {
        const double* xp = reinterpret_cast<const double*>(x);
        double*       yp = reinterpret_cast<double*>(y);
        const double  g  = -s * A;
        for (int j = 0; j < N; ++j) {
            const double e = s * E[j];
            y[j] = cxd{-e * x[j].imag(), e * x[j].real()};
        }
        row_blocks(N, [&](int i0, int m) {
            mv(m, i0, g, xp,     yp);        // Re += g*W*xr
            mv(m, i0, g, xp + 1, yp + 1);    // Im += g*W*xi
        });
    }

    // scale = i*s, hand kernel — one pass over the upper triangle of W
    void apply_imag_skew(double A, double s, const cxd* x, cxd* y) const {
        const double g = -s * A;
        split_scaled(N, g, x, ws.ar.data(), ws.ai.data());
        fused_skew(N, W.data(), ws.ar.data(), ws.ai.data(),
                   ws.yr.data(), ws.yi.data(), ws.tr.data(), ws.ti.data(), ws.nthreads);
        finish(N, s, E.data(), x, ws.yr.data(), ws.yi.data(), y);
    }

    // arbitrary scale — four passes over W
    void apply_general(double A, cxd scale, const cxd* x, cxd* y) const {
        const double* xp = reinterpret_cast<const double*>(x);
        double*       yp = reinterpret_cast<double*>(y);
        const double  cr = -A * scale.imag(), ci = A * scale.real();
        for (int j = 0; j < N; ++j) y[j] = scale * (E[j] * x[j]);
        row_blocks(N, [&](int i0, int m) {
            mv(m, i0,  cr, xp,     yp);
            mv(m, i0, -ci, xp + 1, yp);
            mv(m, i0,  ci, xp,     yp + 1);
            mv(m, i0,  cr, xp + 1, yp + 1);
        });
    }

public:
    // y = scale * H(A) * x ; x and y must not alias
    void apply(double A, cxd scale, const cxd* x, cxd* y) const {
        if (scale.real() != 0.0)        apply_general  (A, scale, x, y);
        else if (kernel == Kernel::Skew) apply_imag_skew(A, scale.imag(), x, y);
        else                             apply_imag_blas(A, scale.imag(), x, y);
    }

    // bytes of matrix traffic for one apply with this scale
    double bytes_per_apply(cxd scale) const {
        const double NN = (double)N * N;
        if (scale.real() != 0.0)        return 4.0 * 8.0 * NN + 32.0*N;   // four dgemv
        if (kernel == Kernel::Skew)     return 4.0 * N * (N - 1.0) + 32.0*N;   // upper triangle once
        return 2.0 * 8.0 * NN + 32.0*N;                                     // two dgemv
    }

    double vector_potential(double t) const {
        return laser_pulse(t, I_Wpcm2, T_au, omega);
    }

private:
    int N;
    std::vector<double> E, W;
    double I_Wpcm2;
    double T_au;
    double omega;
    Kernel kernel;
    mutable Workspace ws;     // last: constructed from N
};

struct Propagator {

    explicit Propagator(const Hamiltonian& H_)
        : H(H_), N(H_.size()), term(N), Htm(N) {}

    int step(double t, double dt, const cxd* C, cxd* Cnext) const {
        const double A = H.vector_potential(t + 0.5*dt);

        double ref2 = 0.0;
        for (int j = 0; j < N; ++j) {
            ref2 += std::norm(C[j]);
            Cnext[j] = C[j];
        }
        std::copy(C, C + N, term.begin()); // term_0 = C

        const double thresh = tol*tol*ref2;
        for (int n = 1; n <= max_order; ++n) {
            H.apply(A, cxd{0.0,-dt/n}, term.data(), Htm.data());
            term.swap(Htm);
            double tn2 = 0.0;
            for (int j = 0; j < N; ++j) {
                Cnext[j] += term[j];
                tn2 += std::norm(term[j]);
            }
            if (tn2 <= thresh) return n;
        }
        return -1;
    }

private:
    const Hamiltonian &H;
    int N;
    double tol = 1e-12;
    int max_order = 100;
    mutable std::vector<cxd> term, Htm;
};

std::string format_duration(double sec) {
    if (sec < 90)   return std::format("{:.0f} sec", sec);
    if (sec < 5400) return std::format("{:.0f} min", sec / 60);
    return std::format("{:.1f} h", sec / 3600);
}

//–––––––– full propagation loop
std::vector<cxd> run_propagation(const std::vector<double>& E,
                     const std::vector<double>& D,
                     double                    I_Wpcm2,
                     double                    omega,
                     double                    T_au,
                     double                    dt,
                     double                    t_start,
                     double                    t_final)
{

    Hamiltonian H(E, D, I_Wpcm2, T_au, omega); // D: column-major
    Propagator prop(H);

    const int N = H.size();
    std::vector<cxd> psi(N, cxd{0.0,0.0}), psi_next(N);

    // ground state
    psi[0] = cxd{1.0,0.0};

    int nsteps = std::ceil((t_final - t_start) / dt);
    std::printf("total steps = %d\n", nsteps);

    // matrix traffic per apply for the kernel in use (purely imaginary scale)
    const double bytes_per_mv = H.bytes_per_apply(cxd{0.0, 1.0});
    std::printf("kernel = %s, %.1f MB per matvec\n", H.kernel_name(), bytes_per_mv / 1048576.0);

    const auto wall0 = std::chrono::steady_clock::now();
    unsigned int total_mv = 0;

    for (int step = 0; step < nsteps; ++step) {
        const double t = t_start + step*dt;
        if (step % 100 == 0) {
            const double tmp = l2norm(psi);
            std::printf("t = %8.3f fs, |C|^2 = %.12f", t*au_time_fs, tmp*tmp);
            if (step > 0) {
                const double secs = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - wall0).count();
                std::printf(", %.1f GB/s, est. %s left",
                    total_mv*bytes_per_mv/secs/1.0e9,
                    format_duration(secs*(nsteps - step)/step).c_str());
            }
            std::printf("\n");
        }

        int order = prop.step(t, dt, psi.data(), psi_next.data());
        if (order < 0) {
            throw std::runtime_error("Taylor series failed to converge at t = " + std::to_string(t));
        }
        total_mv += order;

        double norm = l2norm(psi_next);
        if (std::abs(norm - 1.0) > 1.0e-6) {
            std::fprintf(stderr, "Warning: |C| drift = %.12e at t = %g\n", norm, t);
        }

        psi.swap(psi_next);
    }
    return psi;
}

//–––––––––––––––––––– main
int main(){

    std::cout << "1. initialization...\n";

    auto t_start = std::chrono::high_resolution_clock::now();
    //locations & filenames
    const std::string eigen_file  = "../helium/eigenvalues_2000_2_5.dat";
    const std::string dipole_file = "../helium/Integraldipole_2000_2_5.dat";

    //read data
    int l_max = 0;
    size_t len_E = 0;
    auto E = read_energies(eigen_file, l_max, len_E);
    auto D = read_dipoles(dipole_file, E.size());

{
    const std::size_t L = len_E, N = E.size();
    for (int la = 0; la < l_max; ++la)
        for (int lb = 0; lb < l_max; ++lb) {
            std::size_t nnz = 0; double amax = 0.0;
            for (std::size_t j = lb*L; j < (lb+1)*L; ++j)
                for (std::size_t i = la*L; i < (la+1)*L; ++i) {
                    const double d = D[i + j*N];
                    if (d != 0.0) { ++nnz; amax = std::max(amax, std::abs(d)); }
                }
            std::printf("D block (%d,%d): nnz = %zu / %zu, max|D| = %.3e\n",
                        la, lb, nnz, L*L, amax);
        }
}

    //laser / propagation parameters
    const double I_Wpcm2 = 1.0e12;                     //intensity
    const double omega   = 1.5;                       //freq. (a.u.)
    const double T_au    = 2.0/au_time_fs;           //3 fs
    const double dt      = 0.1;                     //time step
    const double t0      = -3.0 * T_au;            //start time
    const double tf      = 3.0 * T_au;            //stop time

    auto t_end_ini = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed_ini = t_end_ini - t_start;
    std::cout<<"              took "<<elapsed_ini.count()/60.0<<" mins.\n";

    std::cout << "Size = " << E.size() << '\n';

#ifdef _OPENMP
    std::printf("OpenMP: %d threads\n", omp_get_max_threads());
#else
    std::printf("OpenMP: disabled (serial)\n");
#endif

    auto t_start_exe = std::chrono::high_resolution_clock::now();
    std::cout<<"2. execution...\n";
    std::vector<cxd> C_final = run_propagation(E, D, I_Wpcm2, omega, T_au,dt, t0, tf);

    auto t_end_exe = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed_exe = t_end_exe - t_start_exe;
    std::cout<<"Execution took "<<elapsed_exe.count()/60.0<<" mins.\n";

    std::cout<<"3. post-processing...\n";
    //Write the spectrum
    spectrum::write_spectrum(E,len_E,l_max,C_final,/*e_up*/E.back(),/*grid spacing dE*/0.0025); 

    auto t_end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = t_end - t_start;
    std::cout<<"4. done! running took "<<elapsed.count()/60.0<<" mins.\n";


    return 0;
}
