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

struct Hamiltonian {
public:
    // D: column-major N*N, symmetric.
    Hamiltonian(std::vector<double> E_, const std::vector<double>& D,
                double I_Wpcm2_, double T_au_, double omega_)
        : N(static_cast<int>(E_.size())), E(std::move(E_)),
          W(static_cast<size_t>(N)*N),
          I_Wpcm2(I_Wpcm2_), T_au(T_au_), omega(omega_)
    {
        for (int k = 0; k < N; ++k) {
            for (int j = 0; j <= N; ++j) {
                W[j + k*N] = (E[j] - E[k]) * D[j + k*N];
            }
        }
    }

    int size() const { return N; }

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

    // scale = i*s  — two passes over W
    void apply_imag(double A, double s, const cxd* x, cxd* y) const {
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
        if (scale.real() == 0.0) apply_imag(A, scale.imag(), x, y);
        else                     apply_general(A, scale, x, y);
    }

    // bytes of matrix traffic for one apply with this scale
    double bytes_per_apply(cxd scale) const {
        const double passes = (scale.real() == 0.0) ? 2.0 : 4.0;
        return passes * 8.0 * (double)N * N + 32.0*N;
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

    // bytes touched per zhemv: upper triangle of M, plus x and y
    const double bytes_per_mv = H.bytes_per_apply(cxd{0.0, 1.0});

    const auto wall0 = std::chrono::steady_clock::now();
    unsigned int total_mv = 0;

    for (int step = 0; step < nsteps; ++step) {
        const double t = t_start + step*dt;
        if (step % 100 == 0) {
            const double secs = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - wall0).count();
            double tmp = l2norm(psi);

            std::printf("t = %8.3f fs, |C|^2 = %.12f, %.1f GB/s, est. %s left\n",
                t*au_time_fs, tmp*tmp, total_mv*bytes_per_mv/secs/1.0e9,
                format_duration(secs*(nsteps - step)/step).c_str());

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

    //laser / propagation parameters
    const double I_Wpcm2 = 1.0e12;                     //intensity
    const double omega   = 1.2;                       //freq. (a.u.)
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
