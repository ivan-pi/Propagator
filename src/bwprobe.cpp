// bwprobe.cpp — clang++ -O3 -ffast-math -Xpreprocessor -fopenmp ... bwprobe.cpp -lomp
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>
int main() {
    const size_t n = 1ull << 27;                      // 1 GB of doubles
    std::vector<double> a(n, 1.0);
    double best = 1e300, keep = 0.0;
    for (int rep = 0; rep < 10; ++rep) {
        auto t0 = std::chrono::steady_clock::now();
        double s = 0.0;
        #pragma omp parallel for reduction(+:s) schedule(static)
        for (size_t i = 0; i < n; ++i) s += a[i];
        best = std::min(best, std::chrono::duration<double>(
                   std::chrono::steady_clock::now() - t0).count());
        keep += s;
    }
    std::printf("%.1f GB/s   (%g)\n", 8.0 * n / best / 1e9, keep);
}
