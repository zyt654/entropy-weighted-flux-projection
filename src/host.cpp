// Serial CPU replay with explicit two-pass line masks. No CUDA runtime.
#include <cmath>
#include <cstdio>
#include <algorithm>
#include <vector>
using namespace std;
#define HOST
#define THREE
#define DEV
#define KERNEL
#define __device__
#define __constant__
#define ID tid_cpu
struct {
    int x = 0;
} threadIdx;
int tid_cpu = 0;
unsigned *mask_cpu;
bool probe_pass;
constexpr double g = 1.4, gm = 1.4 - 1;
double clamp(double a, double b, double c) { return min(c, max(a, b)); }
void inc(double *s, int i, double x = 1.) { s[i] += x; }
void low(double *s, int i, double x) { s[i] = min(s[i], x); }
void high(double *s, int i, double x) { s[i] = max(s[i], x); }
void atomicExch(int *p, int v) { *p = v; }
#include "common_math.h"
#include "five.h"
#include "monitor.cuh"
#include "extra.cu"
#include "fv.cu"
#include "altfv.cu"
#include "guard.cu"
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif
#define LOOP(n) for (tid_cpu = 0; tid_cpu < (n); tid_cpu++)
extern "C" API int replay(V *input, V *output, int n, int d, int C, double p, int m, double *dt,
                          int steps) {
    if (m == 11)
        return 2;
    int l = m > 0 ? 4 * n : n, N = 2 * l * l * (d == 2 ? 1 : l), nc = 2 * n * n * (d == 2 ? 1 : n);
    Grid G = {2 * l, l, N, d, C, 1. / n, p, input};
    vector<V> u(input, input + N), o(N), a(N), f(d * N);
    vector<double> r((4 * d + 2) * N), blend(nc);
    vector<B> b(N);
    vector<int> M(nc);
    vector<V> fs(d * N), grad(N);
    vector<double> coeff(2 * N);
    vector<int> shock(nc);
    vector<unsigned> masks(d * N / 4);
    mask_cpu = masks.data();
    for (int k = 0; k < steps; k++) {
        o = u;
        for (int rk = 0; rk < (m > 0 ? 3 : 2); rk++) {
            double S[668] = {1e100, 1e100};
            if (m < 0) {
                LOOP(N) altfv(u.data(), o.data(), a.data(), &G, dt[k], rk * .5, S);
            } else if (!m) {
                LOOP(N) fv(u.data(), o.data(), a.data(), &G, dt[k], rk * .5, S);
            } else {
                fill(M.begin(), M.end(), 0);
                if (m == 6) {
                    LOOP(nc) modal(u.data(), &G, blend.data(), 1., .5);
                } else {
                    LOOP(N) sense(u.data(), &G, M.data());
                }
                LOOP(N) bounds(u.data(), &G, M.data(), b.data(), S, m, blend.data());
                fill(masks.begin(), masks.end(), 0);
                for (int pass = 0; pass < 2; pass++) {
                    probe_pass = !pass;
                    LOOP(N * d)
                    edges(u.data(), &G, b.data(), f.data(), r.data(), m, -1., S, 0, fs.data(),
                          nullptr);
                }
                if (m == 10) {
                    fill(shock.begin(), shock.end(), 0);
                    LOOP(N) compression(u.data(), &G, shock.data(), .08, .02);
                    LOOP(N)
                    budget(u.data(), o.data(), &G, f.data(), fs.data(), shock.data(), grad.data(),
                           coeff.data(), dt[k],
                           rk == 0   ? 0
                           : rk == 1 ? .75
                                     : 1. / 3,
                           S, 0, .5);
                    LOOP(d * N)
                    restrict_flux(u.data(), &G, f.data(), fs.data(), grad.data(), coeff.data(),
                                  r.data(), S, 0);
                }
                if (m == 5) {
                    LOOP(N * d) greedy(u.data(), &G, f.data(), r.data(), S, 0);
                }
                LOOP(N)
                update(u.data(), o.data(), a.data(), &G, f.data(), r.data(), dt[k],
                       rk == 0   ? 0
                       : rk == 1 ? .75
                                 : 1. / 3,
                       S, 0);
                if (m == 10) {
                    LOOP(N) capcheck(a.data(), &G, coeff.data(), S, 0);
                }
                LOOP(nc) entropy(&G, r.data(), S, 0);
            }
            if (S[5] || S[15] || S[16])
                return 1;
            u.swap(a);
        }
    }
    copy(u.begin(), u.end(), output);
    return 0;
}
