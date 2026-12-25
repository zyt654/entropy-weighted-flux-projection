#define DEV __device__
#define KERNEL extern "C" __global__
#define ID (int)(blockIdx.x * blockDim.x + threadIdx.x)
constexpr double g = 1.4, gm = 1.4 - 1.;
DEV double clamp(double x, double lo, double hi) { return min(hi, max(x, lo)); }
DEV void inc(double *s, int i, double x = 1.) { atomicAdd(s + i, x); }
DEV void high(double *, int, double);
DEV void low(double *s, int i, double x) {
    if (x >= 0)
        atomicMin((unsigned long long *)(s + i), __double_as_longlong(x));
    else
        inc(s, 5);
}
DEV void high(double *s, int i, double x) {
    if (x >= 0)
        atomicMax((unsigned long long *)(s + i), __double_as_longlong(x));
}
