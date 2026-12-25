// Shared binary64 elementary functions for reproducible CPU/device branch decisions.
DEV double ln64(double a) {
    if (!(a > 0))
        return log(a);
    int k;
    double x = frexp(a, &k);
    if (x < .7071067811865476) {
        x *= 2;
        --k;
    }
    double y = (x - 1) / (x + 1), s = y * y, z = 1. / 23;
    for (int i = 21; i > 0; i -= 2)
        z = 1. / i + s * z;
    return k * .6931471803691238 + (2 * y * z + k * 1.9082149292705877e-10);
}
DEV double ex64(double a) {
    if (!(a > -740 && a < 700))
        return exp(a);
    int k = int(a * 1.4426950408889634 + (a >= 0 ? .5 : -.5));
    double x = (a - k * .6931471803691238) - k * 1.9082149292705877e-10, z = 1;
    for (int i = 15; i > 0; --i)
        z = 1 + x * z / i;
    return ldexp(z, k);
}
DEV double power64(double x, double y) { return ex64(y * ln64(x)); }
DEV double norm64(double x, double y) { return sqrt(x * x + y * y); }
#define exp ex64
#define log ln64
#define pow power64
#define hypot norm64
