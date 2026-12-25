// Smooth diagnostics measure the actual change from this stage's unguarded P.
KERNEL void changed(const Grid *gg, V *before, V *after, double *info, int *mask) {
    Grid G = *gg;
    int t = ID;
    if (t >= G.D * G.N)
        return;
    int i = t % G.N, d = t / G.N;
    if (G.nb(i, d, 1) == i)
        return;
    V a = before[t], b = after[t];
    double error = 0, scale = 1;
    for (int j = 0; j < 5; j++) {
        error = max(error, abs(a[j] - b[j]));
        scale = max(scale, abs(a[j]));
    }
    if (error > 1.4210854715202004e-14 * scale) {
        inc(info, 0);
        atomicExch(mask + cell(G, i), 1);
    }
    high(info, 1, error);
}
// Dense probes. Interpolate primitive variables in x, integrate over y,z
// with the actual quadrature (composite LGL or FV face areas).
KERNEL void gauge(V *u, const Grid *gg, int *indices, double *frac, int num, double *result,
                  int isfv) {
    Grid G = *gg;
    int i = ID, ny = G.H * G.H;
    if (i >= ny * num)
        return;
    int k = i / ny, y = i % G.H, z = (i % ny) / G.H, base = (i % ny) * G.W;
    int l = indices[2 * k], r = indices[2 * k + 1];
    V a = prim5(u[base + l]), b = prim5(u[base + r]);
    V w = a * (1 - frac[k]) + b * frac[k];
    double c = sqrt(g * w.e / w.r);
    double wt0 = isfv ? 1. / ny : (wt[y % 4] * wt[z % 4] * .25 * 16 / ny);
    double v[7] = {
        w.e, w.u, w.r, w.u - c, w.r * w.u, (double)(w.u < c), (w.e - G.pout) * (w.e - G.pout)};
    for (int j = 0; j < 7; j++)
        inc(result, 7 * k + j, wt0 * v[j]);
}
