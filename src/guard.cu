// Stage pressure guard. All directional fluxes here are in global coordinates.
// S[663:668] = sensor nodes, limited edges, largest scaled excess, changed edges,
// sum(1-theta). Pre-guard objective and constraint counters are left intact.
KERNEL void compression(V *U, const Grid *gg, int *M, double p_th, double v_th) {
    Grid G = *gg;
    int i = ID;
    if (i >= G.N)
        return;
    for (int d = 0; d < G.D; d++)
        for (int s = -1; s <= 1; s += 2) {
            V l = rot(U[i], d), r = rot(G.get(U, i, d, s), d);
            double a = l.p(), b = r.p();
            if (abs(a - b) > p_th * (a + b) &&
                s * (l.u / l.r - r.u / r.r) > v_th * (sqrt(g * a / l.r) + sqrt(g * b / r.r))) {
                atomicExch(M + cell(G, i), 1);
                return;
            }
        }
}
DEV V incoming(V *U, Grid G, int i, int d) {
    V l = rot(G.get(U, i, d, -1), d), r = rot(U[i], d);
    return rot(leftface(l, r, G, d), d);
}
KERNEL void budget(V *U, V *O, const Grid *gg, V *P, V *FS, int *M, V *grad, double *bound,
                   double dt, double mix, double *S, int observe, double kappa) {
    Grid G = *gg;
    int i = ID;
    if (i >= G.N)
        return;
    bool active = M[cell(G, i)] != 0;
    for (int d = 0; d < G.D && !active; d++) {
        int b = i - G.pos(i, d) % 4 * G.stride(d);
        active = M[cell(G, G.nb(b, d, -1))] || M[cell(G, G.nb(b + 3 * G.stride(d), d, 1))];
    }
    bound[i] = 1;
    bound[i + G.N] = -1;
    grad[i] = {};
    if (!active)
        return;
    if (observe)
        inc(S, 663);
    V du = {};
    for (int d = 0; d < G.D; d++) {
        int k = G.nb(i, d, -1), off = d * G.N;
        V left = k == i ? incoming(U, G, i, d) : FS[off + k];
        du = du + (left - FS[off + i]) * (2 / wt[G.pos(i, d) % 4]);
    }
    V euler = U[i] + du * (dt / G.h), B = euler * (1 - mix) + O[i] * mix;
    if (!(euler.r > 0 && euler.p() > 0 && B.r > 0 && B.p() > 0 && isfinite(B.n()))) {
        inc(S, 5);
        return;
    }
    double u = B.u / B.r, v = B.v / B.r, w = B.w / B.r;
    V dp = {.5 * (u * u + v * v + w * w), -u, -v, 1, -w};
    dp = dp * gm;
    grad[i] = dp;
    double total = 0;
    for (int d = 0; d < G.D; d++) {
        int k = G.nb(i, d, -1), off = d * G.N;
        double f = (1 - mix) * (dt / G.h) * (2 / wt[G.pos(i, d) % 4]);
        if (k != i)
            total += f * max(0., dp.dot(P[off + k] - FS[off + k]));
        total += f * max(0., -dp.dot(P[off + i] - FS[off + i]));
    }
    double slack = kappa * max(0., U[i].p() - B.p());
    bound[i + G.N] = B.p() + slack;
    bound[i] = total > 0 ? min(1., slack / total) : 1.;
}
KERNEL void restrict_flux(V *U, const Grid *gg, V *P, V *FS, V *grad, double *bound, double *R,
                          double *S, int observe) {
    Grid G = *gg;
    int t = ID;
    if (t >= G.D * G.N)
        return;
    int d = t / G.N, i = t % G.N, k = G.nb(i, d, 1);
    if (k == i)
        return;
    V diff = P[t] - FS[t];
    if (diff.n() == 0.)
        return;
    if (observe)
        inc(S, 666);
    double alpha = 1.;
    if (grad[i].dot(diff) < 0)
        alpha = bound[i];
    if (grad[k].dot(diff) > 0)
        alpha = min(alpha, bound[k]);
    if (alpha >= 1)
        return;
    V h = FS[t] + diff * alpha;
    P[t] = h;
    V l = rot(U[i], d), r = rot(U[k], d);
    R[t] = (r.ent() - l.ent()).dot(rot(h, d)) - (r.u - l.u);
    if (observe) {
        inc(S, 664);
        inc(S, 667, 1 - alpha);
    }
}
KERNEL void capcheck(V *A, const Grid *gg, double *bound, double *S, int observe) {
    Grid G = *gg;
    int i = ID;
    if (i >= G.N)
        return;
    double p = bound[G.N + i];
    if (p < 0.)
        return;
    double e = max(0., (A[i].p() - p) / (1. + abs(p)));
    if (observe)
        high(S, 665, e);
    if (e > 1.e-12 || !isfinite(e))
        inc(S, 5);
}
