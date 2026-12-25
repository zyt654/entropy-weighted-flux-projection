#ifndef AST_ALT_FV_INCLUDED
#define AST_ALT_FV_INCLUDED
// Appended after fv.cu. Primitive MUSCL/van Leer + HLLC with an HLLE fallback.
// The storage order r, mx, my, E, mz is the same as in the solver.
DEV bool alt_valid(V a) { return a.r > 0. && a.p() > 0. && isfinite(a.n()); }
DEV V alt_reconstruct(V *U, Grid G, int i, int d, int side) {
    V center = prim5(U[i]);
    V a = center - prim5(G.get(U, i, d, -1));
    V b = prim5(G.get(U, i, d, 1)) - center;
    for (int k = 0; k < 5; ++k) {
        if ((a[k] > 0. && b[k] > 0.) || (a[k] < 0. && b[k] < 0.)) {
            double lo = min(abs(a[k]), abs(b[k]));
            double hi = max(abs(a[k]), abs(b[k]));
            center[k] += side * copysign(lo / (1. + lo / hi), a[k]);
        }
    }
    return con5(center);
}
DEV V alt_star(V U, double v, double p, double sk, double sm, double ps) {
    double inv = 1. / (sk - sm), ratio = (sk - v) * inv;
    return {U.r * ratio, U.r * ratio * sm, U.v * ratio, ((sk - v) * U.e - p * v + ps * sm) * inv,
            U.w * ratio};
}
DEV V alt_flux(V L, V R, double &speed, bool &fallback) {
    double pl = L.p(), pr = R.p();
    double vl = L.u / L.r, vr = R.u / R.r;
    double cl = sqrt(g * pl / L.r), cr = sqrt(g * pr / R.r);
    double sl = min(vl - cl, vr - cr), sr = max(vl + cl, vr + cr);
    speed = max(speed, max(-sl, sr));
    fallback = false;
    if (sl >= 0.)
        return L.f();
    if (sr <= 0.)
        return R.f();
    double al = L.r * (sl - vl), ar = R.r * (sr - vr);
    double sm = (pr - pl + al * vl - ar * vr) / (al - ar);
    double ps = .5 * (pl + al * (sm - vl) + pr + ar * (sm - vr));
    if (sl < sm && sm < sr && ps > 0. && isfinite(ps)) {
        V ls = alt_star(L, vl, pl, sl, sm, ps);
        V rs = alt_star(R, vr, pr, sr, sm, ps);
        if (alt_valid(ls) && alt_valid(rs)) {
            V f = sm >= 0. ? L.f() + (ls - L) * sl : R.f() + (rs - R) * sr;
            if (isfinite(f.n()))
                return f;
        }
    }
    fallback = true;
    return (L.f() * sr - R.f() * sl + (R - L) * (sl * sr)) * (1. / (sr - sl));
}
KERNEL void altfv(V *U, V *O, V *A, const Grid *gg, double dt, double mix, double *S) {
    Grid G = *gg;
    int i = ID;
    if (i >= G.N)
        return;
    V du = {};
    double speed = 0.;
    for (int d = 0; d < G.D; ++d)
        for (int s = -1; s <= 1; s += 2) {
            int j = G.nb(i, d, s);
            V a = rot(alt_reconstruct(U, G, i, d, s), d);
            V b = rot(i == j ? G.get(U, i, d, s) : alt_reconstruct(U, G, j, d, -s), d);
            if (i == j && d == 1 && s == -1) {
                b = a;
                b.u = -b.u;
            }
            if (!alt_valid(a) || !alt_valid(b)) {
                inc(S, 5);
                A[i] = U[i];
                return;
            }
            // Canonical left/right order on both visits to an interior face.
            bool fallback;
            V f = alt_flux(s > 0 ? a : b, s > 0 ? b : a, speed, fallback);
            if (fallback && (s > 0 || i == j))
                inc(S, 6);
            V flux = rot(f, d) * s;
            if (i == j)
                for (int k = 0; k < 5; ++k)
                    inc(S, 18 + k, -flux[k] * dt * .5 / G.h);
            du = du - flux;
        }
    V x = U[i] + du * (dt / G.h), y = x * (1. - mix) + O[i] * mix;
    A[i] = y;
    if (!alt_valid(x) || !alt_valid(y) || !isfinite(speed)) {
        inc(S, 5);
        return;
    }
    for (int d = 0; d < G.D; ++d)
        speed = max(speed, rot(y, d).speed());
    high(S, 2, speed);
    low(S, 0, min(x.r, y.r));
    low(S, 1, min(x.p(), y.p()));
}
#endif
