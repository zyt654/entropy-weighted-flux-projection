DEV V prim5(V x) { return {x.r, x.u / x.r, x.v / x.r, x.p(), x.w / x.r}; }
DEV V con5(V x) {
    return {x.r, x.r * x.u, x.r * x.v, x.e / gm + .5 * x.r * (x.u * x.u + x.v * x.v + x.w * x.w),
            x.r * x.w};
}
DEV V rec(V *U, Grid G, int i, int d, int s) {
    V y = prim5(U[i]), a = y - prim5(G.get(U, i, d, -1)), b = prim5(G.get(U, i, d, 1)) - y;
    for (int k = 0; k < 5; k++)
        if (a[k] * b[k] > 0)
            y[k] +=
                s * copysign(min(.75 * min(abs(a[k]), abs(b[k])), .25 * abs(a[k] + b[k])), a[k]);
    return con5(y);
}
KERNEL void fv(V *U, V *O, V *A, const Grid *gg, double dt, double mix, double *S) {
    Grid G = *gg;
    int i = ID;
    if (i >= G.N)
        return;
    V du = {};
    for (int d = 0; d < G.D; d++)
        for (int s = -1; s <= 1; s += 2) {
            int j = G.nb(i, d, s);
            V l = rot(rec(U, G, i, d, s), d),
              r = rot(i == j ? G.get(U, i, d, s) : rec(U, G, j, d, -s), d);
            if (i == j && d == 1 && (s == -1 || G.C == 3 || G.C == 5)) {
                r = l;
                r.u = -r.u;
            }
            V flux = rot((l.f() + r.f()) * (s * .5) - (r - l) * (.5 * sp(l, r)), d);
            if (i == j)
                for (int k = 0; k < 5; k++)
                    inc(S, 18 + k, -flux[k] * dt * .5 / G.h);
            du = du - flux;
        }
    V x = U[i] + du * (dt / G.h), y = x * (1 - mix) + O[i] * mix;
    A[i] = y;
    if (!(x.r > 0 && x.p() > 0 && y.r > 0 && y.p() > 0 && isfinite(y.n())))
        inc(S, 5);
    for (int d = 0; d < G.D; d++)
        high(S, 2, rot(y, d).speed());
    low(S, 0, min(x.r, y.r));
    low(S, 1, min(x.p(), y.p()));
}
