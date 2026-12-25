__device__ __constant__ double wt[4] = {1. / 6, 5. / 6, 5. / 6, 1. / 6},
                               xi[4] = {-1, -.4472135954999579, .4472135954999579, 1};
DEV double Q(int i, int j) {
    double f = 1 / (xi[j] - xi[i]);
    for (int b = 0; b < 4; b++)
        if (b != j && b != i)
            f *= (xi[i] - xi[b]) / (xi[j] - xi[b]);
    return 2 * wt[i] * f;
}
DEV V rot(V x, int d) {
    if (d) {
        double a = x.u;
        x.u = x[d == 1 ? 2 : 4];
        x[d == 1 ? 2 : 4] = a;
    }
    return x;
}
DEV double lm(double a, double b) {
    double s = (a - b) / (a + b);
    return abs(s) < 1e-5 ? .5 * (a + b) * (1 - s * s / 3) : (b - a) / (log(b) - log(a));
}
DEV V ec(V a, V b) {
    double p = a.p(), q = b.p(), u = a.u / a.r, v = a.v / a.r, w = a.w / a.r, x = b.u / b.r,
           y = b.v / b.r, z = b.w / b.r, f = lm(a.r, b.r) * (u + x) * .5;
    return {f, .5 * (f * (u + x) + p + q), .5 * f * (v + y),
            f * (1 / (gm * lm(a.r / p, b.r / q)) + .5 * (u * x + v * y + w * z)) +
                .5 * (p * x + q * u),
            .5 * f * (w + z)};
}
DEV double sp(V a, V b) { return max(a.speed(), b.speed()); }
DEV V lowf(V a, V b) { return (a.f() + b.f()) * .5 - (b - a) * sp(a, b); }
struct Grid {
    int W, H, N, D, C;
    double h, pout;
    V *init;
    DEV int stride(int d) { return d == 0 ? 1 : d == 1 ? W : W * H; }
    DEV int len(int d) { return d == 0 ? W : H; }
    DEV int pos(int i, int d) { return i / stride(d) % len(d); }
    DEV int nb(int i, int d, int s) {
        int j = pos(i, d) + s;
        if (j < 0 || j >= len(d)) {
            // Ring only: periodic y,z. Shared DG flux and FV reconstruction use the same adjacency.
            if (C == 0 || d == 2 || (C == 2 && d == 1))
                return i - s * (len(d) - 1) * stride(d);
            return i;
        }
        return i + s * stride(d);
    }
    DEV V get(V *U, int i, int d, int s) {
        int k = nb(i, d, s);
        V a = U[k];
        if (i != k)
            return a;
        if (d == 0 && s < 0)
            return init[i];
        if (d == 1 && s > 0 && C != 3 && C != 5)
            return init[i];
        if (d == 1 && (s < 0 || C == 3 || C == 5)) {
            a.v = -a.v;
            return a;
        }
        if (d == 0 && s > 0 && (C == 2 || C == 3)) {
            // one imposed static pressure at the subsonic exit, outgoing R+ and entropy
            double p = a.p(), cs = sqrt(g * p / a.r), u = a.u / a.r;
            if (u < cs) {
                double r = a.r * pow(pout / p, 1 / g), v = a.v / a.r, w = a.w / a.r;
                double un = u + 2 * (cs - sqrt(g * pout / r)) / gm;
                return {r, r * un, r * v, pout / gm + .5 * r * (un * un + v * v + w * w), r * w};
            }
        }
        return a;
    }
};
DEV V leftface(V x, V y, Grid G, int d) {
    if (G.C == 4 && d == 1)
        return (x.f() + y.f()) * .5 - (y - x) * (1.25 * sp(x, y));
    return lowf(x, y);
}
struct B {
    double lo, hi, k;
    int mark;
    double alpha;
};
KERNEL void sense(V *U, const Grid *gg, int *M) {
    Grid G = *gg;
    int i = ID;
    if (i >= G.N)
        return;
    bool mark = false;
    for (int d = 0; d < G.D; d++) {
        int j = G.pos(i, d) % 4, b = i - j * G.stride(d);
        double a = 0, z = 0, p = 0, q = 0;
        for (int k = 0; k < 4; k++) {
            V x = U[b + k * G.stride(d)];
            double r = xi[k], w = wt[k], l = w * r * (5 * r * r - 3) * .5;
            a += l * x.r;
            z += w * x.r * x.r;
            p += l * x.p();
            q += w * x.p() * x.p();
        }
        mark |= 1.5 * a * a > z / 81 || 1.5 * p * p > q / 81;
        if (j == 0 || j == 3) {
            V x = rot(U[i], d), y = rot(G.get(U, i, d, j ? 1 : -1), d),
              v = x * (1 / x.r) - y * (1 / y.r);
            // The physical jump sensor sees the same resolution in all duct lengths.
            double m = ((G.C == 3 || G.C == 5) && d == 0 ? 2 * G.H : G.len(d)) / 4;
            mark |= max(max(abs(x.r - y.r) / (x.r + y.r), abs(x.p() - y.p()) / (x.p() + y.p())),
                        sqrt(v.u * v.u + v.v * v.v + v.w * v.w) / (x.speed() + y.speed())) >
                    1 / (m * m);
        }
    }
    if (mark)
        atomicExch(
            M + (i % G.W / 4 + (i / G.W % G.H / 4 + i / (G.W * G.H) / 4 * (G.H / 4)) * (G.W / 4)),
            1);
}
DEV int cell(Grid G, int i) {
    return i % G.W / 4 + (i / G.W % G.H / 4 + i / (G.W * G.H) / 4 * (G.H / 4)) * (G.W / 4);
}
KERNEL void bounds(V *U, const Grid *gg, int *M, B *T, double *S, int method, double *blend) {
    Grid G = *gg;
    int i = ID;
    if (i >= G.N)
        return;
    V x = U[i];
    B b = {x.r, x.r, log(x.p()) - g * log(x.r), M[cell(G, i)]};
    double cfl = 0, al = method == 6 ? blend[cell(G, i)] : 0;
    for (int d = 0; d < G.D; d++)
        for (int s = -1; s <= 1; s += 2) {
            int j = G.pos(i, d) % 4;
            V l = rot(x, d), r = rot(G.get(U, i, d, s), d);
            double c = 2 * sp(l, r) *
                       ((G.C == 4 && d == 1 && s < 0 && G.pos(i, d) == 0) ? 1.25 : 1.),
                   a = .5 * (l.r + r.r - s * (r.u - l.u) * (1 / c));
            cfl += 2 * c / wt[j];
            b.lo = min(b.lo, min(a, r.r));
            b.hi = max(b.hi, max(a, r.r));
            b.k = min(b.k, log(r.p()) - g * log(r.r));
            int other = cell(G, G.nb(i + ((s < 0 ? 0 : 3) - j) * G.stride(d), d, s));
            b.mark |= M[other];
            if (method == 6)
                al = max(al, .5 * blend[other]);
        }
    b.alpha = al;
    if (method == 9)
        b.mark = 0;
    b.k = b.mark ? exp(b.k - 2e-13) : 0;
    T[i] = b;
    high(S, 2, cfl);
}
KERNEL void edges(V *U, const Grid *gg, B *T, V *F, double *R, int method, double angle, double *S,
                  int observe, V *FS, double *trace) {
    Grid G = *gg;
    int tid = ID;
    if (tid >= G.N * G.D)
        return;
    int d = tid / G.N, q = tid % G.N, j = q % 4, str = G.stride(d),
        i = q / 4 % str + (q / 4 / str * 4 + j) * str, b = i - j * str, k = G.nb(i, d, 1);
    V l = rot(U[i], d), r = rot(G.get(U, i, d, 1), d), L = lowf(l, r), h = {};
    double c = 2 * sp(l, r);
    if (j == 3)
        h = i == k ? L : ec(l, r) - (r - l) * (.25 * c);
    else
        for (int a = 0; a <= j; a++)
            for (int m = j + 1; m < 4; m++)
                h = h + ec(rot(U[b + a * str], d), rot(U[b + m * str], d)) * Q(a, m);
    if (method == -1) {
        F[d * G.N + i] = rot(h, d);
        R[d * G.N + i] = (r.ent() - l.ent()).dot(h) - (r.u - l.u);
        return;
    }
    if (method == 6) {
        if (j < 3) {
            double a = T[i].alpha;
            h = h * (1 - a) + (ec(l, r) - (r - l) * (.25 * c)) * a;
            if (observe && a > 0) {
                inc(S, 7);
                inc(S, 9, a);
            }
        }
        F[d * G.N + i] = rot(h, d);
        R[d * G.N + i] = (r.ent() - l.ent()).dot(h) - (r.u - l.u);
        return;
    }
    Edge e;
    auto x = T[i], y = T[k];
    e.init(l, r, h - L, c, 1e-15, 1e-15, x.k, y.k, method == 8 ? 0. : angle);
    if (j == 3)
        e.rhs = max(0., e.h.dot(e.A) + max(0., .25 * e.ent.dot(r - l)));
    double z = e.bar.r;
    e.dn = max(x.mark ? z - x.hi : -1e300, y.mark ? y.lo - z : -1e300);
    e.up = min(x.mark ? z - x.lo : 1e300, y.mark ? y.hi - z : 1e300);
    if (i != k && !e.ok({}, false)) {
        if (e.bar.p() > 1e-15 &&
            max(x.k, y.k) * pow(z, g) - e.bar.p() <= 128 * 2.23e-16 * e.bar.e) {
            double t = e.bar.p() / pow(z, g) * (1 - 1e-14);
            e.k[0] = min(t, x.k);
            e.k[1] = min(t, y.k);
        }
        if (!e.ok({}, false)) {
            inc(S, 5);
            printf("low %d %g %g %g %g\n", tid, e.dn, e.up, e.bar.p(), max(x.k, y.k) * pow(z, g));
        }
    }
    bool bad = j < 3 && !e.ok(e.A, false);
#ifdef HOST
    if (probe_pass) {
        if (bad)
            mask_cpu[tid / 4] |= 1u;
        return;
    }
    unsigned bits = mask_cpu[tid / 4];
#else
    unsigned bits = __ballot_sync(0xffffffffu, bad);
#endif
    bool limit = bits & (15u << (threadIdx.x % 32 / 4 * 4));
    if (observe && j == 0 && limit)
        inc(S, 6);
    V scalar = h;
    bool solved = false;
    if (method == 5) {
        // Physical alpha caps, then separate per-element/per-direction LP (eq. 46).
        double alpha = 1;
        if (j < 3)
            e.rhs = 1e100;
        if (k != i && !e.ok(e.A)) {
            V v = e.line({}, e.A);
            alpha = e.A.n() > 0 ? clamp(v.dot(e.A) / e.A.n(), 0., 1.) : 1;
            if (j == 3)
                h = L + e.un(v) * c;
        }
        int slot = d * G.N + i, ns = G.N * G.D;
        double wt0 = 1;
        for (int l = 0; l < G.D; l++)
            if (l != d)
                wt0 *= wt[G.pos(i, l) % 4] * .5;
        R[slot + ns + 2 * G.N] = alpha;
        R[slot + 2 * ns + 2 * G.N] = wt0 * e.ent.dot(h - L);
        R[slot + 3 * ns + 2 * G.N] = wt0 * ((r.u - l.u) - e.ent.dot(L));
        if (observe && j == 3 && alpha < 1 - 1e-14)
            inc(S, 7);
    } else if (i != k && (j == 3 || limit || method == 4) && !e.ok(e.A)) {
        if (e.rhs < 0 && e.rhs >= -1e-13 * (1 + abs(l.u) + abs(r.u)) / c)
            e.rhs = 0;
        e.configure(method);
        V Y = e.solve(method >= 3 ? 3 : method);
        h = L + Y;
        solved = true;
        if (method >= 10) {
            scalar = L + e.un(e.S) * c;
            if (!e.ok(e.S) || !e.boxed(e.S))
                inc(S, 5);
        }
        if (observe) {
            inc(S, 7);
            audit(e, S + 23, i % G.W, G.W, method);
        }
        if (e.status < 0 || !e.ok(e.X) || !e.boxed(e.X)) {
            inc(S, 5);
            printf("solve %d %d %g %g %g\n", tid, e.status, e.rhs, e.dn, e.up);
        }
        if (observe && e.status == 2)
            inc(S, 8);
        if (method >= 3) {
            V a = e.A - e.X, s = e.A - e.S;
            if (observe) {
                inc(S, 9, e.A.e * e.A.e + e.A.w * e.A.w);
                inc(S, 10, a.e * a.e + a.w * a.w);
                inc(S, 11, s.e * s.e + s.w * s.w);
                inc(S, 12, e.A.v * e.A.v);
                inc(S, 13, a.v * a.v);
                inc(S, 14, s.v * s.v);
            }
            if ((e.X - e.A).n() > (e.S - e.A).n() + 1e-10 * max(1., e.A.n()))
                inc(S, 15);
        }
    }
    if (method >= 10)
        FS[d * G.N + i] = rot(scalar, d);
    if (method == 11) {
        double *a = trace + 12 * (d * G.N + i);
        a[0] = bad;
        a[1] = limit;
        a[2] = solved;
        a[3] = e.status;
        a[4] = x.mark;
        a[5] = y.mark;
        a[6] = !e.ok(e.A, false);
        a[7] = e.h.dot(e.A) > e.rhs;
        V v = e.un(e.A);
        a[8] = (v.r < e.dn || v.r > e.up);
        a[9] = 0;
        a[10] = 0;
        for (int t = 0; t < 2; t++) {
            V p = e.bar + v * (2 * t - 1);
            if (p.r <= e.rmin || p.p() <= e.pmin)
                a[9] = 1;
            if (p.r > 0 && e.k[t] > 0 && p.p() < e.k[t] * pow(p.r, g))
                a[10] = 1;
        }
        a[11] = e.cuts;
    }
    F[d * G.N + i] = rot(h, d);
    R[d * G.N + i] = e.ent.dot(h) - (r.u - l.u);
}
DEV int cellnode(Grid G, int t, int k) {
    return (t % (G.W / 4) * 4 + k % 4) + G.W * (t / (G.W / 4) % (G.H / 4) * 4 + k / 4 % 4) +
           G.W * G.H * (t / (G.W / 4) / (G.H / 4) * 4 + k / 16);
}
// Lin-Chan directional continuous knapsack with deterministic ties, positive costs first by ascending value.
KERNEL void greedy(V *U, const Grid *gg, V *F, double *R, double *S, int observe) {
    Grid G = *gg;
    int tid = ID, ns = G.N * G.D;
    if (tid >= ns)
        return;
    int d = tid / G.N, i = tid % G.N, off = d * G.N;
    if (G.pos(i, d) % 4 == 3)
        return;
    int t = cell(G, i);
    double *cap = R + ns + 2 * G.N + off, *cost = cap + ns, *budget = cost + ns;
    double a = cap[i], p = cost[i], avail = 0, used = 0;
    if (p > 0)
        for (int m = 0; m < (G.D == 3 ? 64 : 16); m++) {
            int k = cellnode(G, t, m);
            if (G.pos(k, d) % 4 == 3)
                continue;
            double c = cost[k];
            avail += budget[k] - min(c, 0.) * cap[k];
            if (c > 0 && (c < p || (c == p && k < i)))
                used += c * cap[k];
        }
    if (p > 0)
        a = min(a, max(0., avail - used) / p);
    V l = rot(U[i], d), r = rot(U[i + G.stride(d)], d), lo = lowf(l, r);
    V h = lo + (rot(F[off + i], d) - lo) * a;
    if (observe && a < 1 - 1e-14)
        inc(S, 7);
    F[off + i] = rot(h, d);
    R[off + i] = (r.ent() - l.ent()).dot(h) - (r.u - l.u);
}
DEV double basis(int k, int j) {
    double x = xi[j];
    return k == 0 ? 1 : k == 1 ? x : k == 2 ? 1.5 * x * x - .5 : .5 * x * (5 * x * x - 3);
}
KERNEL void modal(V *U, const Grid *gg, double *M, double t_scale, double alpha_max) {
    Grid G = *gg;
    int t = ID, num = G.D == 3 ? 64 : 16;
    if (t >= G.N / num)
        return;
    double E[4] = {};
    for (int l = 0; l < num; l++) {
        double v = 0, n = 0;
        int deg = max(l % 4, max(l / 4 % 4, l / 16));
        for (int k = 0; k < num; k++) {
            V a = U[cellnode(G, t, k)];
            double b = 1, w = 1;
            for (int d = 0; d < G.D; d++) {
                int f = 1 << (2 * d), j = k / f % 4;
                b *= basis(l / f % 4, j);
                w *= wt[j];
            }
            v += w * b * a.r * a.p();
            n += b * b * w;
        }
        E[deg] += v * v / (n * n);
    }
    double z = E[0] + E[1] + E[2], T = t_scale * (.5 * pow(10., -1.8 * sqrt(2.)));
    double y = max(E[3] / (z + E[3]), E[2] / max(z, 1e-300)),
           a = 1 / (1 + exp(-log(9999.) * (y / T - 1)));
    M[t] = a < .001 ? 0 : min(alpha_max, a);
}
KERNEL void update(V *U, V *O, V *A, const Grid *gg, V *F, double *R, double dt, double mix,
                   double *S, int observe) {
    Grid G = *gg;
    int i = ID;
    if (i >= G.N)
        return;
    V du = {};
    double ent = 0, scale = 0;
    double mass = 1;
    for (int k = 0; k < G.D; k++)
        mass *= wt[G.pos(i, k) % 4] * .5;
    for (int d = 0; d < G.D; d++) {
        int k = G.nb(i, d, -1), j = G.pos(i, d) % 4, off = d * G.N;
        V l = F[off + k];
        double left = R[off + k];
        if (k == i) {
            V x = rot(G.get(U, i, d, -1), d), y = rot(U[i], d), f = leftface(x, y, G, d);
            l = rot(f, d);
            left = (y.ent() - x.ent()).dot(f) - (y.u - x.u);
        }
        double w = 2 / wt[j];
        if (observe && (k == i || G.nb(i, d, 1) == i)) {
            V flux = k == i ? l : F[off + i] * (-1);
            for (int q = 0; q < 5; q++)
                inc(S, 18 + q, flux[q] * w * mass * dt / G.h * (mix == 1. / 3 ? 2. / 3 : 1. / 6));
        }
        du = du + (l - F[off + i]) * w;
        double a = .5 * w * (left + R[off + i]);
        ent += a;
        scale += .5 * w * (abs(left) + abs(R[off + i]));
    }

    R[G.D * G.N + i] = ent * mass;
    R[(G.D + 1) * G.N + i] = scale * mass;
    V x = U[i] + du * (dt / G.h), y = x * (1 - mix) + O[i] * mix;
    A[i] = y;
    if (!(x.r > 0 && x.p() > 0 && y.r > 0 && y.p() > 0 && isfinite(y.n())))
        inc(S, 5);
    low(S, 0, min(x.r, y.r));
    low(S, 1, min(x.p(), y.p()));
}
KERNEL void entropy(const Grid *gg, double *R, double *S, int observe) {
    Grid G = *gg;
    int t = ID;
    if (t >= G.N / (G.D == 2 ? 16 : 64))
        return;
    int i = (t % (G.W / 4)) * 4 + 4 * G.W * (t / (G.W / 4) % (G.H / 4)) +
            4 * G.W * G.H * (t / (G.W / 4) / (G.H / 4));
    double v = 0, s = 0;
    for (int k = 0; k < (G.D == 2 ? 16 : 64); k++) {
        int j = i + k % 4 + k / 4 % 4 * G.W + k / 16 * G.W * G.H;
        v += R[G.D * G.N + j];
        s += R[(G.D + 1) * G.N + j];
    }
    double e = v / (1 + s);
    if (!isfinite(e) || e > 1e-9)
        inc(S, 16);
    if (observe)
        high(S, 17, max(0., e));
}
