struct V {
    double r, u, v, e, w;
    DEV double &operator[](int i) { return i == 0 ? r : i == 1 ? u : i == 2 ? v : i == 3 ? e : w; }
    DEV V operator+(V b) const { return {r + b.r, u + b.u, v + b.v, e + b.e, w + b.w}; }
    DEV V operator-(V b) const { return {r - b.r, u - b.u, v - b.v, e - b.e, w - b.w}; }
    DEV V operator*(double s) const { return {r * s, u * s, v * s, e * s, w * s}; }
    DEV double dot(V b) const { return r * b.r + u * b.u + v * b.v + e * b.e + w * b.w; }
    DEV double n() const { return dot(*this); }
    DEV double p() const { return gm * (e - .5 * (u * u + v * v + w * w) / r); }
    DEV V f() const { return {u, u * u / r + p(), u * v / r, (e + p()) * u / r, u * w / r}; }
    DEV V ent() const {
        double b = r / p();
        return {(g - log(p()) + g * log(r)) / gm - .5 * b * (u * u + v * v + w * w) / (r * r),
                u / p(), v / p(), -b, w / p()};
    }
    DEV double speed() const { return abs(u / r) + sqrt(g * p() / r); }
};
struct Plane {
    V a;
    double b;
};
// Incremental active-set projection in a nested affine subspace.
struct Poly {
    Plane h[96];
    int m = 0;
    DEV void add(V a, double b) {
        double t = sqrt(a.n());
        if (t > 0)
            h[m++] = {a * (1 / t), max(0., b / t)};
    }
    V axes[5];
    DEV bool fast(V &x) {
        int i = -1;
        double t = 0;
        for (int j = 0; j < m; j++) {
            double r = h[j].a.dot(x) - h[j].b;
            if (r > t) {
                t = r;
                i = j;
            }
        }
        if (i < 0)
            return true;
        V a = h[i].a, y = x - a * t;
        int k = -1;
        double z = 0;
        for (int j = 0; j < m; j++)
            if (j != i) {
                double r = h[j].a.dot(y) - h[j].b;
                if (r > z) {
                    z = r;
                    k = j;
                }
            }
        if (k >= 0) {
            V b = h[k].a;
            double c = a.dot(b);
            if (1 - c * c < 1e-8)
                return false;
            double v = z / (1 - c * c), u = t - c * v;
            if (u < 0)
                return false;
            y = x - a * u - b * v;
        }
        for (int j = 0; j < m; j++)
            if (h[j].a.dot(y) > h[j].b + 1e-15 * sqrt(x.n()))
                return false;
        x = y;
        return true;
    }
    DEV bool project(int end, int depth, V &x) {
        V org[6];
        int stop[6], id[6];
        org[0] = x;
        stop[0] = end;
        id[0] = 0;
        while (true) {
            if (id[depth] >= stop[depth]) {
                if (!depth)
                    return true;
                --depth;
                continue;
            }
            int i = id[depth]++;
            V orig = org[depth];

            auto [a, b] = h[i];
            if (a.dot(x) <= b + 3e-15 * (sqrt(orig.n()) + sqrt(x.n())))
                continue;
            if (depth == 5)
                return false;
            V w = a;
            for (int k = 0; k < depth; k++)
                w = w - axes[k] * axes[k].dot(w);
            if (w.n() < 1e-23)
                return false;
            axes[depth] = w * (1 / sqrt(w.n()));
            x = orig - w * ((a.dot(orig) - b) / w.n());
            ++depth;
            org[depth] = x;
            stop[depth] = i;
            id[depth] = 0;
        }
        return true;
    }
};
struct Edge {
    int box = 0, identity = 0, fast = 0;
    double unit = 1;
    V rows[5];
    V target;

    V old[5];
    DEV V whiten(V x) {
        return {rows[0].dot(x), rows[1].dot(x), rows[2].dot(x), rows[3].dot(x), rows[4].dot(x)};
    }
    DEV void configure(int mode) {
        unit = base[0].r * base[0].r;
        target = A;
        for (int j = 0; j < 5; j++) {
            rows[j] = {};
            rows[j][j] = 1;
        }
        if (mode != 7)
            return;
        identity = 1;
        V raw = un(A);
        // Invert original state map column by column, including both tangents.
        for (int j = 0; j < 5; j++) {
            V l = {};
            l[j] = 1;
            double a = l.r / base[0].r, b = (l.u - base[0].u * a) / base[2].u;
            double t = l.v - base[0].v * a, w = l.w - base[0].w * a;
            double den = base[3].v * base[4].w - base[4].v * base[3].w;
            double f = (t * base[4].w - w * base[4].v) / den,
                   k = (w * base[3].v - t * base[3].w) / den;
            V col = {a,
                     (l.e - base[0].e * a - base[2].e * b - base[3].e * f - base[4].e * k) /
                         base[1].e,
                     b, f, k};
            for (int i = 0; i < 5; i++)
                rows[i][j] = col[i];
        }
        for (int i = 0; i < 5; i++) {
            old[i] = base[i];
            base[i] = {};
            base[i][i] = 1;
        }
        A = raw;
        h = ent;
    }
    DEV V clip(V y) {
        if (identity)
            y = whiten(y);
        V x = {};
        for (int j = 0; j < 5; j++) {
            y[j] = clamp(y[j], min(0., target[j]), max(0., target[j]));
            if (identity)
                x = x + old[j] * y[j];
        }
        return identity ? x : y;
    }
    DEV bool boxed(V y) {
        if (box == 2)
            return true;
        for (int i = 0; i < 5; i++) {
            double z = rows[i].dot(y), t = 1e-13 * (1 + sqrt(A.n())) * sqrt(rows[i].n());
            if (z < min(0., target[i]) - t || z > max(0., target[i]) + t)
                return false;
        }
        return true;
    }

    double dn = -1e300, up = 1e300;
    int reason = 0;
    double gap16 = 1;
    V bar, L, A, h, ent, base[5], X, S;
    double c, rmin, pmin, k[2], rhs, scale, err = 0;
    int cuts = 0, status = 0;
    DEV V vec(V b) {
        return {base[0].dot(b), base[1].dot(b), base[2].dot(b), base[3].dot(b), base[4].dot(b)};
    }
    DEV V un(V x) {
        return base[0] * x.r + base[1] * x.u + base[2] * x.v + base[3] * x.e + base[4] * x.w;
    }
    DEV void init(V l, V r, V a, double speed, double dr, double dp, double kl, double kr,
                  double angle) {
        c = speed;
        rmin = dr;
        pmin = dp;
        k[0] = kl;
        k[1] = kr;
        L = (l.f() + r.f() - (r - l) * c) * .5;
        bar = (l + r - (r.f() - l.f()) * (1 / c)) * .5;
        V t = (l + r) * .5;
        double d = sqrt(t.r), p = t.p(), u = t.u / t.r, v = t.v / t.r, w = t.w / t.r, z = sqrt(p);
        base[0] = {d, u * d, v * d, p / (gm * d) + .5 * (u * u + v * v + w * w) * d, w * d};
        base[1] = {0, 0, 0, p / (sqrt(gm) * d)};
        base[2] = {0, z, 0, u * z};
        base[3] = {0, 0, z, v * z};
        V b = a * (1 / c);
        A = {b.r / d,
             (gm * (b.e - u * b.u - v * b.v - w * b.w + .5 * (u * u + v * v + w * w) * b.r) / p -
              b.r / t.r) *
                 d / sqrt(gm),
             (b.u - u * b.r) / z, (b.v - v * b.r) / z};
        double t1 = A.e, t2 = (b.w - w * b.r) / z;
        double h0 = hypot(t1, t2), cs = angle < 0 ? (h0 ? t1 / h0 : 1) : cos(angle),
               sn = angle < 0 ? (h0 ? t2 / h0 : 0) : sin(angle);
        if (angle < -1 && h0 > 0) {
            double th = -angle * .017453292519943295, C = cos(th), S = sin(th), i = C * t1 + S * t2,
                   j = C * t2 - S * t1;
            cs = (C * i - S * j) / hypot(i, j);
            sn = (S * i + C * j) / hypot(i, j);
        }
        A.e = angle < 0 ? h0 : cs * t1 + sn * t2;
        A.w = angle < 0 ? 0 : cs * t2 - sn * t1;
        base[3] = {0, 0, z * cs, z * (v * cs + w * sn), z * sn};
        base[4] = {0, 0, -z * sn, z * (w * cs - v * sn), z * cs};
        ent = r.ent() - l.ent();
        h = vec(ent);
        rhs = ((r.u - l.u) - ent.dot(L)) / c;
        scale = max(1e-30, abs((r.u - l.u) / c) + sqrt(h.n()) * d);
        if (rhs < 0 && rhs >= -1.e-13 * scale)
            rhs = 0;
    }
    // return separating cut in whitened coordinates
    DEV bool ok(V x, bool entropy = true, Poly *poly = nullptr) {
        if (entropy && h.dot(x) > rhs) {
            if (poly)
                poly->add(h, rhs);
            return false;
        }
        V d = un(x);
        if (d.r < dn || d.r > up)
            return false;
        bool valid = true;
        for (int j = 0; j < 2; j++) {
            double s = 2 * j - 1;
            V a = bar + d * s;
            if (poly && a.r <= rmin * 1.01) {
                double z = bar.e / bar.r, E = (a.e - pmin / gm) / z,
                       D = hypot(E - a.r, sqrt(2 / z) * hypot(a.u, hypot(a.v, a.w)));
                if (D > E + a.r && D > 0) {
                    V w = vec(V{(a.r - E) / D - 1, 2 * a.u / (z * D), 2 * a.v / (z * D),
                                ((E - a.r) / D - 1) / z, 2 * a.w / (z * D)}) *
                          s;
                    poly->add(w, w.dot(x) - (D - E - a.r));
                    valid = false;
                    continue;
                }
            }
            if (!(a.r >= rmin)) {
                if (poly)
                    poly->add(vec({-s, 0, 0, 0}), bar.r - rmin);
                valid = false;
                continue;
            }
            double K = k[j] * pow(a.r, g), p = max(pmin, K);
            if (!(a.p() >= p)) {
                double u = a.u / a.r, v = a.v / a.r, w0 = a.w / a.r;
                V grad = {-.5 * (u * u + v * v + w0 * w0) + (K > pmin ? g * K / (gm * a.r) : 0), u,
                          v, -1, w0};
                V w = vec(grad) * s;
                if (poly) {
                    poly->add(w, w.dot(x) - (p - a.p()) / gm);
                    valid = false;
                    continue;
                }
                return false;
            }
        }
        return valid;
    }
    DEV V line(V x, V y) {
        if (ok(y))
            return y;
        double l = 0, r = 1;
        V z = x;
        for (int i = 0; i < 54; i++) {
            double m = (l + r) * .5;
            V t = x + (y - x) * m;
            if (ok(t)) {
                l = m;
                z = t;
            } else
                r = m;
        }
        return z;
    }
    DEV V solve(int method, int cap = 36) {
        if (ok(A)) {
            X = S = A;
            return un(X) * c;
        }
        if (!ok({})) {
            status = -1;
            return {};
        }
        status = 1;
        if (method == 2) {
            X = {};
            for (int i = 0; i < 5; i++) {
                V y = X;
                y[i] = A[i];
                X = line(X, y);
            }
            return un(X) * c;
        }
        S = line({}, A);
        X = S;
        if (method == 1)
            return un(X) * c;
        Poly p;
        if (box != 2)
            for (int i = 0; i < 5; i++) {
                V a = rows[i];
                p.add(a, max(0., target[i]));
                p.add(a * (-1), max(0., -target[i]));
            }
        p.add(h, rhs);
        p.add(vec({1, 0, 0, 0}), bar.r - rmin);
        p.add(vec({-1, 0, 0, 0}), bar.r - rmin);
        if (dn > -1e299 || up < 1e299) {
            p.add(vec({1, 0, 0, 0}), up);
            p.add(vec({-1, 0, 0, 0}), -dn);
        }
        int initial = p.m;
        double J = (S - A).n();
        err = 1;
        for (int n = 0; n <= cap; n++) {
            cuts = n;
            V y = A;
            if (n == 0 && p.fast(y))
                fast = 1;
            else if (!p.project(p.m, 0, y)) {
                reason = 1;
                break;
            }
            y = clip(y);
            if (dn > -1e299 || up < 1e299)
                y.r = clamp(y.r, dn / base[0].r, up / base[0].r);
            bool physical = ok(y, false);
            bool pass = physical && ok(y);
            V t = pass ? y : line({}, y);
            if (!physical) {
                int keep = initial;
                for (int j = initial; j < p.m; j++)
                    if (p.h[j].a.dot(y) >= p.h[j].b - 1e-8 * sqrt(A.n()))
                        p.h[keep++] = p.h[j];
                p.m = keep;
                V w = y;
                if ((bar - un(y)).r < bar.r * 1e-4 || (bar + un(y)).r < bar.r * 1e-4) {
                    double lo = 0, hi = 1;
                    for (int j = 0; j < 32; j++) {
                        double z = (lo + hi) * .5;
                        if (ok(y * z, false))
                            lo = z;
                        else
                            hi = z;
                    }
                    w = y * hi;
                }
                ok(w, false, &p);
            }
            t = clip(t);
            V q = S - t;
            if (q.n() > 0)
                t = t + q * clamp((A - t).dot(q) / q.n(), 0., 1.);
            if (!ok(t))
                t = line({}, t);
            double D = (t - A).n(), den = max(A.n(), 1e-80);
            if (ok(t) && (!identity || boxed(t)) && D < J && (A - t).dot(S - t) <= 1e-14 * den) {
                X = t;
                J = D;
            }
            err = max(0., J - (y - A).n()) / den;
            if (n <= 16)
                gap16 = err;
            if (err < 5e-12 || physical) {
                reason = 2;
                break;
            }
        }
        if (err > 1e-8 || !ok(X)) {
            if (err * max(A.n(), 1e-80) <= 256 * 2.220446049250313e-16 * unit && ok(X)) {
                status = 3;
                return un(X) * c;
            }
            X = S;
            status = 2;
            // Retry only failures. Feasible upper bound versus a dual lower bound.
            double tol = 1e-8 * A.n() + 64 * 2.220446049250313e-16 * unit;
            double best = (S - A).n(), lb = 0, mu[96] = {};
            V y = A;
            if (best <= tol) {
                err = best / max(A.n(), 1e-80);
                status = 3;
                return un(S) * c;
            }
            for (int q = 0; q < 16 && p.m < 90; q++) {
                for (int j = 0; j < p.m; j++) {
                    auto [a, b] = p.h[j];
                    double z = max(-mu[j], a.dot(y) - b);
                    mu[j] += z;
                    y = y - a * z;
                }
                if (q % 4 != 3)
                    continue;
                V d = {};
                double cost = 0;
                for (int j = 0; j < p.m; j++) {
                    d = d + p.h[j].a * mu[j];
                    cost += mu[j] * p.h[j].b;
                }
                y = A - d;
                lb = max(lb, 2 * (d.dot(A) - cost) - d.n());
                V z = y;
                z = clip(z);
                z.r = clamp(z.r, dn / base[0].r, up / base[0].r);
                if (!ok(z, false))
                    ok(z, false, &p);
                V t = line({}, z);
                double obj = (t - A).n();
                if (obj < best && ok(t) && (!identity || boxed(t)) &&
                    (A - t).dot(S - t) <= 1e-14 * A.n()) {
                    best = obj;
                    X = t;
                }
                if (best - lb <= tol && ok(X)) {
                    err = max(0., best - lb) / max(A.n(), 1e-80);
                    status = 4;
                    return un(X) * c;
                }
            }
            X = S;
            err = (S - A).n() / max(A.n(), 1e-80);
        }
        return un(X) * c;
    }
};
