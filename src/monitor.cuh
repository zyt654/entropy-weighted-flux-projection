// Called only for attempted corrections, after the solver. Write counters only.
DEV void audit(Edge &e, double *s, int pos, int width, int method) {
    int zone = min(19, 20 * pos / width);
    s += zone * 32;
    inc(s, 0);
    if ((e.X - e.A).n() > 1e-28 * max(e.A.n(), 1e-30))
        inc(s, 1);
    if (e.status == 2)
        inc(s, 2);
    V a = e.un(e.A), b = e.un(e.X);
    V wa = e.whiten(e.A), wx = e.whiten(e.X), ws = e.whiten(e.S);
    double ta = wa.e * wa.e, tb = (wa.e - wx.e) * (wa.e - wx.e), raw = a.v * a.v,
           err = (a.v - b.v) * (a.v - b.v);
#ifdef THREE
    ta += wa.w * wa.w;
    tb += (wa.w - wx.w) * (wa.w - wx.w);
    raw += a.w * a.w;
    err += (a.w - b.w) * (a.w - b.w);
#endif
    inc(s, 3, ta);
    inc(s, 4, tb);
    inc(s, 5, raw * e.c * e.c);
    inc(s, 6, err * e.c * e.c);
    if (method == 3 || method >= 7 || method == 4) {
        double ts = (wa.e - ws.e) * (wa.e - ws.e);
#ifdef THREE
        ts += (wa.w - ws.w) * (wa.w - ws.w);
#endif
        inc(s, 7, ts);
    }
    for (int q = 0; q < 2; q++) {
        V d = q ? b : a;
        double t = q ? 1e-10 : 0;
        bool density = d.r < e.dn + t * (1 + abs(d.r)) || d.r > e.up - t * (1 + abs(d.r)),
             pressure = false, entropy = false;
        for (int j = 0; j < 2; j++) {
            V v = e.bar + d * (2 * j - 1);
            if (v.r <= e.rmin + t) {
                density = true;
                if (v.r <= 0)
                    continue;
            }
            double p = v.p(), eps = t * (1 + abs(p));
            pressure |= p <= e.pmin + eps;
            entropy |= e.k[j] > 0 && p <= e.k[j] * pow(v.r, g) + eps;
        }
        if (density)
            inc(s, 8 + 4 * q);
        if (pressure)
            inc(s, 9 + 4 * q);
        if (entropy)
            inc(s, 10 + 4 * q);
        if (e.h.dot(q ? e.X : e.A) > e.rhs - t * (1 + abs(e.rhs)))
            inc(s, 11 + 4 * q);
    }
    if (a.r < e.dn)
        inc(s, 16);
    if (a.r > e.up)
        inc(s, 17);
    inc(s, 18, ta > 1e-30 && tb < 1e-14 * ta ? 1. : 0.);
    inc(s, 19, ta > 1e-30 ? 1. : 0.);
    inc(s, 20, wa.v * wa.v);
    inc(s, 21, (wa.v - wx.v) * (wa.v - wx.v));
    inc(s, 22, e.c * e.c * a.u * a.u);
    inc(s, 23, e.c * e.c * (a.u - b.u) * (a.u - b.u));
    if (method == 3 || method >= 7 || method == 4) {
        inc(s, 24, e.cuts);
        inc(s, 25, e.fast);
        inc(s, 26, e.err);
        inc(s, 27, (e.X - e.A).n());
        inc(s, 28, (e.S - e.A).n());
        inc(s, 29, (e.X - e.S).n() <= 1e-24 * max(e.A.n(), 1e-40) ? 1. : 0.);
        inc(s, 30, (e.X - e.A).n() < (e.S - e.A).n() - 1e-12 * e.A.n() ? 1. : 0.);
        inc(s, 31, (wa.v - ws.v) * (wa.v - ws.v));
    }
}
