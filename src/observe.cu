// Read-only on solver memory. Periodic, two-dimensional Euler trajectories.
// Edge t=d*N+i connects i to nb(i,d,+1). Both coincident traces are retained.
constexpr double obs_eps = 1.4210854715202004e-14; // 64 eps64
DEV void obs_best(double z, int edge, double &best, int &id) {
    if (z > best || (z == best && edge < id)) {
        best = z;
        id = edge;
    }
}
DEV void obs_reduce(double z, int t, double *out, int *ids) {
    __shared__ double v[128];
    __shared__ int ind[128];
    int j = threadIdx.x;
    v[j] = z;
    ind[j] = t;
    __syncthreads();
    for (int s = 64; s; s /= 2) {
        if (j < s)
            obs_best(v[j + s], ind[j + s], v[j], ind[j]);
        __syncthreads();
    }
    if (!j) {
        out[blockIdx.x] = v[0];
        ids[blockIdx.x] = ind[0];
    }
}
KERNEL void obs_sensor(const Grid *gg, V *U, double *out, int *ids, int *hits) {
    Grid g0 = *gg;
    int t = ID;
    double z = -1.;
    if (t < g0.N * 2) {
        int d = t / g0.N, i = t % g0.N, k = g0.nb(i, d, 1);
        V l = rot(U[i], d), r = rot(U[k], d);
        double p = l.p(), q = r.p(), a = sqrt(g * p / l.r) + sqrt(g * q / r.r),
               du = l.u / l.r - r.u / r.r;
        z = min((abs(p - q) / (p + q)) / .08, (max(0., du) / a) / .02);
        if (abs(p - q) > .08 * (p + q) && du > .02 * a)
            atomicAdd(hits, 1);
    }
    obs_reduce(z, t, out, ids);
}
KERNEL void obs_final(const double *block_max, const int *block_id, int count, double *out,
                      int *eid) {
    double m = -1.;
    int t = 2147483647;
    for (int j = threadIdx.x; j < count; j += 128)
        obs_best(block_max[j], block_id[j], m, t);
    obs_reduce(m, t, out, eid);
}
KERNEL void obs_marks(const Grid *gg, const int *M, const int *phys, double *log0) {
    Grid G = *gg;
    int c = ID, n = G.W / 4;
    if (c >= G.N / 16)
        return;
    int x = c % n, y = c / n;
    if (M[c])
        inc(log0, 1);
    if (phys[c])
        inc(log0, 2);
    if (M[c] || M[y * n + (x + n - 1) % n] || M[y * n + (x + 1) % n] ||
        M[(y + n - 1) % n * n + x] || M[(y + 1) % n * n + x])
        inc(log0, 3);
}
// Stage values are evaluated in the same operation order as in update().
DEV V obs_stage(Grid G, V *U, V *O, V *F, int i, double dt, double mix) {
    V du = {};
    for (int d = 0; d < 2; d++) {
        int k = G.nb(i, d, -1), off = d * G.N;
        du = du + (F[off + k] - F[off + i]) * (2 / wt[G.pos(i, d) % 4]);
    }
    return (U[i] + du * (dt / G.h)) * (1 - mix) + O[i] * mix;
}
KERNEL void obs_nodes(const Grid *gg, V *U, V *O, V *A, V *P, V *FS, V *FG, V *grad, double *bound,
                      double dt, double mix, double *log0, int *ok) {
    Grid G = *gg;
    int i = ID;
    if (i >= G.N)
        return;
    double cap = bound[i + G.N];
    bool active = cap >= 0.;
    ok[i] = 1;
    // An inactive node can still feel its neighbour's restriction on the shared edge.
    if (!active) {
        bool near = false;
        for (int d = 0; d < 2; d++)
            near |= (bound[G.N + G.nb(i, d, -1)] >= 0. || bound[G.N + G.nb(i, d, 1)] >= 0.);
        if (!near)
            return;
    }
    V p = obs_stage(G, U, O, P, i, dt, mix), q = obs_stage(G, U, O, FG, i, dt, mix);
    if (!(p.r > 0 && q.r > 0 && A[i].r > 0)) {
        inc(log0, 4);
        ok[i] = 0;
        return;
    }
    double pp = p.p(), qp = q.p(), ap = A[i].p();
    if (!(isfinite(pp) && isfinite(qp) && isfinite(ap))) {
        inc(log0, 4);
        ok[i] = 0;
        return;
    }
    high(log0, 5, sqrt((q - p).n()));
    high(log0, 6, abs(qp - pp));
    if (!active)
        return;
    double scale = 1. + abs(cap);
    high(log0, 7, max(0., (ap - cap) / scale));
    high(log0, 8, max(0., (qp - cap) / scale));
    if (pp > cap) {
        ok[i] = 0;
        inc(log0, 9);
    }
    high(log0, 10, max(0., pp - cap));
    high(log0, 11, max(0., cap - pp));
    double T = 0., net = 0.;
    for (int d = 0; d < 2; d++) {
        int k = G.nb(i, d, -1), off = d * G.N;
        double f = (1 - mix) * (dt / G.h) * (2 / wt[G.pos(i, d) % 4]);
        double li = grad[i].dot(P[off + k] - FS[off + k]),
               lo = -grad[i].dot(P[off + i] - FS[off + i]);
        T += f * max(0., li);
        T += f * max(0., lo);
        net += f * li;
        net += f * lo;
    }
    if (!(T > 0.))
        return;
    V B = obs_stage(G, U, O, FS, i, dt, mix);
    if (!(B.r > 0.)) {
        inc(log0, 4);
        return;
    }
    // Do not subtract close cap and p(B) to infer exact zero.
    double budget0 = .5 * max(0., U[i].p() - B.p());
    double tol = obs_eps * max(1., max(abs(U[i].p()), abs(B.p())));
    inc(log0, 12);
    if (budget0 == 0.)
        inc(log0, 13);
    else if (budget0 <= tol)
        inc(log0, 14);
    inc(log0, 15, T);
    inc(log0, 16, net);
    inc(log0, 17, budget0);
    if (T > tol) {
        double cancellation = 1. - max(0., net) / T;
        inc(log0, 18);
        inc(log0, 19, cancellation);
        high(log0, 20, max(0., cancellation));
    }
    if (bound[i] < 1. && ok[i])
        inc(log0, 21);
    if (bound[i] != min(1., budget0 / T) || cap != B.p() + budget0)
        inc(log0, 22);
}
KERNEL void obs_edges(const Grid *gg, V *P, V *FS, V *FG, V *grad, double *bound, int *ok,
                      double *log0, int *ids, int *count) {
    Grid G = *gg;
    int t = ID;
    if (t >= 2 * G.N)
        return;
    int i = t % G.N, k = G.nb(i, t / G.N, 1);
    V diff = P[t] - FS[t];
    if (diff.n() == 0.)
        return;
    double l = grad[i].dot(diff) < 0 ? bound[i] : 1.;
    double r = grad[k].dot(diff) > 0 ? bound[k] : 1.;
    double theta = min(l, r);
    if (theta >= 1.)
        return;
    inc(log0, 23);
    if (theta == 0.)
        inc(log0, 24);
    inc(log0, 25, 1. - theta);
    double err = 0., scale = 1.;
    for (int j = 0; j < 5; j++) {
        err = max(err, abs(P[t][j] - FG[t][j]));
        scale = max(scale, abs(P[t][j]));
    }
    high(log0, 26, err);
    if (err > obs_eps * scale) {
        ids[atomicAdd(count, 1)] = t;
        inc(log0, l < r ? 27 : l > r ? 28 : 29);
        if (ok[i] && ok[k])
            inc(log0, 30);
        if (l < 1. && ok[i])
            inc(log0, 31);
        if (r < 1. && ok[k])
            inc(log0, 32);
    }
}
KERNEL void obs_pack(const int *counts, double *log0) {
    if (threadIdx.x < 3)
        log0[33 + threadIdx.x] = counts[threadIdx.x];
}
