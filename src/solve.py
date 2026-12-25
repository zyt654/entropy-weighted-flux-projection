"""FP64 integration of conservative states ordered as [rho, mx, my, E, mz]."""
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from cases import check, coord, digest, initial
from gpu import cp, module
from records import release_id

here = Path(__file__).resolve().parent


@lru_cache(None)
def kernels():
    src = "#define THREE\n" + "\n".join(
        (here / f).read_text()
        for f in [
            "pre.cuh",
            "common_math.h",
            "five.h",
            "monitor.cuh",
            "extra.cu",
            "fv.cu",
            "altfv.cu",
            "guard.cu",
        ]
    )
    mod = module(src)
    return {
        k: mod.get_function(k)
        for k in "sense bounds edges update entropy greedy modal fv altfv compression budget restrict_flux capcheck".split()
    }


def quad(j):
    if j.fv:
        return 1.0
    w = 1.0
    for d, n in enumerate(j.shape[:-1]):
        mask = [1] * j.c.D
        mask[d] = n
        w = w * (np.tile([1, 5, 5, 1], n // 4).reshape(mask) / 12)
    return w


def probe_index(j):
    a = coord(j.n, j.fv)
    c = j.c
    xyz = []
    for x in [0.75, 0.97, 1.03, 1.15, 1.3, 1.48]:
        yc = float(c.y(min(1, x)))
        for z in c.centers:
            for y in [yc - c.R, yc, yc + c.R]:
                xyz.append([x, y, z][: c.D])
    axes = [np.r_[a, 1 + a], a, a][: c.D]
    ids = np.array([[np.argmin(abs(line - z)) for z, line in zip(pt, axes)] for pt in xyz])
    return np.ravel_multi_index(ids.T[::-1], j.shape[:-1]), np.stack(
        [l[i] for i, l in zip(ids.T, axes)], axis=1
    )


def atomic(path, **kv):
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez(f, **kv)
    tmp.replace(path)


def solve(j, out, smoke=0, observe=True, interrupt=0):
    check(observe or smoke, "observe=0 reserved for benchmark and short validation")
    K = kernels()
    out.mkdir(exist_ok=True, parents=True)
    c = j.c
    D = c.D
    n = j.n
    fv = j.fv
    h = 1 / n
    init = initial(j)
    H = j.hnodes
    N = 2 * H**D
    nc = 2 * n**D
    fixed = cp.asarray(init)
    u = fixed.copy()
    o = cp.empty_like(u)
    a = cp.empty_like(u)
    m = j.kernel
    check(m != 11, "trace requires replay diagnostic")
    grid = np.zeros(1, dtype=np.dtype("i4,i4,i4,i4,i4,f8,f8,u8", align=True))
    grid[0] = (2 * H, H, N, D, j.bc, h, c.jmp[1], fixed.data.ptr)
    assert grid.itemsize == 48
    G = cp.asarray(grid.view("u1"))
    st = cp.zeros(668)
    zero = np.zeros(len(st))
    zero[:2] = 1e100
    if not fv:
        FS = cp.empty((D, N, 5)) if m == 10 else st
        if m == 10:
            shock = cp.zeros(nc, cp.int32)
            grad = cp.empty((N, 5))
            bound = cp.empty(2 * N)
        F = cp.empty((D, N, 5))
        R = cp.empty(((4 * D if m == 5 else D) + 2, N))
        b = cp.empty((N, 5))
        mark = cp.zeros(nc, cp.int32)
        blend = cp.zeros(nc)

    def call(k, num, *args):
        K[k](
            ((num + 127) // 128,),
            (128,),
            tuple(np.int32(v) if type(v) is int else v for v in args),
        )

    def prep():
        st.set(zero)
        mark.fill(0)
        if m == 6:
            call("modal", nc, u, G, blend, *j.modal)
        else:
            call("sense", N, u, G, mark)
        call("bounds", N, u, G, mark, b, st, m, blend)

    ids, points = probe_index(j)
    idx = cp.asarray(ids)
    extra = []
    steps = []
    probes = [init.reshape(-1, 5)[ids]]
    frame_hashes = []

    def save(i, A):
        check(i == len(frame_hashes), "frame order mismatch")
        check(np.isfinite(A).all() and A[..., 0].min() > 0, "invalid frame")
        dst = out / f"{i:03d}.npy"
        tmp = dst.with_suffix(".part")
        with tmp.open("wb") as f:
            np.save(f, A)
        tmp.replace(dst)
        frame_hashes.append(digest(dst))

    final = smoke or j.final
    times = np.linspace(0, final, j.frames)
    t = 0.0
    i = 1
    factor = j.dt_factor
    speed = 1.4 * c.U + 2
    flux = np.zeros(5)
    bins = np.zeros((j.frames, 20, 32))
    elapsed = compute = 0.0
    ck = out / "resume.npz"
    sha = release_id()
    if ck.exists():
        with np.load(ck) as z:
            check(
                str(z["source"]) == sha
                and str(z["job"]) == j.name
                and np.array_equal(z["times"], times),
                "checkpoint mismatch",
            )
            check(bool(z["observe"]) == bool(observe), "checkpoint diagnostics mismatch")
            t = float(z["t"])
            i = int(z["i"])
            factor = float(z["factor"])
            speed = float(z["speed"])
            frame_hashes = z["frame_hashes"].tolist()
            check(
                1 <= i <= j.frames
                and len(frame_hashes) == i
                and times[i - 1] <= t + 1e-14
                and (i == j.frames or times[i] > t + 1e-14),
                "checkpoint index mismatch",
            )
            for k, hsh in enumerate(frame_hashes):
                fn = out / f"{k:03d}.npy"
                check(
                    fn.is_file() and digest(fn) == hsh,
                    "missing or corrupt frame before restart " + fn.name,
                )
            state = z["U"]
            check(
                state.shape == j.shape and state.dtype == np.float64 and np.isfinite(state).all(),
                "invalid restart state",
            )
            u.set(state)
            del state
            elapsed = float(z["elapsed"])
            compute = float(z["compute"])
            steps = z["steps"].tolist()
            extra = z["extra"].tolist()
            probes = list(z["probes"])
            bins = z["bins"]
            flux = z["flux"]
            check(
                len(steps) == len(extra) == len(probes) - 1 and steps[-1][0] == t,
                "checkpoint history mismatch",
            )
            print("RESUME", j.name, t, i, flush=True)
    else:
        save(0, init)
    stamp = start = time.perf_counter()
    while final - t > 1e-14:
        begin = time.perf_counter()
        o[:] = u
        if fv:
            dt = min(final - t, (0.18 if m < 0 else 0.21 if D == 3 else 0.32) * h / speed)
            st.set(zero)
            for mix in [0.0, 0.5]:
                call(j.method, N, u, o, a, G, dt, mix, st)
                u, a = a, u
            z = st.get()
            speed = z[2]
            cf = speed * dt * n
            check(not z[5] and cf <= 1 / D and speed > 0, ("FV invalid", t, z[:8]))
            ent = calls = fallback = 0
        else:
            prep()
            dt = min(final - t, factor * h / float(st[2]))
            zs = []
            for stage, mix in enumerate([0.0, 0.75, 1 / 3]):
                if stage:
                    prep()
                call("edges", D * N, u, G, b, F, R, m, -1.0, st, int(observe), FS, st)
                if m == 10:
                    shock.fill(0)
                    call("compression", N, u, G, shock, *j.guard[:2])
                    call(
                        "budget",
                        N,
                        u,
                        o,
                        G,
                        F,
                        FS,
                        shock,
                        grad,
                        bound,
                        dt,
                        mix,
                        st,
                        int(observe),
                        j.guard[2],
                    )
                    call("restrict_flux", N * D, u, G, F, FS, grad, bound, R, st, int(observe))
                if m == 5:
                    call("greedy", D * N, u, G, F, R, st, int(observe))
                call("update", N, u, o, a, G, F, R, dt, mix, st, int(observe))
                if m == 10:
                    call("capcheck", N, a, G, bound, st, int(observe))
                call("entropy", nc, G, R, st, int(observe))
                if observe:
                    v = st.get()
                else:
                    v = np.zeros_like(zero)
                    v[:23] = st[:23].get()
                if v[2] * n * dt > 1.000000001:
                    factor *= 0.5
                    check(factor > 1e-4, "CFL collapse")
                    u[:] = o
                    break
                check(
                    not (v[5] or v[15] or v[16]) and np.isfinite(v).all(),
                    (j.name, t, stage, v[:23]),
                )
                u, a = a, u
                zs.append(v)
            if len(zs) < 3:
                continue
            factor = min(j.dt_factor, factor * 1.1)
            z = np.sum(zs, axis=0)
            z[:2] = np.min(zs, axis=0)[:2]
            cf = max(q[2] for q in zs) * dt * n
            calls = z[7]
            fallback = z[8]
            ent = max(q[17] for q in zs)
            z[665] = max(q[665] for q in zs)
        step_cost = time.perf_counter() - begin
        compute += step_cost
        check(
            dt > 1e-14 and np.isfinite(z).all() and min(z[:2]) > 0 and cf <= 1.000000001,
            "invalid step",
        )
        flux += z[18:23] / nc
        diag = z[23:663].reshape(20, 32)
        extra.append([*z[663:668], z[6] if m < 0 else 0])
        if observe and m not in (5, 6):
            check(diag[:, 0].sum() == calls, "counter mismatch")
        steps.append(
            [
                t + dt,
                dt,
                *z[:2],
                cf,
                calls,
                fallback,
                ent,
                0 if fv else z[6],
                z[9] if m == 6 else 0,
                step_cost,
            ]
        )
        probes.append(u.reshape(-1, 5)[idx].get())
        left = t
        while i < j.frames and t + dt >= times[i] - 1e-14:
            frac = min(1.0, max(0.0, (times[i] - t) / dt))
            save(i, (u if frac > 1 - 1e-12 else o + (u - o) * frac).get())
            bins[i] += diag * max(0.0, min(t + dt, times[i]) - left) / dt
            left = times[i]
            i += 1
        if i < j.frames:
            bins[i] += diag * max(0.0, t + dt - left) / dt
        t += dt
        checkpoint = time.perf_counter() - stamp >= 100 or len(steps) == interrupt
        if checkpoint:
            atomic(
                ck,
                source=sha,
                job=j.name,
                U=u.get(),
                steps=steps,
                extra=extra,
                probes=probes,
                times=times,
                i=i,
                frame_hashes=frame_hashes,
                observe=bool(observe),
                t=t,
                speed=speed,
                factor=factor,
                bins=bins,
                flux=flux,
                compute=compute,
                elapsed=elapsed + time.perf_counter() - start,
            )
            stamp = time.perf_counter()
        if len(steps) == interrupt:
            raise InterruptedError
    check(i == j.frames, "snapshot count")
    weights = quad(j)
    delta = (((u.get() - init) * (1 if fv else weights[..., None])).reshape(-1, 5).sum(0)) / nc
    bal = float(abs(delta - flux).max())
    if observe:
        check(bal < 1e-9, ("balance", bal, delta, flux))
    else:
        bal = float("nan")  # deliberately disabled flux statistics, smoke tests only
    atomic(
        out / "history.npz",
        times=times,
        steps=steps,
        extra=extra,
        extra_names=[
            "sensor_nodes",
            "shrunk_edges",
            "cap_max",
            "candidate_differences",
            "sum_shrink",
            "hlle",
        ],
        probes=probes,
        points=points,
        indices=ids,
        bins=bins,
        balance=bal,
        flux=flux,
        delta=delta,
        seconds=elapsed + time.perf_counter() - start,
        compute=compute,
        source=sha,
        frame_hashes=frame_hashes,
        job=j.name,
        axis_y=coord(n, fv),
        axis_x=np.r_[coord(n, fv), coord(n, fv) + 1],
    )
    ck.unlink(missing_ok=True)
    return u.get() if smoke else None
