"""Periodic 12 x 12 domain. Paired accepted times, independent guard diagnostics."""
from math import ceil, log, pi, sqrt

import numpy as np

from cases import check
from engine import Engine, balance, release
from records import files_for, save, seal, table, verified, write

NSET = (12, 24, 48, 72)
AMP = 0.8
K = 2 * pi / 12
BREAK = 1 / (1.2 * AMP * K)


def profile(kind, n, t):
    h = 12 / n
    xi = np.array([-1, -np.sqrt(0.2), np.sqrt(0.2), 1])
    x = ((np.arange(n)[:, None] + 0.5 - n / 2) + 0.5 * xi).ravel() * h
    X, Y = np.meshgrid(x, x)
    if kind == "vortex":
        a, b = X - 0.5 * t, Y - 0.25 * t
        f = 0.22 * np.exp(0.5 * (1 - a * a - b * b))
        r = (1 - 0.4 / 2.8 * f * f) ** 2.5
        u, v = 0.5 - b * f, 0.25 + a * f
    else:
        # Right-going isentropic simple wave, u-2a/(gamma-1) constant.
        # x=xi+[a0+1.2*u0(xi)]t is monotone before breaking.
        check(kind == "wave" and t < BREAK, "wave steepening time")
        b = X - sqrt(1.4) * t
        lo = b - 1.2 * t * AMP
        hi = b + 1.2 * t * AMP
        for _ in range(58):
            mid = (lo + hi) / 2
            test = mid - 1.2 * t * AMP * np.sin(K * mid) < b
            lo = np.where(test, mid, lo)
            hi = np.where(test, hi, mid)
        u = -AMP * np.sin(K * mid)
        v = np.zeros_like(u)
        check(abs(mid + 1.2 * t * u - b).max() < 1e-13, "wave residual")
        r = (1 + 0.2 * u / sqrt(1.4)) ** 5
    return np.stack(
        [r, r * u, r * v, 2.5 * r**1.4 + 0.5 * r * (u * u + v * v), np.zeros_like(r)], -1
    )


def errors(U, ref, n):
    w = np.tile([1, 5, 5, 1], n) * (12 / n) / 12
    w = np.outer(w, w)
    w /= w.sum()
    dr = U[..., 0] - ref[..., 0]
    dv = U[..., 1:3] / U[..., :1] - ref[..., 1:3] / ref[..., :1]
    return np.array(
        [
            (w * abs(dr)).sum(),
            np.sqrt((w * dr**2).sum()),
            (w * np.hypot(dv[..., 0], dv[..., 1])).sum(),
        ]
    )


def run(kind, n, div, folder, smoke=False):
    folder.mkdir(exist_ok=True, parents=True)
    if (folder / "DONE").exists():
        return verified(folder)
    h = 12 / n
    T = 0.1 if kind == "vortex" else 0.75 * BREAK
    if smoke:
        T = min(T, 0.006)
    init = profile(kind, n, 0)
    ref = profile(kind, n, T)
    pair = [Engine(init, m, h, 0, 1.0, detail=(m == 10)) for m in (-1, 10)]
    limited = T / ceil(T * 96 * 2.3 / h * (n / 12) ** (1 / 3)) / div
    cap = limited
    t = 0.0
    steps = []
    reject = []
    logrows = []
    masks = []
    while T - t > 1e-13:
        bound = min(cap, T - t)
        for e in pair:
            e.prep(1)
        bound = min(bound, *[0.8 * h / float(e.st[2]) for e in pair])
        while True:
            result = []
            for e in pair:
                dt, cf, stage = e.attempt(bound, 0.88)
                result.append((dt, cf, stage))
                if stage is None or dt != bound:
                    break
            if len(result) == 2 and stage is not None and dt == bound:
                break
            for e in pair[: len(result)]:
                e.u[:] = e.o
            reject.append([len(steps), t, bound, cf])
            bound *= 0.5
            check(bound > 1.0e-12, "step collapse")
        steps.append(bound)
        for rk, (z, (a, b, d, phy)) in enumerate(zip(stage, pair[1].details)):
            raw = int(a.sum())
            extended = int(z[663]) // 16
            check(
                0 <= raw <= extended <= n * n and z[663] % 16 == 0 and d[0] <= z[664],
                "mark consistency",
            )
            logrows.append(
                dict(
                    step=len(steps),
                    stage=rk + 1,
                    t0=t,
                    dt=bound,
                    raw=raw,
                    expanded=extended,
                    physical_raw=int(phy.sum()),
                    changed=int(d[0]),
                    max_flux_delta=d[1],
                    shrunk=int(z[664]),
                    calls=int(z[7]),
                    fallback=int(z[8]),
                    cap_excess=z[665],
                    cfl=z[2] * bound / h,
                )
            )
            if raw or d[0]:
                masks.append(
                    np.concatenate(
                        (
                            np.array([len(logrows) - 1], dtype=np.int64),
                            np.packbits(a),
                            np.packbits(b),
                        )
                    )
                )
        t += bound
    U, G = [s.u.get() for s in pair]
    err, gu = errors(G, ref, n), errors(U, ref, n)
    sums = {
        key: sum(r[key] for r in logrows)
        for key in ("raw", "expanded", "changed", "calls", "fallback", "shrunk")
    }
    diff = np.max(abs(G - U))
    stages = len(logrows)
    result = dict(
        kind=kind,
        n=n,
        dt_div=div,
        T=T,
        steps=len(steps),
        rejects=len(reject),
        stages=stages,
        raw=sums["raw"],
        expanded=sums["expanded"],
        changed=sums["changed"],
        shrunk=sums["shrunk"],
        calls=sums["calls"],
        fallback=sums["fallback"],
        max_abs_U=diff,
        roundoff_tol=64 * np.finfo(float).eps * max(1.0, abs(U).max()),
        max_cap=max(r["cap_excess"] for r in logrows),
        mark_fraction=sums["expanded"] / (stages * n * n),
        intervention_fraction=sums["changed"] / (stages * 2 * (4 * n) ** 2),
        rho_L1=err[0],
        rho_L2=err[1],
        vel_L1=err[2],
        U_rho_L1=gu[0],
        U_rho_L2=gu[1],
        U_vel_L1=gu[2],
        balance=max(balance(u, init, 0, False) for u in (U, G)),
    )
    check(
        stages == 3 * len(steps) and result["balance"] < 1.0e-9 and abs(t - T) < 1e-12,
        "smooth closure",
    )
    table(folder / "stages.csv", logrows)
    save(
        folder / "samples.npz",
        True,
        x=(
            np.arange(n)[:, None]
            + np.array([0, 0.5 - 0.5 / np.sqrt(5), 0.5 + 0.5 / np.sqrt(5), 1.0])
        )
        * h
        - 6,
        dt=steps,
        rejected=reject,
        packed_masks=masks,
        G=G,
        unlimited=U,
    )
    seal(folder, result, files_for(folder))
    print("smooth", kind, n, div, err, "changed", sums["changed"], flush=True)
    return result


def suite(folder):
    folder.mkdir(exist_ok=True, parents=True)
    summary = []
    for kind in ("vortex", "wave"):
        for div in (1, 2):
            prev = None
            for n in NSET:
                q = run(kind, n, div, folder / f"{kind}_{n}_d{div}")
                for k in ("rho_L1", "rho_L2", "vel_L1", "U_rho_L1", "U_rho_L2", "U_vel_L1"):
                    q[k + "_order"] = (
                        log(prev[k] / q[k]) / log(n / prev["n"]) if prev is not None else None
                    )
                summary.append(q)
                prev = q
                release()
    table(folder / "orders.csv", summary)
    write(
        folder / "protocol.json",
        dict(
            grids=NSET,
            compression_amplitude=AMP,
            compression_break=BREAK,
            comparison="64 eps times max(1, infinity norm of current stage unguarded P flux)",
            domain=[-6, 6],
            smooth_pressure=[0.08, 0.02, 0.5],
            masks="log row (zero based), packed raw mask, packed changed-edge owner cells",
        ),
    )
