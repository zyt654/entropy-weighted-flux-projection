"""G1: invariant 2H prefix, common 0..90 window, exact stop/restart at frame 90."""
import json
import time

import numpy as np

from cases import Job, cases, check, coord, digest
from engine import Engine, balance
from gpu import cp
from records import (
    TAGS,
    X,
    files_for,
    ginit,
    hasharr,
    load,
    release_id,
    save,
    seal,
    times,
    verified,
    write,
)
from sections import snapshot

NAMES = [
    "t",
    "dt",
    "cfl",
    "minrho",
    "minp",
    "max_entropy",
    "calls",
    "fallback",
    "active_nodes",
    "shrunk_edges",
    "cap_excess",
    "rejected_before",
]
PNAMES = ["p", "u", "rho", "u_minus_a", "rho_u", "subsonic_share", "p2_msd"]
XTNAMES = ["p", "u", "rho", "p_rms", "u_minus_a"]


def probes(e, n, fv, ell):
    raw = coord(n, fv)
    x = (
        (np.arange(round(ell * n)) + 0.5) / n
        if fv
        else ((np.arange(round(ell * n))[:, None] + raw[:4] * n) / n).ravel()
    )
    # Separate common physical stations from equal distances to the current exit.
    points = np.unique(
        np.round(
            np.r_[
                1.06,
                1.18,
                1.32,
                1.40,
                1.44,
                1.48,
                1.52,
                1.56,
                np.arange(1.6, ell, 0.04),
                1.965,
                1.985,
                2.0,
                ell - 0.08,
                ell - 0.035,
                ell - 0.015,
                ell,
            ],
            8,
        )
    )
    points = points[(points <= ell) & (points >= 1)]
    j = np.searchsorted(x, points, side="left").clip(1, len(x) - 1)
    s = np.clip((points - x[j - 1]) / (x[j] - x[j - 1]), 0.0, 1.0)
    check(np.isfinite(s).all(), "probe coordinates")
    ids = cp.asarray(np.column_stack([j - 1, j]).astype("i4"))
    frac = cp.asarray(s)
    val = cp.zeros((len(points), 7))

    def record():
        val.fill(0)
        e.call(
            "gauge", len(points) * len(raw) ** 2, e.u, e.grid, ids, frac, len(points), val, int(fv)
        )
        a = val.get()
        check(
            np.isfinite(a).all()
            and a[:, 2].min() > 0
            and a[:, 5].min() >= 0
            and a[:, 5].max() < 1.00000001,
            "probe bounds",
        )
        return a

    return points, np.clip(points, x[0], x[-1]), record


def name(ell, m, alt=False):
    return "G1_" + str(int(ell * 10)) + ("X" if alt else "H") + "_" + m


def simulate(out, ell, m, last, alt=False, mini=False, interrupt=None, stop_after_90=False):
    tag = name(ell, m, alt)
    folder = out / tag
    folder.mkdir(exist_ok=True, parents=True)
    fv = m == "F"
    n = (12 if fv else 4) if mini else (96 if fv else 16)
    q = 12 if mini else 96
    key = dict(job=tag, ell=ell, method=m, n=n, q=q, alt=alt, mini=mini, release=release_id())
    if (folder / "DONE").exists():
        md = verified(folder)
        check(md["key"] == key and md["last"] == last, "stale run " + tag)
        return md
    init = ginit(ell, fv, n, mini)
    c = cases["G1"]
    e = Engine(init, Job("G1", TAGS[m], n).kernel, 1 / n, 5 if alt else 3, c.jmp[1])
    pts, ptactual, gauge = probes(e, n, fv, ell)
    T = times(last)
    if mini:
        T = T * 0.012
    check(q % n == 0 and e.N == np.prod(init.shape[:-1]), "array size")
    t = 0.0
    factor = 0.8
    speed = 1.4 * c.U + 2
    h = []
    reject = []
    flux = np.zeros(5)
    signals = []
    xdata = []
    shock = []
    early = []
    hashes = []
    xx = None
    i = 0
    clock = time.monotonic()
    stamp = clock
    elapsed = 0.0
    current = folder / "resume.npz"

    def emit(U):
        nonlocal i, xx
        cuts, xx, xt, loc = snapshot(U, fv, n, q)
        xdata.append(xt)
        shock.append(loc)
        target = folder / f"station_{i:03d}.npz"
        # The four common planes are the only dense fields kept at every time.
        save(target, False, t=T[i], frame=i, stations=X, area=1 / q**2, primitive=cuts)
        hashes.append(digest(target))
        if i in (33, 39, 55, 60) and not mini:
            save(folder / f"anchor_{i:03d}.npz", True, t=T[i], U=U)
        i += 1

    def checkpoint(path):
        save(
            path,
            False,
            key=json.dumps(key, sort_keys=True),
            U=e.u.get(),
            t=t,
            speed=speed,
            factor=factor,
            times=T[:i],
            steps=h,
            rejected=reject,
            signals=signals,
            flux=flux,
            xt=xdata,
            shock=shock,
            early=early,
            station_sha=hashes,
            x=xx,
            elapsed=elapsed + time.monotonic() - clock,
        )
        write(
            folder / "progress.json",
            dict(job=tag, t=t, frame=i - 1, steps=len(h), fraction=t / T[-1], epoch=time.time()),
        )

    def restore(path):
        nonlocal t, i, speed, factor, flux, h, reject, signals, xdata, shock, early, hashes, xx, elapsed, clock
        a = load(path)
        check(json.loads(str(a["key"])) == key, "restart job or source mismatch")
        t = float(a["t"])
        i = len(a["times"])
        speed = float(a["speed"])
        factor = float(a["factor"])
        check(
            np.array_equal(a["times"], T[:i])
            and len(a["steps"]) + 1 == len(a["signals"])
            and len(a["xt"]) == len(a["station_sha"]) == i
            and a["steps"][-1, 0] == t
            and T[i - 1] <= t + 1e-14
            and (i == len(T) or t < T[i]),
            "restart clock",
        )
        hashes = a["station_sha"].tolist()
        for j, k in enumerate(hashes):
            check(k == digest(folder / f"station_{j:03d}.npz"), "damaged plane " + str(j))
        h = list(a["steps"])
        reject = list(a["rejected"])
        signals = list(a["signals"])
        flux = a["flux"]
        xdata = list(a["xt"])
        shock = list(a["shock"])
        early = list(a["early"])
        xx = a["x"]
        check(a["U"].shape == init.shape and np.isfinite(a["U"]).all(), "restart state")
        e.u.set(a["U"])
        elapsed = float(a["elapsed"])
        clock = time.monotonic()

    if current.exists():
        restore(current)
    elif (folder / "state_090.npz").exists():
        restore(folder / "state_090.npz")
    else:
        signals.append(gauge())
        emit(init)
    while i < len(T):
        target = T[90] if i <= 90 else T[-1]
        rejected = 0
        while True:
            dt, cf, st = e.attempt(target - t, factor, speed)
            if st is not None:
                break
            reject.append([len(h), t, dt, cf])
            factor *= 0.5
            rejected += 1
            check(factor > 1e-4, "G1 CFL collapse")
        if fv:
            speed = float(st[0][2])
        else:
            factor = min(0.8, factor * 1.1)
        s = np.array(st)
        z = s.sum(0)
        flux += z[18:23]
        if len(h) < 8:
            early.append(np.r_[t, dt, z[18:23]])
        h.append(
            [
                t + dt,
                dt,
                cf,
                min(s[:, 0]),
                min(s[:, 1]),
                max(s[:, 17]),
                z[7],
                z[8],
                z[663],
                z[664],
                max(s[:, 665]),
                rejected,
            ]
        )
        signals.append(gauge())
        while i < len(T) and t + dt >= T[i] - 1.0e-14:
            alpha = min(1.0, max(0.0, (T[i] - t) / dt))
            emit((e.u if alpha > 1 - 1.0e-12 else e.o + (e.u - e.o) * alpha).get())
        t += dt
        if abs(t - T[90]) < 1e-14 and i == 91:
            check(t == T[90] or abs(t - T[90]) < 1e-15, "original stop")
            checkpoint(folder / "state_090.npz")
            # Real integrator state, including step controller. Never restart from an interpolated frame.
            restore(folder / "state_090.npz")
            current.unlink(missing_ok=True)
            if stop_after_90:
                return None
        now = time.monotonic()
        if (now - stamp >= 100 or interrupt == len(h)) and i < len(T):
            checkpoint(current)
            stamp = now
            if len(h) == interrupt:
                raise InterruptedError(tag)
        if len(h) in (1, 5, 20) or len(h) % 100 == 0 or i == len(T):
            print(tag, len(h), round(t / T[-1] * 100, 2), "%", i, "frames", flush=True)
    if last > 90:
        # Save a compact final restart. Full diagnostics already in history.
        save(
            folder / "restart_final.npz",
            True,
            key=json.dumps(key, sort_keys=True),
            U=e.u.get(),
            t=t,
            factor=factor,
            speed=speed,
            steps_done=len(h),
            flux=flux,
        )
    check(
        len(signals) == len(h) + 1
        and len(xdata) == len(shock) == len(hashes) == len(T)
        and abs(t - T[-1]) < 1e-14,
        "G1 end",
    )
    residual = balance(e.u.get(), init, flux, fv)
    check(residual < 1.0e-9 and np.isfinite(xdata).all(), "G1 conservation")
    s = np.array(h)
    save(
        folder / "history.npz",
        True,
        times=T,
        steps=s,
        columns=NAMES,
        probe_x=pts,
        probe_effective_x=ptactual,
        probes=signals,
        probe_columns=PNAMES,
        rejected=reject,
        flux=flux,
        initial_boundary_flux=early,
        x=xx,
        xt=xdata,
        xt_columns=XTNAMES,
        shock=shock,
        station_sha=hashes,
    )
    orig = load(folder / "state_090.npz")
    meta = dict(
        key=key,
        last=last,
        accepted=len(h),
        rejected=len(reject),
        balance=residual,
        terminal=hasharr(e.u.get()),
        t=t,
        cap_excess=max(s[:, 10]),
        max_cfl=max(s[:, 2]),
        calls=int(sum(s[:, 6])),
        fallback=int(sum(s[:, 7])),
        elapsed_s=elapsed + time.monotonic() - clock,
        hash90=hasharr(orig["U"]),
        steps90=len(orig["steps"]),
    )
    current.unlink(missing_ok=True)
    seal(folder, meta, files_for(folder))
    print("DONE", tag, meta, flush=True)
    return meta
