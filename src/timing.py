"""Accepted-step CUDA timing with five warm-up steps."""
import time

import numpy as np

from cases import Job, check, initial
from engine import Engine, balance
from gpu import cp
from records import TAGS, files_for, hasharr, release_id, save, seal


def trial(m, tag, folder, obs=False, mini=False, n_steps=None):
    folder.mkdir(exist_ok=False, parents=True)
    n = (4 if m == "G" else 6) if mini else (16 if m == "G" else 24)
    j = Job("A2", TAGS[m], n)
    init = initial(j)
    e = Engine(init, j.kernel, 1 / n, j.bc, j.c.jmp[1], timing=True)
    target = 0.003 if mini else j.final
    ev0 = cp.cuda.Event()
    ev1 = cp.cuda.Event()
    for _ in range(5):
        _, _, st = e.attempt(j.final, obs=int(obs))
        check(st is not None, "warmup rejected")
    e.reset()
    check(hasharr(e.u.get()) == hasharr(init), "reset")
    t = 0.0
    factor = 0.8
    accepted = []
    rejected = []
    flux = np.zeros(5)
    calls = fallback = 0
    e.sync()
    start = time.perf_counter_ns()
    while target - t > 1.0e-14 and (n_steps is None or len(accepted) < n_steps):
        ev0.record()
        dt, cf, s = e.attempt(target - t, factor, obs=int(obs))
        ev1.record()
        ev1.synchronize()
        elapsed = float(cp.cuda.get_elapsed_time(ev0, ev1)) * 0.001
        if s is None:
            factor *= 0.5
            rejected.append([len(accepted), t, dt, cf, elapsed])
            check(factor > 1.0e-4, "CFL collapse")
            continue
        if obs:
            v = np.sum(s, 0)
            flux += v[18:23]
            calls += int(v[7])
            fallback += int(v[8])
        factor = min(0.8, factor * 1.1)
        t += dt
        accepted.append([t, dt, cf, elapsed, min(z[0] for z in s), min(z[1] for z in s)])
    e.sync()
    wall = (time.perf_counter_ns() - start) * 1.0e-9
    s = np.array(accepted)
    stamp = time.perf_counter()
    end = e.u.get()
    sha = hasharr(end)
    check(np.isfinite(end).all() and (n_steps or abs(target - t) < 1.0e-14), "end")
    check(obs or not np.any(e.st.get()[23:]), "non-safety statistics enabled")
    b = balance(end, init, flux, False) if obs else None
    if obs:
        check(b < 1.0e-9, "balance")
    save(
        folder / "steps.npz",
        True,
        accepted=s,
        columns=["time", "dt", "cfl", "cuda_s", "min_rho", "min_p"],
        rejected=np.array(rejected).reshape(-1, 5),
        reject_columns=["index", "time", "dt", "cfl", "cuda_s"],
    )
    output = time.perf_counter() - stamp
    result = dict(
        m=m,
        tag=tag,
        release=release_id(),
        mini=mini,
        diagnostic=obs,
        accepted=len(s),
        rejected=len(rejected),
        final=t,
        accept_s=s[:, 3].sum(),
        wall_s=wall,
        output_s=output,
        workspace_bytes=e.workspace,
        max_cfl=s[:, 2].max(),
        terminal=sha,
        dt_hash=hasharr(s[:, 1]),
        balance=b,
        calls=calls if obs else None,
        fallback=fallback if obs else None,
    )
    seal(folder, result, files_for(folder))

    print(tag, m, "accepted", len(s), "wall", round(wall, 3), flush=True)
    return result
