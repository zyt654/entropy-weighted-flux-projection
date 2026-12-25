"""Single-stage replay of wave snapshots. No evolution of a second trajectory."""
from pathlib import Path

import numpy as np

from cases import check
from records import load, table

EPS = np.finfo(np.float64).eps
GM = 1.4 - 1.0


def _stage(O, V, h, dt, b, method):
    """Same state, same RK data, fresh storage for each of U, S, P, G."""
    from engine import Engine

    e = Engine(V, method, h, 0, 1.0, detail=(method == 10))
    e.o.set(O)
    e.prep(1)
    op, N, G, stat = e.call, e.N, e.grid, e.st
    op("edges", 2 * N, e.u, G, e.b, e.F, e.R, method, -1.0, stat, 1, e.FS, stat)
    out = {}
    if method == 10:
        e.shock.fill(0)
        op("compression", N, e.u, G, e.shock, 0.08, 0.02)
        op("budget", N, e.u, e.o, G, e.F, e.FS, e.shock, e.grad, e.bound, dt, b, stat, 1, 0.5)
        out.update(
            fp=e.F.get(),
            fs=e.FS.get(),
            shock=e.shock.get(),
            phys=e.mark.get(),
            bound=e.bound.get(),
            grad=e.grad.get(),
        )
        op("restrict_flux", 2 * N, e.u, G, e.F, e.FS, e.grad, e.bound, e.R, stat, 1)
    op("update", N, e.u, e.o, e.a, G, e.F, e.R, dt, b, stat, 1)
    if method == 10:
        op("capcheck", N, e.a, G, e.bound, stat, 1)
    op("entropy", e.nc, G, e.R, stat, 1)
    z = stat.get()
    check(
        np.isfinite(z).all()
        and min(z[:2]) > 0
        and not (z[5] or z[15] or z[16])
        and z[2] * dt / h <= 1.000000001,
        f"replay safety method {method}: {z[:18]}",
    )
    out.update(F=e.F.get(), A=e.a.get().reshape(-1, 5), st=z)
    return out


def _pressure(q):
    rho, u, v, energy, w = np.moveaxis(q, -1, 0)
    check(np.all(rho > 0), "replay nonpositive candidate density")
    return GM * (energy - 0.5 * (u * u + v * v + w * w) / rho)


def _dot(a, b):
    x = a * b
    return x[..., 0] + x[..., 1] + x[..., 2] + x[..., 3] + x[..., 4]


def _norm(a):
    return float(np.max(np.abs(a), initial=0.0))


def audit(path: Path, out: Path):
    """Replay one archived stage and write two endpoint records per selected edge."""
    z = load(Path(path))
    n, b, dt = int(z["n"]), float(z["mix"]), float(z["dt"])
    stage = int(z["stage"])
    run = str(z["run_id"].item())
    W, h = 4 * n, 12 / n
    N = W * W
    check(stage in (1, 2, 3) and b == (0.0, 0.75, 1 / 3)[stage - 1] and dt > 0, "snapshot RK data")
    O, V = (np.ascontiguousarray(z[k].reshape(W, W, 5)) for k in ("O", "V"))
    res = dict(run_id=run, step=int(z["step"]), stage=stage, time=float(z["time"]), dt=dt, mix=b)

    def match(label, a, ref, tol=1024 * EPS):
        ref = np.asarray(ref).reshape(a.shape)
        err = _norm(a - ref)
        res[label] = err
        check(
            np.isfinite(err) and err <= tol * max(1.0, _norm(ref)),
            f"{path}: {label} mismatch {err:g}",
        )

    cand = {k: _stage(O, V, h, dt, b, m) for k, m in [("U", -1), ("S", 1), ("P", 3), ("G", 10)]}
    g = cand["G"]
    for key in ("fp", "fs", "bound", "grad", "shock", "A"):
        match("snapshot_" + key, g[key], z[key])
    match("snapshot_fg", g["F"], z["fg"])
    match("P_same_input", cand["P"]["F"], g["fp"])
    match("S_same_input", cand["S"]["F"], g["fs"])
    for k, c in cand.items():
        res["cfl_" + k] = float(c["st"][2] * dt / h)
        res["fallback_" + k] = int(c["st"][8])
    res["max_FU_FP"] = _norm(cand["U"]["F"] - g["fp"])
    res["max_FS_FP"] = _norm(g["fs"] - g["fp"])
    res["physical_raw"] = int(g["phys"].sum())
    V, O = V.reshape(-1, 5), O.reshape(-1, 5)
    idx = np.arange(N).reshape(W, W)
    i = idx.ravel()
    # Direction 0 is x, direction 1 is y. Repeated LGL endpoints are distinct.
    nbr = np.stack([np.roll(idx, -1, axis=a).ravel() for a in (1, 0)])
    prev = np.stack([np.roll(idx, 1, axis=a).ravel() for a in (1, 0)])
    D = np.arange(2)[:, None]
    lgl = np.array([1 / 6, 5 / 6, 5 / 6, 1 / 6])
    weights = lgl[np.stack([i % W, i // W]) % 4]
    fac = 2 / weights
    factor = (1 - b) * (dt / h) * fac
    mass = np.prod(weights * h / 2, axis=0)
    for k, c in cand.items():
        F = c["F"]
        du = ((F[D, prev] - F) * fac[..., None]).sum(axis=0)
        update = (V + du * (dt / h)) * (1 - b) + O * b
        match("stage_" + k, update, c["A"])
        match(
            "conservation_" + k,
            np.average(update - (V * (1 - b) + O * b), axis=0, weights=mass),
            np.zeros(5),
        )

    # Reconstruct the compression decision independently from the two nodal states.
    p = _pressure(V)
    a = np.sqrt(1.4 * p / V[:, 0])
    un = V[:, 1:3].T / V[:, 0]
    dpair, psum = abs(p - p[nbr]), p + p[nbr]
    comp, asum = un - un[D, nbr], a + a[nbr]
    sp, su = dpair / psum, np.maximum(comp, 0.0) / asum
    trigger = (dpair > 0.08 * psum) & (comp > 0.02 * asum)
    pairZ = np.minimum(sp / 0.08, su / 0.02)
    raw = np.any(trigger | trigger[D, prev], axis=0).reshape(n, 4, n, 4).any(axis=(1, 3))
    active = np.logical_or.reduce([raw] + [np.roll(raw, s, a0) for a0 in (0, 1) for s in (-1, 1)])
    active = active.repeat(4, 0).repeat(4, 1).ravel()
    check(
        np.array_equal(raw.ravel(), g["shock"]) and np.array_equal(active, g["bound"][N:] >= 0),
        "replay pressure marking or expansion",
    )
    res.update(
        raw_marks=int(raw.sum()),
        expanded_marks=int(active.sum() // 16),
        max_sensor=float(pairZ.max()),
    )

    B, VP, VG = (cand[k]["A"] for k in ("S", "P", "G"))
    pb, pp, pg = (_pressure(v) for v in (B, VP, VG))
    u, v, w = B[:, (1, 2, 4)].T / B[:, 0]
    grad = GM * np.stack([0.5 * (u * u + v * v + w * w), -u, -v, np.ones(N), -w], axis=1)
    grad[~active] = 0.0
    match("gradient", grad, g["grad"])
    slack = 0.5 * np.maximum(0.0, p - pb)
    cap = pb + slack
    match("pressure_cap", np.where(active, cap, -1.0), g["bound"][N:])
    diff = g["fp"] - g["fs"]
    lin_l = -_dot(grad, diff) * factor
    lin_r = _dot(grad[nbr], diff) * factor[D, nbr]
    total, net = np.zeros(N), np.zeros(N)
    for d in (0, 1):
        for lin in (lin_r[d, prev[d]], lin_l[d]):
            total += np.maximum(0.0, lin)
            net += lin
    demand = active & (total > 0)
    r = np.minimum(1.0, np.divide(slack, total, out=np.ones(N), where=demand))
    match("budget_factor", r, g["bound"][:N])
    left = np.where(lin_l > 0, r, 1.0)
    right = np.where(lin_r > 0, r[nbr], 1.0)
    theta = np.minimum(left, right)
    fg = np.where((theta < 1)[..., None], g["fs"] + theta[..., None] * diff, g["fp"])
    match("coordinated_flux", fg, g["F"])
    # Endpoint increments have different mass factors, yet cancel pairwise.
    dl = -factor[..., None] * diff
    dr = factor[D, nbr, None] * diff
    pair_error = dl * mass[None, :, None] + dr * mass[nbr, None]
    match("edge_mass_P", pair_error, np.zeros_like(pair_error))
    match("edge_mass_G", pair_error * theta[..., None], np.zeros_like(pair_error))
    match("V_P", B + (dl + dr[D, prev]).sum(axis=0), VP)
    match("V_G", B + (dl * theta[..., None] + (dr * theta[..., None])[D, prev]).sum(axis=0), VG)
    excess = float(np.max((pg[active] - cap[active]) / (1 + abs(cap[active])), initial=0.0))
    check(excess <= 1.0e-12, "replayed cap exceeded")
    delta = abs(g["F"] - g["fp"]).max(axis=-1)
    changed = delta > 64 * EPS * np.maximum(1.0, abs(g["fp"]).max(axis=-1))
    check(
        changed.sum() == int(z["changed_edges"]) and int((theta < 1).sum()) == g["st"][664],
        "replayed change counts",
    )
    match("flux_max_error", delta.max(), z["max_flux_change"])
    noise = 64 * EPS * np.maximum(1.0, np.maximum(abs(p), abs(pb)))
    significant = demand & (total > noise)
    cancel = np.full(N, np.nan)
    cancel[significant] = 1 - np.maximum(net[significant], 0.0) / total[significant]
    near = (slack > 0) & (slack <= noise)
    safe = ~active | (pp <= cap)
    res.update(
        max_pressure_excess=excess,
        changed_edges=int(changed.sum()),
        max_flux_change=float(delta.max()),
        theta_lt_one=int((theta < 1).sum()),
        theta_zero=int((theta == 0).sum()),
        positive_demand_nodes=int(demand.sum()),
        zero_budget_nodes=int((demand & (slack == 0)).sum()),
        near_zero_budget_nodes=int((demand & near).sum()),
        cancellation_count=int(significant.sum()),
        cancellation_mean=float(cancel[significant].mean()) if significant.any() else None,
        both_safe_changed=int((changed & safe & safe[nbr]).sum()),
        stage_diff_max=_norm(VG - VP),
        pressure_diff_max=_norm(pg - pp),
    )

    # Retain actual interventions plus adjacent edges. For a quiet stage use
    # the largest joint sensor as the centre of the control neighbourhood.
    seed = changed.copy()
    if not seed.any():
        seed.flat[pairZ.argmax()] = True
    touch = (seed | seed[D, prev]).any(axis=0)
    keep = touch | touch[nbr]
    loc = (
        np.arange(n)[:, None] + np.array([0, 0.5 - 0.5 / np.sqrt(5), 0.5 + 0.5 / np.sqrt(5), 1])
    ).ravel() * h - 6
    peak = int(delta.argmax())
    first = int(np.flatnonzero(changed)[0]) if changed.any() else None
    perturb = int(np.argmax(np.linalg.norm(VG - VP, axis=-1)))
    res.update(
        first_edge=first,
        first_x=float(loc[first % W]) if first is not None else None,
        max_flux_edge=peak if changed.any() else None,
        max_flux_x=float(loc[peak % W]) if changed.any() else None,
        max_state_x=float(loc[perturb % W]) if changed.any() else None,
        max_state_norm=float(np.linalg.norm(VG[perturb] - VP[perturb])),
    )
    rows = []
    for d, j in zip(*np.nonzero(keep)):
        k = nbr[d, j]
        who = (
            "none"
            if theta[d, j] == 1
            else "both"
            if left[d, j] == right[d, j]
            else "left"
            if left[d, j] < right[d, j]
            else "right"
        )
        for side, t, lin in (("left", j, lin_l[d, j]), ("right", k, lin_r[d, j])):

            def val(x):
                return float(x[t]) if active[t] and np.isfinite(x[t]) else "NA"

            rows.append(
                dict(
                    run_id=run,
                    step=res["step"],
                    stage=stage,
                    time=res["time"],
                    edge_id=d * N + j,
                    x=loc[t % W],
                    endpoint=side,
                    pressure_jump=sp[d, j],
                    compression=su[d, j],
                    L_ie=lin if active[t] else "NA",
                    T_i=val(total),
                    A_i=val(slack),
                    r_i=val(r),
                    theta_e=theta[d, j],
                    p_candidate_margin=cap[t] - pp[t] if active[t] else "NA",
                    flux_delta=delta[d, j],
                    active_constraint=who,
                    direction="xy"[d],
                    y=loc[t // W],
                    node=t,
                    active=int(active[t]),
                    changed=int(changed[d, j]),
                    net=val(net),
                    cancellation=val(cancel),
                    p_B=pb[t],
                    p_P=pp[t],
                    p_G=pg[t],
                    p_V=p[t],
                    p_diff=pg[t] - pp[t],
                    state_diff=np.linalg.norm(VG[t] - VP[t]),
                    both_safe=int(safe[j] and safe[k]),
                    maximum_U_P_flux_diff=_norm(cand["U"]["F"][d, j] - g["fp"][d, j]),
                )
            )
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table(out, rows)
    res["edge_rows"] = len(rows)
    return res
