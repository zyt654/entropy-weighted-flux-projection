"""Periodic wave with read-only stage diagnostics."""
import time

import numpy as np

import replay
from cases import check
from engine import Engine, balance
from gpu import cp
from matrix import T, run_id, steps
from observe import Observer
from records import files_for, save, seal, table, verified, write
from smooth import BREAK, errors, profile

RK = (0.0, 0.75, 1 / 3)
METHOD = {"U": -1, "S": 1, "P": 3, "G": 10, "G-off": 10}
EPS = np.finfo(float).eps


def coords(n):
    return (
        (np.arange(n)[:, None] + 0.5 - n / 2)
        + 0.5 * np.array([-1, -np.sqrt(0.2), np.sqrt(0.2), 1])
    ).ravel() * (12 / n)


def exact(n, t, phase=0.0):
    if not phase:
        return profile("wave", n, t)
    x = coords(n) - phase
    b = x - np.sqrt(1.4) * t
    lo = b - 0.96 * t
    hi = b + 0.96 * t
    for _ in range(62):
        mid = (lo + hi) / 2
        mask = mid - 0.96 * t * np.sin((np.pi / 6) * mid) < b
        lo = np.where(mask, mid, lo)
        hi = np.where(mask, hi, mid)
    u = -0.8 * np.sin((np.pi / 6) * mid)
    rho = (1.0 + 0.2 * u / np.sqrt(1.4)) ** 5
    z = np.zeros_like(u)
    line = np.stack([rho, rho * u, z, 2.5 * rho**1.4 + 0.5 * rho * u * u, z], axis=-1)
    return np.tile(line[None, :, :], (4 * n, 1, 1))


def reference_check(n, ref, phase):
    # Independent higher precision, one-dimensional inverse, same LGL points.
    x = coords(n).astype(np.longdouble) - phase
    root = np.sqrt(np.longdouble("1.4"))
    k = np.arccos(np.longdouble(-1)) / 6
    b = x - root * T
    v = b.copy()
    amp = np.longdouble(".96")
    for _ in range(24):
        v -= (v - amp * T * np.sin(k * v) - b) / (1 - amp * k * T * np.cos(k * v))
    residual = float(abs(v - amp * T * np.sin(k * v) - b).max())
    vel = -np.longdouble(".8") * np.sin(k * v)
    rho = (1 + vel / 5 / root) ** 5
    dr = rho - ref[0, :, 0]
    du = vel - ref[0, :, 1] / ref[0, :, 0]
    dp = rho ** np.longdouble("1.4") - ref[0, :, 0] ** 1.4
    check(
        residual < 1e-13 and max(abs(dr).max(), abs(du).max(), abs(dp).max()) < 2e-12,
        "reference sensitivity",
    )
    return dict(
        min_jacobian=1 - T / BREAK,
        break_time=BREAK,
        margin=BREAK - T,
        root_residual=residual,
        reference_id="wave-bisection58/newton-longdouble24",
        mantissa=np.finfo(np.longdouble).nmant,
        **{
            key: float(abs(arr).max())
            for key, arr in zip(("rho_ref_diff", "u_ref_diff", "p_ref_diff"), (dr, du, dp))
        }
    )


class Track:
    def __init__(self, root, m, n, d, init, policy, phase):
        self.id = run_id(n, d, m, policy, phase)
        self.dir = root / self.id
        self.dir.mkdir(exist_ok=True, parents=True)
        self.m = m
        self.n = n
        self.d = d
        self.off = m == "G-off"
        self.guard = m in ("G", "G-off")
        self.e = e = Engine(init, METHOD[m], 12 / n, 0, 1.0, detail=self.guard)
        self.obs = Observer(e)
        if self.off:
            self.pr = cp.empty_like(e.R)
        self.logs = []
        self.snaps = {}
        self.peak = -1.0
        self.changes = []
        self.trace = []
        self.tracing = n == 48 and m in ("G", "P")
        if self.tracing:
            self.wy = cp.asarray(np.tile([1.0, 5.0, 5.0, 1.0], n) / (12 * n))
        self.reject = 0

    def begin(self):
        e = self.e
        e.o[:] = e.u
        self.pending = []
        self.proposed = {}
        self.newchanges = []
        self.newpeak = self.peak
        e.prep(1)
        return 0.8 * e.h / float(e.st[2])

    def stage(self, dt, t, k, step, attempt):
        e = self.e
        mix = RK[k]
        op, N, G, st = e.call, e.N, e.grid, e.st
        e.prep(1)
        op("edges", 2 * N, e.u, G, e.b, e.F, e.R, e.m, -1.0, st, 1, e.FS, st)
        if self.guard:
            e.shock.fill(0)
            op("compression", N, e.u, G, e.shock, 0.08, 0.02)
            op("budget", N, e.u, e.o, G, e.F, e.FS, e.shock, e.grad, e.bound, dt, mix, st, 1, 0.5)
            e.before[:] = e.F
            if self.off:
                self.pr[: 2 * N] = e.R[: 2 * N]
            op("restrict_flux", 2 * N, e.u, G, e.F, e.FS, e.grad, e.bound, e.R, st, 1)
            e.changed.fill(0)
            e.diff.fill(0)
            op("changed", 2 * N, G, e.before, e.F, e.diff, e.changed)
        # Bypass uses an exact P copy and the corresponding P entropy residual.
        # The shadow G flux remains available only to the observer.
        f = e.before if self.off else e.F
        if self.off:
            e.R[: 2 * N] = self.pr[: 2 * N]
        op("update", N, e.u, e.o, e.a, G, f, e.R, dt, mix, st, 1)
        if self.m == "G":
            op("capcheck", N, e.a, G, e.bound, st, 1)
        op("entropy", e.nc, G, e.R, st, 1)
        z = st.get()
        cf = float(z[2] * (1 / e.h) * dt)
        diag = self.obs.capture(dt, mix, self.off)
        if self.guard:
            diff = e.diff.get()
            check(
                diag["expanded_marks"] * 16 == z[663]
                and diag["theta_lt_one"] == z[664]
                and diag["would_change_edges"] == diff[0]
                and diag["would_max_flux_change"] == diff[1],
                ("observer mismatch", self.id, step, k, diff, z[663:668], diag),
            )
            check(not diag["budget_rebuild_mismatch"], "inconsistent stage budget")
        row = dict(
            run_id=self.id,
            step=step,
            stage=k + 1,
            time=t + (0.0, 1.0, 0.5)[k] * dt,
            t0=t,
            dt=dt,
            attempt=attempt,
            accepted=0,
            elements=self.n**2,
            edges=2 * N,
            **diag,
            cfl=cf,
            calls=int(z[7]),
            fallback=int(z[8]),
            lines=int(z[6]),
            min_rho=float(z[0]),
            min_p=float(z[1]),
            bad=int(z[5]),
            entropy_bad=int(z[16]),
            dominance_bad=int(z[15]),
            max_entropy=float(z[17])
        )
        self.pending.append(row)
        if cf > 1.000000001:
            return False
        if not (
            dt > 1.0e-14
            and min(z[:2]) > 0
            and not (z[5] or z[15] or z[16])
            and np.isfinite(z).all()
        ):
            write(
                self.dir / "safety_failure.json",
                dict(step=step, stage=k + 1, dt=dt, stats=str(z[:23])),
            )
            raise ArithmeticError(("DG safety", self.id, step, k, z[:18]))
        if self.m == "G":
            change = diag["changed_edges"]
            if change:
                self.newchanges.append((step, k + 1, row["time"], self.obs.ids()))
            # Snapshot only the coarse/transition runs, never stage-by-stage fields.
            if self.n <= 48 or change:
                tags = []
                if not change and "control" not in self.snaps and "control" not in self.proposed:
                    tags.append("control")
                if change:
                    if "first" not in self.snaps and "first" not in self.proposed:
                        tags.append("first")
                    if diag["max_flux_change"] > self.newpeak:
                        self.newpeak = diag["max_flux_change"]
                        tags.append("max")
                if tags:
                    snap = dict(
                        run_id=self.id,
                        n=self.n,
                        step=step,
                        stage=k + 1,
                        dt=dt,
                        mix=mix,
                        time=row["time"],
                        t0=t,
                        O=e.o.get(),
                        V=e.u.get(),
                        A=e.a.get(),
                        fp=e.before.get(),
                        fs=e.FS.get(),
                        fg=e.F.get(),
                        bound=e.bound.get(),
                        grad=e.grad.get(),
                        shock=e.shock.get(),
                        x=coords(self.n),
                        changed_edges=change,
                        max_flux_change=diag["max_flux_change"],
                    )
                    for tag in tags:
                        self.proposed[tag] = snap
        return True

    def end(self, accepted):
        e = self.e
        if accepted:
            for row in self.pending:
                row["accepted"] = 1
            self.changes.extend(self.newchanges)
            self.snaps.update(self.proposed)
            self.peak = self.newpeak
            if self.tracing:
                self.trace.append((self.wy @ e.u[..., 0]).get())
        else:
            e.u[:] = e.o
            self.reject += 1
        self.logs.extend(self.pending)
        self.proposed.clear()

    def finish(self, dt, initial, ref, refinfo, policy, phase, version):
        e = self.e
        state = e.u.get()
        accepted = [r for r in self.logs if r["accepted"]]
        check(len(accepted) == 3 * len(dt), "missing stage")
        err = errors(state, ref, self.n)
        drift = balance(state, initial, 0, False)
        check(
            drift < 1e-9 and abs(dt.sum() - T) < 1e-10, "mass/momentum/energy or terminal mismatch"
        )
        active = self.m == "G"
        changes = sum(r["changed_edges"] for r in accepted) if self.guard else "NA"
        meta = dict(
            run_id=self.id,
            n=self.n,
            method=self.m,
            dt_mode=self.d,
            T=T,
            steps=len(dt),
            retries=self.reject,
            dt_max=float(dt.max()),
            dt_mean=float(dt.mean()),
            dt_min=float(dt.min()),
            balance=drift,
            rho_L1=err[0],
            rho_L2=err[1],
            u_L1=err[2],
            reference=refinfo,
            policy=policy,
            phase=phase,
            version=version,
            Z=max(r["max_sensor"] for r in accepted),
            changed=changes,
            raw=sum(r["raw_marks"] for r in accepted),
            expanded=sum(r["expanded_marks"] for r in accepted),
            calls=sum(r["calls"] for r in accepted),
            fallback=sum(r["fallback"] for r in accepted),
            min_rho=min(r["min_rho"] for r in accepted),
            min_p=min(r["min_p"] for r in accepted),
        )
        out = self.dir
        table(out / "stages.csv", self.logs)
        save(
            out / "final.npz",
            True,
            method=self.m,
            n=self.n,
            div=self.d,
            T=T,
            run_id=self.id,
            x=coords(self.n),
            state=state,
            dt=dt,
            phase=phase,
            time_policy=policy,
        )
        if self.tracing:
            save(out / "trace.npz", True, time=np.cumsum(dt), rho=np.stack(self.trace))
        if active:
            lens = np.array([len(q[3]) for q in self.changes], dtype=int)
            ids = (
                np.concatenate([q[3] for q in self.changes])
                if self.changes
                else np.empty(0, np.int32)
            )
            check(len(ids) == changes, "changed-edge archive completeness")
            save(
                out / "changes.npz",
                True,
                edge_id=ids,
                **{
                    name: np.repeat(np.asarray([q[j] for q in self.changes], dtype=ty), lens)
                    for j, (name, ty) in enumerate(
                        [("step", np.int32), ("stage", np.int8), ("time", float)]
                    )
                }
            )
            if self.snaps:
                if changes:
                    check({"first", "max"} <= self.snaps.keys(), "missing intervention")
                results = {}
                for tag, snap in self.snaps.items():
                    path = out / (tag + ".npz")
                    save(path, True, **snap)
                    results[tag] = replay.audit(path, out / (tag + "_edges.csv"))
                write(out / "replay.json", results)
            if self.n == 48 and self.d == 1 and policy == "base" and not phase:
                check(set(self.snaps) == {"first", "max", "control"}, "need three N48 stages")
        write(out / "summary.json", meta)
        seal(out, meta, files_for(out))
        print(
            "DONE",
            self.id,
            "steps",
            len(dt),
            "rho_L2",
            err[1],
            "Z",
            meta["Z"],
            "changed",
            changes,
            flush=True,
        )
        return meta


def compare(p, off, step, k):
    e = p.e
    b = off.e
    pairs = ((e.F, b.before), (e.a, b.a))
    raw = cp.stack([x for a, c in pairs for x in (cp.abs(a - c).max(), cp.abs(a).max())]).get()
    df, sf, da, sa = map(float, raw)
    row = dict(step=step, stage=k + 1, flux_diff=df, flux_scale=sf, state_diff=da, state_scale=sa)
    for key in ("calls", "fallback", "physical_raw", "bad", "entropy_bad"):
        row[key + "_match"] = int(p.pending[-1][key] == off.pending[-1][key])
    if (
        not np.isfinite(raw).all()
        or df > 128 * EPS * max(1.0, sf)
        or da > 128 * EPS * max(1.0, sa)
        or any(not val for name, val in row.items() if name.endswith("_match"))
    ):
        write(off.dir / "first_difference.json", row)
        save(
            off.dir / "first_difference.npz",
            True,
            O=e.o.get(),
            V=e.u.get(),
            P=e.F.get(),
            off=b.before.get(),
            P_state=e.a.get(),
            off_state=b.a.get(),
            off_input=b.u.get(),
        )
        raise ArithmeticError(("bypass differs from P", row))
    return row


def execute(root, task, version, policy="base", phase=0.0):
    n, d, labels = task
    folders = [root / run_id(n, d, label, policy, phase) for label in labels]
    if all((f / "DONE").exists() for f in folders):
        records = [verified(f) for f in folders]
        check(
            all(q["version"] == version for q in records), "cannot resume with a different solver"
        )
        return records
    check(not any(f.exists() for f in folders), "Use an empty output directory")
    init = exact(n, 0.0, phase)
    ref = exact(n, T, phase)
    high = reference_check(n, ref, phase)
    runs = [Track(root, m, n, d, init, policy, phase) for m in labels]
    bypass = labels == ("P", "G-off")
    check(
        len(labels) == 1 or bypass or (policy == "common" and labels == ("U", "P", "G")),
        "unexpected coupling",
    )
    accepted = []
    comparisons = []
    cap = T / steps(n) / d
    t = 0.0
    started = time.monotonic()
    print("START", n, d, labels, policy, phase, "nominal steps", steps(n) * d, flush=True)
    # Optional common-time refinements use dyadic children of every nominal
    # interval, splitting an interval again jointly whenever a safety test fails.
    splits = []
    while T - t > 1e-13:
        if policy == "common":
            if not splits:
                splits = [min(T - t, T / steps(n)) / d] * d
            proposed = splits.pop()
        else:
            proposed = cap
        bound = min(proposed, T - t)
        step = len(accepted) + 1
        attempt = 0
        while True:
            attempt += 1
            safe = min(r.begin() for r in runs)
            if policy == "common":
                while bound > safe:
                    bound *= 0.5
                    splits.append(bound)
            else:
                bound = min(bound, safe)
            check(bound > 1e-14, "time step collapse")
            ok = True
            candidates = []
            for k in range(3):
                status = [r.stage(bound, t, k, step, attempt) for r in runs]
                if bypass:
                    check(status[0] == status[1], "P/G-off disagree on stage safety")
                    candidates.append(compare(*runs, step, k))
                if not all(status):
                    ok = False
                    break
                for r in runs:
                    r.e.u, r.e.a = r.e.a, r.e.u
            for r in runs:
                r.end(ok)
            if ok:
                comparisons.extend(candidates)
                break
            if bypass:
                for q in candidates:
                    q.update(accepted=0, attempt=attempt)
                comparisons.extend(candidates)
            bound *= 0.5
            if policy == "common":
                splits.append(bound)
            check(bound > 1e-12, "rejection collapse")
        if bypass:
            for q in candidates:
                q.update(accepted=1, attempt=attempt)
        accepted.append(bound)
        t += bound
        if step % 1000 == 0:
            print(
                "STEP",
                n,
                d,
                labels,
                step,
                round(t / T, 5),
                "seconds",
                round(time.monotonic() - started, 2),
                flush=True,
            )
    if bypass:
        off = runs[1].dir
        table(off / "paired_stages.csv", comparisons)
        good = [q for q in comparisons if q["accepted"]]
        check(len(good) == 3 * len(accepted), "bypass missing stage")
        delta = float(cp.max(cp.abs(runs[0].e.u - runs[1].e.u)))
        write(
            off / "bypass.json",
            dict(
                pass_check=True,
                stages=len(good),
                rejected_stages=len(comparisons) - len(good),
                final_delta=delta,
                **{
                    "max_" + key: max(q[key] for q in good)
                    for key in ("flux_diff", "state_diff", "flux_scale", "state_scale")
                }
            ),
        )
    return [r.finish(np.array(accepted), init, ref, high, policy, phase, version) for r in runs]
