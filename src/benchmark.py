"""Matched-input timing trials. Cost unit is one accepted SSPRK3 step.

The same CUDA stream brackets continuous steps, including CFL synchronizations.
No file I/O, snapshot transfer or method setup occurs inside the timed interval.
Stage timings are separate frozen first-stage replays.
"""
import argparse
import csv
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np

import solve
from cases import Job, check, digest, initial
from gpu import cp

ROOT = Path(__file__).resolve().parent
METHODS = ("scalar", "linchan", "hennemann", "sequential", "proj", "guard")
PARTS = (
    "prepare",
    "edges",
    "compression",
    "budget",
    "restrict_flux",
    "update",
    "capcheck",
    "entropy",
)
INPUTS = {
    (code, n, k)
    for code, ns in [("E1", (48, 96)), ("A2", (12, 16, 24)), ("B2", (12, 16, 24))]
    for n in ns
    for k in (30, 50)
}


def atomic_json(path, data):
    tmp = path.with_suffix(".new")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def table(path, rows):
    if not rows:
        return
    tmp = path.with_suffix(".new")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def release():
    cp.cuda.get_current_stream().synchronize()
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()


class Step:
    """One independent solver working set per method, no saved input on device."""

    def __init__(self, j, fixed):
        self.j = j
        self.K = solve.kernels()
        self.stream = cp.cuda.get_current_stream()
        self.events = [cp.cuda.Event() for _ in range(9)]
        D = self.D = j.c.D
        n = j.n
        N = self.N = 2 * j.hnodes**D
        nc = self.nc = 2 * n**D
        m = self.m = j.kernel
        pool = cp.get_default_memory_pool()
        before = pool.used_bytes()
        self.fixed = cp.asarray(fixed)
        self.u, self.o, self.a = [cp.empty_like(self.fixed) for _ in range(3)]
        grid = np.zeros(1, dtype=np.dtype("i4,i4,i4,i4,i4,f8,f8,u8", align=True))
        grid[0] = (2 * j.hnodes, j.hnodes, N, D, j.bc, 1 / n, j.c.jmp[1], self.fixed.data.ptr)
        check(grid.itemsize == 48, "grid ABI")
        self.G = cp.asarray(grid.view("u1"))
        self.st = cp.zeros(668)
        self.zero = np.zeros(668)
        self.zero[:2] = 1e100
        self.F = cp.empty((D, N, 5))
        self.R = cp.empty(((4 * D if m == 5 else D) + 2, N))
        self.b = cp.empty((N, 5))
        self.mark = cp.zeros(nc, cp.int32)
        self.blend = cp.zeros(nc)
        self.FS = self.st
        if m == 10:
            self.FS = cp.empty((D, N, 5))
            self.shock = cp.zeros(nc, cp.int32)
            self.grad = cp.empty((N, 5))
            self.bound = cp.empty(2 * N)
        self.stream.synchronize()
        self.peak_bytes = pool.used_bytes() - before

    def call(self, k, num, *args):
        self.K[k](
            ((num + 127) // 128,),
            (128,),
            tuple(np.int32(v) if type(v) is int else v for v in args),
        )

    def prep(self, obs):
        if obs:
            self.st.set(self.zero)
        else:
            self.st[:23].set(self.zero[:23])
        self.mark.fill(0)
        if self.m == 6:
            self.call("modal", self.nc, self.u, self.G, self.blend, *self.j.modal)
        else:
            self.call("sense", self.N, self.u, self.G, self.mark)
        self.call("bounds", self.N, self.u, self.G, self.mark, self.b, self.st, self.m, self.blend)

    def run(self, x, count, obs=0, stage=False):
        check(obs in (0, 1) and count >= 1 and (not stage or count == 1), "bad trial")
        N, D, nc, m = self.N, self.D, self.nc, self.m
        st, G = self.st, self.G
        o, F, R, FS = self.o, self.F, self.R, self.FS
        call = self.call
        ev = self.events
        self.u.set(x)
        self.st.set(self.zero)
        n = self.j.n
        factor = self.j.dt_factor
        accepted = rejected = 0
        t = 0.0
        cfl = 0.0
        minrho = minp = 1e100
        if stage:
            o[:] = self.u
            self.prep(obs)
            dt = factor * (1 / n) / float(st[2])
        self.stream.synchronize()
        t0 = time.perf_counter_ns()
        ev[0].record()
        while accepted < count:
            if not stage:
                o[:] = self.u
            for rk, mix in enumerate((0.0,) if stage else (0.0, 0.75, 1 / 3)):
                self.prep(obs)
                if not stage and rk == 0:
                    dt = factor * (1 / n) / float(st[2])
                if stage:
                    ev[1].record()
                u, a = self.u, self.a
                call("edges", D * N, u, G, self.b, F, R, m, -1.0, st, obs, FS, st)
                if stage:
                    ev[2].record()
                if m == 10:
                    self.shock.fill(0)
                    call("compression", N, u, G, self.shock, *self.j.guard[:2])
                    if stage:
                        ev[3].record()
                    call(
                        "budget",
                        N,
                        u,
                        o,
                        G,
                        F,
                        FS,
                        self.shock,
                        self.grad,
                        self.bound,
                        dt,
                        mix,
                        st,
                        obs,
                        self.j.guard[2],
                    )
                    if stage:
                        ev[4].record()
                    call("restrict_flux", D * N, u, G, F, FS, self.grad, self.bound, R, st, obs)
                    if stage:
                        ev[5].record()
                if m == 5:
                    call("greedy", D * N, u, G, F, R, st, obs)
                call("update", N, u, o, a, G, F, R, dt, mix, st, obs)
                if stage:
                    ev[6].record()
                if m == 10:
                    call("capcheck", N, a, G, self.bound, st, obs)
                if stage and m == 10:
                    ev[7].record()
                call("entropy", nc, G, R, st, obs)
                if stage:
                    ev[8].record()
                v = st.get() if obs else st[:23].get()
                cf = v[2] * n * dt
                if cf > 1.000000001:
                    factor *= 0.5
                    check(not stage and factor > 1e-4, "CFL collapse")
                    rejected += 1
                    self.u[:] = o
                    break
                check(
                    dt > 1e-14
                    and not (v[5] or v[15] or v[16])
                    and min(v[:2]) > 0
                    and np.isfinite(v).all(),
                    (self.j.name, accepted, rk, v[:23]),
                )
                self.u, self.a = a, u
                cfl = max(cf, cfl)
                minrho = min(minrho, v[0])
                minp = min(minp, v[1])
            else:
                t += dt
                accepted += 1
                factor = min(self.j.dt_factor, factor * 1.1)
        if not stage:
            ev[8].record()
        ev[8].synchronize()
        host_ms = (time.perf_counter_ns() - t0) * 1e-6
        elapsed = lambda i, j: float(cp.cuda.get_elapsed_time(ev[i], ev[j]))
        event_ms = elapsed(0, 8)
        row = dict(
            method=self.j.method,
            observe=obs,
            ms_step=event_ms / count,
            host_ms_step=host_ms / count,
            event_ms=event_ms,
            host_ms=host_ms,
            accepted=accepted,
            rejected=rejected,
            elapsed_t=t,
            max_cfl=float(cfl),
            minrho=float(minrho),
            minp=float(minp),
            peak_bytes=int(self.peak_bytes),
        )
        if stage:
            cuts = list(range(9)) if m == 10 else [0, 1, 2, 2, 2, 2, 6, 6, 8]
            for i, name in enumerate(PARTS):
                a, b = cuts[i : i + 2]
                row[name + "_ms"] = elapsed(a, b) if a != b else 0.0
        # Verify disabled atomics without ever transferring unused slots in the clock.
        if not obs:
            z = st.get()
            check(
                not np.any(z[6:15]) and not np.any(z[17:]), "unexpected diagnostics in clean trial"
            )
        u = self.u.get()
        check(np.isfinite(u).all(), "nonfinite final state")
        row["terminal_sha256"] = hashlib.sha256(u).hexdigest()
        return row


def sequence(methods, round_no, start_reverse):
    # Within each snapshot use alternating forward/reverse orders. The second
    # input of every mesh reverses the 5th (unpaired) round's direction.
    return methods[::-1] if (round_no + start_reverse) % 2 else methods


def measure(code, n, frame, x, smoke, extra):
    key = dict(code=code, n=n, frame=frame)
    start_reverse = int(frame == 50)
    timings = []
    stages = []
    paired = []
    fixed = initial(Job(code, "proj", n))
    rounds = 5
    count = 2 if smoke else (10 if n == 24 and code != "E1" else 20)
    workloads = {m: Step(Job(code, m, n), fixed) for m in METHODS}
    for m in METHODS:
        workloads[m].run(x, 1 if smoke else 5)
    signature = {}

    def record(group, trial):
        signature_key = (group, trial["method"])
        terminal = trial["terminal_sha256"]
        check(
            signature.setdefault(signature_key, terminal) == terminal,
            (group, "nonrepeatable output or observe mismatch", trial),
        )

    for k in range(rounds):
        order = sequence(METHODS, k, start_reverse)
        for pos, m in enumerate(order):
            row = workloads[m].run(x, count)
            record("step", row)
            timings.append(dict(**key, trial=k, order=",".join(order), position=pos, **row))
    for m in ("proj", "guard"):
        workloads[m].run(x, 1, stage=True)
    for k in range(6):
        order = sequence(("proj", "guard"), k, start_reverse)
        for pos, m in enumerate(order):
            trial = workloads[m].run(x, 1, stage=True)
            record("stage", trial)
            stages.append(dict(**key, pair=k, order=",".join(order), position=pos, **trial))
    if extra:
        methods = tuple(m for m in METHODS if m != "sequential")
        for m in methods:
            workloads[m].run(x, 1 if smoke else 5, 1)
        for k in range(rounds):
            for pos, m in enumerate(sequence(methods, k, start_reverse)):
                rows = {}
                order = sequence((0, 1), k, pos)
                for obs in order:
                    trial = workloads[m].run(x, count, obs)
                    record("step", trial)
                    rows[obs] = trial
                check(rows[0]["elapsed_t"] == rows[1]["elapsed_t"], "physical time mismatch")
                paired.append(
                    dict(
                        **key,
                        trial=k,
                        position=pos,
                        order=",".join(map(str, order)),
                        method=m,
                        accepted=count,
                        off_ms=rows[0]["ms_step"],
                        on_ms=rows[1]["ms_step"],
                        overhead_pct=100 * (rows[1]["ms_step"] / rows[0]["ms_step"] - 1),
                        host_off_ms=rows[0]["host_ms_step"],
                        host_on_ms=rows[1]["host_ms_step"],
                        max_abs_diff=0.0,
                        terminal_sha256=rows[0]["terminal_sha256"],
                    )
                )
    summary = []
    for m in METHODS:
        sub = [r for r in timings if r["method"] == m]

        def stats(field):
            a, b, c = np.percentile([r[field] for r in sub], [25, 50, 75])
            return float(b), float(c - a)

        cuda, iqr = stats("ms_step")
        wall, wiqr = stats("host_ms_step")
        summary.append(
            dict(
                **key,
                method=m,
                observe=0,
                ms_step=cuda,
                iqr_ms=iqr,
                host_ms_step=wall,
                host_iqr_ms=wiqr,
                steps_per_round=count,
                rounds=rounds,
                peak_bytes=sub[0]["peak_bytes"],
            )
        )
    return dict(step=summary, trials=timings, stage=stages, observe=paired)


def run(out, inputs, smoke=False, extra_trials=False):
    out.mkdir(parents=True, exist_ok=True)
    rec = out / "records"
    rec.mkdir(exist_ok=True)
    source = {
        p: digest(ROOT / p)
        for p in (
            "benchmark.py",
            "extra.cu",
            "guard.cu",
            "solve.py",
            "monitor.cuh",
            "pre.cuh",
            "common_math.h",
            "five.h",
            "cases.py",
            "gpu.py",
            "channel.py",
        )
    }
    env = dict(source=source, smoke=smoke, extra_trials=extra_trials)
    if smoke:
        index = [dict(job="A2_proj_n4", fraction=5 / 6, frame=50, t=0.002)]

    else:
        index = []

        for code, n, frame in sorted(INPUTS):
            job = Job(code, "proj", n)
            folder = inputs / job.name
            with np.load(folder / "history.npz", allow_pickle=False) as history:
                times = history["times"]
                check(len(times) in (31, 61), job.name)
                k = frame * (len(times) - 1) // 60
                index.append(
                    dict(
                        job=job.name,
                        frame=frame,
                        k=k,
                        t=float(times[k]),
                        fraction=frame / 60,
                        sha256=str(history["frame_hashes"][k]),
                    )
                )
    combined = {k: [] for k in ("trials", "step", "stage", "observe")}

    for i, r in enumerate(index):
        code = r["job"][:2]
        n = int(r["job"].split("_n")[-1])
        frame = int(r["frame"])
        j = Job(code, "proj", n)
        check(j.name == r["job"] and abs(r["fraction"] - frame / 60) < 1.0e-13, "snapshot id")
        if not smoke:
            f = inputs / j.name / f"{r['k']:03d}.npy"
            check(
                abs(r["t"] - j.final * frame / 60) < 1.0e-13 and digest(f) == r["sha256"],
                "snapshot metadata/hash",
            )
            x = np.load(f, allow_pickle=False)
        else:
            import tempfile

            with tempfile.TemporaryDirectory(dir=out) as tmp:
                x = solve.solve(Job(code, "proj", n, 2), Path(tmp), smoke=r["t"])
            r["sha256"] = hashlib.sha256(x).hexdigest()
        check(
            x.shape == j.shape and x.dtype == np.float64 and np.isfinite(x).all(), "snapshot shape"
        )
        path = rec / f"{j.name}_{frame:03d}.json"
        if path.exists():
            row = json.loads(path.read_text(encoding="utf-8"))
            check(row["env"] == env and row["input"] == r, "stale benchmark record")
        else:
            print("BENCHMARK_START", i + 1, len(index), j.name, frame, flush=True)
            extra = smoke or (extra_trials and code in ("A2", "B2") and n == 16 and frame == 50)
            row = dict(env=env, input=r, **measure(code, n, frame, x, smoke, extra))
            atomic_json(path, row)
            release()
        for k in combined:
            combined[k].extend(row[k])
        print("BENCHMARK_OK", i + 1, len(index), j.name, frame, flush=True)
    for k, v in combined.items():
        table(out / (k + ".csv"), v)

    expected = dict(
        trials=30 * len(index),
        step=6 * len(index),
        stage=12 * len(index),
        observe=25 if smoke else 50 if extra_trials else 0,
    )
    check(expected == {k: len(v) for k, v in combined.items()}, "incomplete benchmark")
    checks = dict(
        env=env,
        counts=expected,
        max_active_solver_bytes=max(s["peak_bytes"] for s in combined["step"]),
        states=len(index),
        inputs=[r["sha256"] for r in index],
        paired_observe_bitwise=bool(combined["observe"]),
        passed=True,
    )
    atomic_json(out / "checks.json", checks)
    print("BENCHMARK_COMPLETE", expected, flush=True)
    return checks


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--inputs", type=Path, default=Path("results"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--extra-trials", action="store_true")
    opt = ap.parse_args()
    run(opt.out, opt.inputs, opt.smoke, opt.extra_trials)
