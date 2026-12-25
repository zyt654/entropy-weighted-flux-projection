"""Replay the P trajectory on the accepted time grid to record active constraints."""
import argparse
import csv
from pathlib import Path

import numpy as np

from cases import check, digest
from engine import Engine, balance, release
from gpu import cp
from matrix import T
from records import ROOT, read, release_id, seal, table, verified, write
from trajectory import RK, exact

EPS = np.finfo(np.float64).eps
FLAGS = (
    "density_bound",
    "specific_entropy_floor",
    "edge_entropy",
    "positivity_floor",
    "scalar_fallback",
)
SCRIPT = digest(Path(__file__))


def rows(folder):
    with (folder / "stages.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if int(row["accepted"]):
                yield row


def edge_point(t, x):
    """Store owner ID as well as periodic midpoint; duplicated traces stay distinct."""
    w = len(x)
    d, i = divmod(int(t), w * w)
    iy, ix = divmod(i, w)

    def mid(j, axis):
        length = (x[(j + 1) % w] - x[j]) % 12 if d == axis else 0.0
        return float((x[j] + 0.5 * length + 6.0) % 12 - 6.0)

    return dict(
        edge_id=int(t),
        axis="xy"[d],
        x=mid(ix, 0),
        y=mid(iy, 1),
        interface=int((ix if not d else iy) % 4 == 3),
    )


class Trace:
    """These buffers never alias the committed P flux, entropy residual or statistics."""

    def __init__(self, e, x):
        self.f, self.fs = cp.empty_like(e.F), cp.empty_like(e.F)
        self.r, self.st = cp.empty_like(e.R), cp.empty_like(e.st)
        self.tr = cp.empty((2 * e.N, 12), dtype=cp.float64)
        self.x = x
        self.stages = []
        self.first = {}
        self.combos = np.zeros(32, np.int64)
        self.spatial = np.zeros((2, len(x), 32), np.int64)

    def inspect(self, e, row, z):
        N, w = e.N, len(self.x)
        self.st.set(e.zero)
        e.call(
            "edges",
            2 * N,
            e.u,
            e.grid,
            e.b,
            self.f,
            self.r,
            11,
            -1.0,
            self.st,
            1,
            self.fs,
            self.tr,
        )
        z11 = self.st.get()
        check(
            np.isfinite(z11).all()
            and not (z11[5] or z11[15])
            and np.array_equal(z11[6:9], z[6:9]),
            "m11 safety / line / call / fallback mismatch",
        )
        err, scale = map(float, cp.stack([cp.abs(e.F - self.f).max(), cp.abs(e.F).max()]).get())
        check(
            np.isfinite(scale) and err <= 128 * EPS * max(1.0, scale),
            ("m11 flux mismatch", row["step"], row["stage"], err, scale),
        )
        # Use the untouched FP64 P solver's calls as the denominator.
        # The kernel stores trace rows in physical edge order, d*N+i.
        selected = cp.flatnonzero(self.tr[:, 2])
        trace = self.tr[selected].get()
        ids = selected.get().astype(np.int64, copy=False)
        check(len(ids) == int(z[7]) > 0 and np.isfinite(trace).all(), "trace coverage")
        t = trace.astype(np.int64)
        check(np.array_equal(t, trace), "nonintegral trace")
        # extra.cu fields 8,10,7,9 describe raw candidate checks; field 3
        # is solver status after projection. A fallback is not an input constraint.
        flags = np.stack([t[:, 8], t[:, 10], t[:, 7], t[:, 9], t[:, 3] == 2], axis=1)
        check(
            np.all((flags == 0) | (flags == 1)) and int(flags[:, 4].sum()) == z[8],
            "trace status mismatch",
        )
        code = flags @ np.array([1, 2, 4, 8, 16], np.int64)
        self.combos += np.bincount(code, minlength=32)
        d, i = np.divmod(ids, N)
        ix, iy = i % w, i // w
        face = np.where(d == 0, ix, iy) % 4 == 3
        np.add.at(self.spatial, (d, ix, code), 1)
        # Same-input original high-order target U and actual P. Neither the
        # solution nor time controller is advanced with this scratch flux.
        self.st.set(e.zero)
        e.call(
            "edges",
            2 * N,
            e.u,
            e.grid,
            e.b,
            self.f,
            self.r,
            -1,
            -1.0,
            self.st,
            1,
            self.fs,
            self.tr,
        )
        u = self.f.reshape(-1, 5)[selected].get()
        p = e.F.reshape(-1, 5)[selected].get()
        s = self.fs.reshape(-1, 5)[selected].get()
        delta = abs(p - u).max(axis=1)
        changed = delta > 64 * EPS * np.maximum(1.0, abs(u).max(axis=1))
        scalar_equal = abs(p - s).max(axis=1) <= 64 * EPS * np.maximum(1.0, abs(s).max(axis=1))
        check(np.isfinite(delta).all() and np.isfinite(s).all(), "candidate nonfinite")
        where = dict(step=int(row["step"]), stage=int(row["stage"]), time=float(row["time"]))
        for name, mask in [
            ("call", np.ones(len(ids), bool)),
            ("changed_from_U", changed),
            *zip(FLAGS, flags.T),
        ]:
            if name not in self.first and mask.any():
                self.first[name] = dict(
                    **where, **edge_point(ids[np.flatnonzero(mask)[0]], self.x)
                )
        peak = int(delta.argmax())
        record = dict(
            **where,
            dt=float(row["dt"]),
            calls=len(ids),
            fallback=int(z[8]),
            raw_physical=int(row["physical_raw"]),
            limited_lines=int(z[6]),
            interface_calls=int(face.sum()),
            volume_calls=int((~face).sum()),
            x_calls=int((d == 0).sum()),
            y_calls=int((d == 1).sum()),
            precheck_bad=int(t[:, 0].sum()),
            line_mark=int(t[:, 1].sum()),
            physical_fail=int(t[:, 6].sum()),
            no_trace_reason=int(((code & 15) == 0).sum()),
            multiple_reasons=int((flags[:, :4].sum(axis=1) > 1).sum()),
            changed_from_U=int(changed.sum()),
            matches_S=int(scalar_equal.sum()),
            max_cuts=int(t[:, 11].max()),
            max_flux_delta_U=float(delta[peak]),
            m11_max_flux_diff=err,
            m11_P_flux_scale=scale,
            **edge_point(ids[peak], self.x),
        )
        for j, label in enumerate(FLAGS):
            record[label] = int(flags[:, j].sum())
        for status in range(5):
            record[f"status_{status}"] = int((t[:, 3] == status).sum())
        self.stages.append(record)

    def summarize(self, output):
        def counts(mask, value):
            return dict(
                code=int(mask),
                **{label: (int(mask) >> i) & 1 for i, label in enumerate(FLAGS)},
                calls=int(value),
            )

        combos = [counts(c, v) for c, v in enumerate(self.combos)]
        locations = [
            dict(
                direction="xy"[d],
                x_node=int(j),
                x_owner=float(self.x[j]),
                **counts(c, self.spatial[d, j, c]),
            )
            for d, j, c in zip(*np.nonzero(self.spatial))
        ]
        table(output / "constraints.csv", self.stages)
        table(output / "intersections.csv", combos)
        table(output / "positions.csv", locations)
        total = {
            key: sum(r[key] for r in self.stages)
            for key in (
                *FLAGS,
                "calls",
                "fallback",
                "physical_fail",
                "multiple_reasons",
                "no_trace_reason",
                "interface_calls",
                "volume_calls",
                "x_calls",
                "y_calls",
                "changed_from_U",
                "matches_S",
                "precheck_bad",
                "limited_lines",
                "status_0",
                "status_1",
                "status_2",
                "status_3",
                "status_4",
            )
        }
        check(total["calls"] == self.combos.sum() == self.spatial.sum(), "histogram total")
        pairwise = {
            a + "__" + b: sum(r["calls"] for r in combos if r[a] and r[b])
            for k, a in enumerate(FLAGS)
            for b in FLAGS[k + 1 :]
        }
        return dict(
            totals=total,
            pairwise_inclusive=pairwise,
            first=self.first,
            peak_stage=max(self.stages, key=lambda r: r["max_flux_delta_U"]),
            max_m11_P_flux_diff=max(r["m11_max_flux_diff"] for r in self.stages),
            call_stages=len(self.stages),
        )


def replay(folder, output, meta, source_id):
    if (output / "DONE").exists():
        old = verified(output)
        check(
            (old["source_done"], old["diagnostic_sha256"]) == (source_id, SCRIPT),
            f"Use a separate output for revised data or code: {output}",
        )
        return old
    output.mkdir(parents=True, exist_ok=True)
    with np.load(folder / "final.npz", allow_pickle=False) as data:
        n, phase = int(data["n"]), float(data["phase"])
        check(
            str(data["method"]) == "P"
            and str(data["run_id"]) == folder.name
            and float(data["T"]) == T
            and n == meta["n"],
            "input identity",
        )
        x, dt, final = data["x"].reshape(-1), data["dt"], data["state"]
    check(
        len(dt) == meta["steps"] and len(x) == 4 * n and min(dt) > 0 and abs(dt.sum() - T) < 1e-10,
        "accepted dt",
    )
    initial = exact(n, 0.0, phase)
    engine = Engine(initial, 3, 12 / n, 0, 1.0)
    audit = Trace(engine, x)
    logged = rows(folder)
    time = 0.0
    for step, h in enumerate(dt, 1):
        engine.o[:] = engine.u
        for stage, mix in enumerate(RK, 1):
            row = next(logged)
            check(
                row["run_id"] == folder.name
                and int(row["step"]) == step
                and int(row["stage"]) == stage
                and float(row["dt"]) == h
                and abs(time - float(row["t0"])) <= 1e-13,
                "accepted stage clock",
            )
            e = engine
            e.prep(1)
            e.call("edges", 2 * e.N, e.u, e.grid, e.b, e.F, e.R, 3, -1.0, e.st, 1, e.FS, e.st)
            e.call("update", e.N, e.u, e.o, e.a, e.grid, e.F, e.R, h, mix, e.st, 1)
            e.call("entropy", e.nc, e.grid, e.R, e.st, 1)
            z = e.st.get()
            check(
                np.isfinite(z).all()
                and min(z[:2]) > 0
                and not (z[5] or z[15] or z[16])
                and h * z[2] / e.h <= 1.000000001,
                ("P safety", step, stage),
            )
            check(
                tuple(z[6:9]) == tuple(int(row[k]) for k in ("lines", "calls", "fallback")),
                ("P replay counters", step, stage, z[6:9]),
            )
            if z[7]:
                audit.inspect(e, row, z)
            e.u, e.a = e.a, e.u
        time += h
    check(next(logged, None) is None, "extra accepted stages")
    now = engine.u.get()
    drift = balance(now, initial, 0, False)
    err = float(abs(now - final).max())
    scale = float(abs(final).max())
    check(err <= 128 * EPS * max(1.0, scale) and drift < 1e-9, ("P final mismatch", err, drift))
    result = audit.summarize(output)
    check(all(result["totals"][k] == meta[k] for k in ("calls", "fallback")), "summary mismatch")
    result.update(
        run_id=folder.name,
        n=n,
        dt_mode=meta["dt_mode"],
        steps=len(dt),
        replayed_stages=3 * len(dt),
        source_done=source_id,
        version=meta["version"],
        diagnostic_sha256=SCRIPT,
        max_final_diff=err,
        final_scale=scale,
        balance=drift,
        flags_order_low_to_high=FLAGS,
        interpretation="Only called edges in accepted P stages. Four candidate checks may overlap. "
        "Positivity is the trace <= floor flag. Edge entropy uses the post-clamp RHS. "
        "Fallback is final status 2, not an input constraint. An edge matching S may have other status. "
        "positions.csv groups by positive-axis edge owner x and direction; intersections.csv is exclusive. "
        "First and peak locations are periodic edge midpoints. Maxima in constraints.csv refer to P versus U.",
    )
    check(source_id == digest(folder / "DONE"), "input changed while reading")
    write(output / "summary.json", result)
    seal(
        output,
        result,
        [
            output / name
            for name in ("constraints.csv", "intersections.csv", "positions.csv", "summary.json")
        ],
    )
    return verified(output)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    runs, out = args.runs.resolve(), args.output.resolve()
    check(
        runs.is_dir() and not out.is_relative_to(runs) and not out.is_relative_to(ROOT),
        "use a separate diagnostic directory outside runs and src",
    )
    version = release_id()

    out.mkdir(parents=True, exist_ok=True)
    pending = []
    index = dict(version=version, diagnostic_sha256=SCRIPT, runs={}, zero_calls={}, complete=False)
    for done in sorted(runs.glob("*/DONE")):
        if read(done)["meta"]["method"] != "P":
            continue
        folder = done.parent
        meta = verified(folder)
        check(
            meta["run_id"] == folder.name and meta["version"] == version, "input release or path"
        )
        if not meta["calls"]:
            index["zero_calls"][folder.name] = digest(done)
        else:
            pending.append((folder, meta, digest(done)))
    check(pending or index["zero_calls"], "no sealed P trajectories")
    write(out / "index.json", index)
    for folder, meta, sha in sorted(pending, key=lambda item: (item[1]["n"] != 48, item[0].name)):
        print("REPLAY", folder.name, meta["calls"], flush=True)
        summary = replay(folder, out / folder.name, meta, sha)
        release()
        index["runs"][folder.name] = digest(out / folder.name / "DONE")
        write(out / "index.json", index)
        print("VERIFIED", folder.name, summary["totals"], summary["max_final_diff"], flush=True)
    index["complete"] = True
    write(out / "index.json", index)
    print("COMPLETE", len(index["runs"]), "zero calls", len(index["zero_calls"]), flush=True)


if __name__ == "__main__":
    main()
