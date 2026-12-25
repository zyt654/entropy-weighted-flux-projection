"""Recover endpoint diagnostics from saved edge histories."""
import argparse
import csv
from pathlib import Path

import numpy as np

from cases import check, digest
from records import load, release_id, save, seal, verified, write

# Read only the sorted subset claimed to have changed. The original changed
# kernel counts *all* edges independently, so membership plus strict ordering
# plus this total proves that no changed edge has been missed or duplicated.
DETAIL = r"""
DEV double ed_margin(const Grid& gg,V *O,V *U,V *P,double *bounds,int i,double dt,double b){
 Grid G=gg;
 double cap=bounds[G.N+i];
 if(cap<0.)return 0.;
 V du={};
 for(int d=0;d<2;d++){
   int k=G.nb(i,d,-1),off=d*G.N;
   du=du+(P[off+k]-P[off+i])*(2/wt[G.pos(i,d)%4]);
 }
 V q=(U[i]+du*(dt/G.h))*(1-b)+O[i]*b;
 return q.r>0.?cap-q.p():__longlong_as_double(0x7ff8000000000000LL);
}
KERNEL void ed_detail(int count,int *ids,const Grid *gg,V *O,V *U,
    V *P,V *FS,V *FG,V *grad,double *bound,double dt,double b,double *rows){
 int row=ID;if(row>=count)return;
 Grid G=*gg;int edge=ids[row],i=edge%G.N,k=G.nb(i,edge/G.N,1);
 V diff=P[edge]-FS[edge];
 double l=grad[i].dot(diff)<0.?bound[i]:1.;
 double r=grad[k].dot(diff)>0.?bound[k]:1.;
 double gap=0.,scale=1.;
 for(int j=0;j<5;j++){
   gap=max(gap,abs(P[edge][j]-FG[edge][j]));
   scale=max(scale,abs(P[edge][j]));
 }
 double *out=rows+7*row;
 out[0]=l;out[1]=r;
 out[2]=(bound[G.N+i]>=0.?1.:0.)+(bound[G.N+k]>=0.?2.:0.);
 out[3]=ed_margin(G,O,U,P,bound,i,dt,b);
 out[4]=ed_margin(G,O,U,P,bound,k,dt,b);
 out[5]=gap;out[6]=scale;
}
"""


def accepted(folder):
    with (folder / "stages.csv").open(encoding="utf-8-sig", newline="") as fp:
        for row in csv.DictReader(fp):
            if int(row["accepted"]):
                yield row


def collect(folder, meta, dest, origin, code):
    from engine import Engine, cuda_source
    from gpu import cp, module
    from trajectory import RK, exact

    source = load(folder / "final.npz")
    index = load(folder / "changes.npz")
    rid, n, total = meta["run_id"], int(meta["n"]), int(meta["changed"])
    dtlist, phase = source["dt"], float(source["phase"])
    check(
        str(source["method"]) == "G"
        and str(source["run_id"]) == rid
        and int(source["n"]) == n
        and phase == float(meta["phase"])
        and len(dtlist) == meta["steps"]
        and np.isfinite(dtlist).all()
        and (dtlist > 0).all(),
        "wrong trajectory or time grid",
    )
    check(
        all(index[k].shape == (total,) for k in ("step", "stage", "time", "edge_id"))
        and index["edge_id"].dtype == np.int32,
        "wrong edge index format",
    )
    e = Engine(exact(n, 0.0, phase), 10, 12 / n, 0, 1.0, detail=True)
    N, op, G, st = e.N, e.call, e.grid, e.st
    func = module(cuda_source() + "\n" + DETAIL).get_function("ed_detail")
    data = {
        k: np.empty(total, dtype=np.float64)
        for k in ("theta", "margin_left", "margin_right", "gap", "theta_request_gap")
    }
    data.update({k: np.empty(total, dtype=np.uint8) for k in ("decider", "active", "both_safe")})
    rows = accepted(folder)
    ptr, clock, changed_stages = 0, 0.0, 0
    for step, dt0 in enumerate(dtlist, 1):
        dt = float(dt0)
        e.o[:] = e.u
        for stage, mix in enumerate(RK, 1):
            row = next(rows, None)
            label = (rid, step, stage)
            check(
                row is not None
                and row["run_id"] == rid
                and int(row["step"]) == step
                and int(row["stage"]) == stage
                and float(row["dt"]) == dt
                and float(row["t0"]) == clock
                and float(row["time"]) == clock + (0.0, 1.0, 0.5)[stage - 1] * dt,
                ("clock", label),
            )
            count = int(row["changed_edges"])
            check(0 <= count <= 2 * N and ptr + count <= total, ("edge range", label))
            # Replay only accepted attempts. The solver restores O on every retry.
            e.prep(1)
            op("edges", 2 * N, e.u, G, e.b, e.F, e.R, e.m, -1.0, st, 1, e.FS, st)
            e.shock.fill(0)
            op("compression", N, e.u, G, e.shock, 0.08, 0.02)
            op("budget", N, e.u, e.o, G, e.F, e.FS, e.shock, e.grad, e.bound, dt, mix, st, 1, 0.5)
            e.before[:] = e.F
            op("restrict_flux", 2 * N, e.u, G, e.F, e.FS, e.grad, e.bound, e.R, st, 1)
            e.changed.fill(0)
            e.diff.fill(0)
            op("changed", 2 * N, G, e.before, e.F, e.diff, e.changed)
            op("update", N, e.u, e.o, e.a, G, e.F, e.R, dt, mix, st, 1)
            op("capcheck", N, e.a, G, e.bound, st, 1)
            op("entropy", e.nc, G, e.R, st, 1)
            z = st.get()
            num, gap = e.diff.get()
            check(
                np.isfinite(z).all()
                and min(z[:2]) > 0
                and not (z[5] or z[15] or z[16])
                and z[2] * (1 / e.h) * dt <= 1.000000001,
                ("stage safety", label),
            )
            check(
                num == count
                and gap == float(row["max_flux_change"])
                and int(row["theta_lt_one"]) == z[664]
                and int(row["expanded_marks"]) * 16 == z[663]
                and int(row["fallback"]) == z[8]
                and int(row["calls"]) == z[7]
                and float(row["min_rho"]) == z[0]
                and float(row["min_p"]) == z[1],
                ("original stage mismatch", label, num, gap),
            )
            if count:
                changed_stages += 1
                sl = slice(ptr, ptr + count)
                ids = index["edge_id"][sl]
                check(
                    ids[0] >= 0
                    and ids[-1] < 2 * N
                    and (ids[1:] > ids[:-1]).all()
                    and (index["step"][sl] == step).all()
                    and (index["stage"][sl] == stage).all()
                    and (index["time"][sl] == float(row["time"])).all(),
                    ("edge ordering", label),
                )
                buf = cp.empty((count, 7), dtype=cp.float64)
                func(
                    ((count + 127) // 128,),
                    (128,),
                    (
                        np.int32(count),
                        cp.asarray(ids),
                        G,
                        e.o,
                        e.u,
                        e.before,
                        e.FS,
                        e.F,
                        e.grad,
                        e.bound,
                        np.float64(dt),
                        np.float64(mix),
                        buf,
                    ),
                )
                values = buf.get()
                l, r, bits, ml, mr, delta, scale = values.T
                theta = np.minimum(l, r)
                check(
                    np.isfinite(values).all()
                    and (bits > 0).all()
                    and (theta >= 0).all()
                    and (theta < 1).all()
                    and (delta > 64 * np.finfo(float).eps * scale).all()
                    and delta.max() == gap,
                    ("membership", label),
                )
                who = np.where(l < r, 1, np.where(l > r, 2, 3))
                active = bits.astype(np.uint8)
                safe = (ml >= 0) & (mr >= 0)  # inactive margins are zero only inside this kernel
                for name, mask in [
                    ("left_decides", who == 1),
                    ("right_decides", who == 2),
                    ("both_decide", who == 3),
                    ("all_active_ends_fit_edges", safe),
                    ("left_fits_requests", (l < 1) & (ml >= 0)),
                    ("right_fits_requests", (r < 1) & (mr >= 0)),
                ]:
                    check(mask.sum() == int(row[name]), ("endpoint attribution", label, name))
                data["decider"][sl] = who
                data["active"][sl] = active
                data["both_safe"][sl] = safe
                data["theta"][sl] = theta
                data["gap"][sl] = delta
                data["theta_request_gap"][sl] = np.abs(l - r)
                data["margin_left"][sl] = np.where(active & 1, ml, np.nan)
                data["margin_right"][sl] = np.where(active & 2, mr, np.nan)
                ptr += count
            e.u, e.a = e.a, e.u
        clock += dt
    check(
        next(rows, None) is None and ptr == total and abs(clock - meta["T"]) < 1e-12,
        ("incomplete replay", rid),
    )
    final = e.u.get()
    delta = float(np.max(abs(final - source["state"])))
    check(np.array_equal(final, source["state"]), ("terminal mismatch", rid, delta))
    check(digest(folder / "DONE") == origin, "source seal changed during replay")
    verified(folder)
    result = dict(
        run_id=rid,
        source_done=origin,
        version=meta["version"],
        script_sha256=code,
        source_changes=digest(folder / "changes.npz"),
        changed=total,
        accepted_stages=3 * len(dtlist),
        changed_stages=changed_stages,
        final_delta=delta,
        left=int((data["decider"] == 1).sum()),
        right=int((data["decider"] == 2).sum()),
        both=int((data["decider"] == 3).sum()),
        all_active_fit=int(data["both_safe"].sum()),
        theta_zero_changed=int((data["theta"] == 0).sum()),
        legend=dict(
            index="row j of the matching changes.npz, d*Nnodes+owner",
            decider="1 left, 2 right, 3 tied",
            active="bit 1 left, bit 2 right",
            both_safe="all active endpoints have nonnegative margin",
            margin="C - p(V_P), NaN if inactive",
            gap="inf-norm of F_G - F_P",
            theta_request_gap="absolute difference between endpoint factors",
        ),
    )
    dest.mkdir(parents=True, exist_ok=True)
    save(dest / "details.npz", True, **data)
    write(dest / "summary.json", result)
    seal(dest, result, [dest / "details.npz", dest / "summary.json"])
    check(verified(dest) == result, "replay receipt")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    root, dest = args.root.resolve(), args.dest.resolve()
    check(
        root.is_dir() and not dest.is_relative_to(root) and not root.is_relative_to(dest),
        "use a separate destination outside the source tree",
    )
    dest.mkdir(parents=True, exist_ok=True)
    version = release_id()
    code = digest(Path(__file__))
    records = {}
    for item in sorted(root.rglob("changes.npz")):
        folder = item.parent
        if "partial" in item.relative_to(root).parts or not (folder / "DONE").is_file():
            continue
        meta = verified(folder)
        if meta.get("method") != "G":
            continue
        rid = meta["run_id"]
        check(folder.name == rid and rid not in records, ("duplicate/invalid run", folder))
        origin = digest(folder / "DONE")
        if not meta["changed"]:
            records[rid] = dict(changed=0, source_done=origin, skipped="no interventions")
            continue
        check(version == meta["version"], ("source version mismatch", rid))
        target = dest / rid
        if (target / "DONE").is_file():
            rec = verified(target)
            check(
                rec["source_done"] == origin
                and rec["source_changes"] == digest(item)
                and rec["script_sha256"] == code
                and rec["changed"] == meta["changed"]
                and rec["final_delta"] == 0
                and rec["run_id"] == rid,
                ("stale replay", target),
            )
            print("VERIFIED", rid, rec["changed"], flush=True)
        else:
            print("REPLAY", rid, meta["changed"], flush=True)
            rec = collect(folder, meta, target, origin, code)
            from engine import release

            release()
            print("DONE", rid, rec["changed"], flush=True)
        records[rid] = dict(
            changed=rec["changed"], source_done=origin, done=digest(target / "DONE")
        )
    check(records, "no sealed G trajectories found")
    write(
        dest / "index.json",
        dict(
            version=version,
            script_sha256=code,
            runs=records,
            total=sum(x["changed"] for x in records.values()),
        ),
    )


if __name__ == "__main__":
    main()
