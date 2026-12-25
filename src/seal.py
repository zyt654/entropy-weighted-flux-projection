import json

import numpy as np

from cases import check, digest
from records import release_id as sha


def write(p, x):
    t = p.with_suffix(".tmp")
    t.write_text(
        json.dumps(x, indent=2, allow_nan=False, default=lambda y: y.item()), encoding="utf8"
    )
    t.replace(p)


def framefiles(j, q):
    return [q / f"{k:03}.npy" for k in range(j.frames)] + [q / "history.npz"]


def inspect(j, q, mini=False, retained=None):
    with np.load(q / "history.npz") as h:
        t = h["times"]
        s = h["steps"]
        b = h["bins"]
        p = h["probes"]
        check(str(h["job"]) == j.name and str(h["source"]) == sha(), "source")
        check(
            len(t) == j.frames
            and t[0] == 0
            and np.all(np.diff(t) > 0)
            and (mini or np.array_equal(t, np.linspace(0, j.final, j.frames))),
            "snapshot time",
        )
        check(
            s.shape[1] == 11 and len(s) > 0 and np.isfinite(s).all() and np.all(s[:, 1:4] > 0),
            "step values",
        )
        check(
            np.allclose(s[:, 1].cumsum(), s[:, 0], rtol=0, atol=2e-12)
            and abs(s[-1, 0] - t[-1]) < 1e-12,
            "duration",
        )
        check(
            s[:, 4].min() > 0 and s[:, 4].max() <= 1.000000001 and s[:, 7].max() <= 1e-9,
            "CFL or entropy",
        )
        check(
            abs(h["flux"] - h["delta"]).max() == h["balance"] and 0 <= h["balance"] < 1e-9,
            "balance",
        )
        check(b.shape == (j.frames, 20, 32) and np.isfinite(b).all(), "bins")
        check(p.shape == (len(s) + 1, len(h["indices"]), 5) and np.isfinite(p).all(), "probes")
        obs = j.kernel not in (5, 6) and not j.fv
        z = b.sum((0, 1))
        if obs:
            check(abs(z[0] - s[:, 5].sum()) < 1e-6 * (1 + z[0]), "audit counter")
        for k, path in enumerate(framefiles(j, q)[:-1]):
            if retained is not None and k not in retained:
                continue
            a = np.load(path, mmap_mode="r")
            check(a.dtype == np.float64 and a.shape == j.shape, "grid")
            for l in range(0, len(a), 8):
                x = a[l : l + 8]
                check(
                    np.isfinite(x).all()
                    and x[..., 0].min() > 0
                    and np.all(
                        2 * x[..., 3] * x[..., 0]
                        > x[..., 1] ** 2 + x[..., 2] ** 2 + x[..., 4] ** 2
                    ),
                    str(path),
                )
            if k == 0 or k == j.frames - 1:
                check(
                    np.allclose(
                        a.reshape(-1, 5)[h["indices"]],
                        p[0 if not k else -1],
                        rtol=2e-12,
                        atol=2e-12,
                    ),
                    "probe mismatch",
                )
            del a
        # Subtract one x plane and two planes per other nonperiodic axis, in H^(D-1) units.
        den = (
            3
            * len(s)
            * (
                2 * j.c.D * j.hnodes
                - sum((1 if i == 0 else 2) for i in range(j.c.D) if not j.c.period(i))
            )
            * j.hnodes ** (j.c.D - 1)
        )
        aux = h["extra"]
        check(
            aux.shape == (len(s), 6)
            and np.isfinite(aux).all()
            and aux.min() >= 0
            and aux[:, 2].max() <= 1e-12,
            "guard summary",
        )
        # A sensitivity variant can legitimately have zero activation. Retain its counters.
        return dict(
            job=j.name,
            guard_nodes=int(aux[:, 0].sum()),
            guard_edges=int(aux[:, 1].sum()),
            cap_excess=float(aux[:, 2].max()),
            hlle=int(aux[:, 5].sum()),
            frames=j.frames,
            steps=len(s),
            median_ms=float(np.median(s[3:, 10]) * 1000) if len(s) > 3 else None,
            minrho=s[:, 2].min(),
            minp=s[:, 3].min(),
            cfl=s[:, 4].max(),
            entropy_max=None if j.fv else s[:, 7].max(),
            balance=float(h["balance"]),
            calls=s[:, 5].sum(),
            fallback=s[:, 6].sum(),
            pre_guard_changed_fraction=z[1] / den if obs else None,
            fallback_fraction=z[2] / z[0] if obs and z[0] else None,
            seconds=float(h["seconds"]),
            advance_s=float(h["compute"]),
            pre_guard_retain=1 - z[4] / z[3] if z[3] > 1e-26 else None,
            raw_pre_guard_retain=1 - z[6] / z[5] if z[5] > 1e-26 else None,
            scalar_same=1 - z[7] / z[3] if z[3] > 1e-26 and j.kernel not in [1, 2] else None,
        )


def hashes(j, q):
    return {p.name: digest(p) for p in framefiles(j, q)}


def seal(j, q, mini=False):
    item = inspect(j, q, mini)
    hs = hashes(j, q)
    with np.load(q / "history.npz") as h:
        if not mini or "frame_hashes" in h:
            check(
                h["frame_hashes"].tolist() == [hs[f"{i:03d}.npy"] for i in range(j.frames)],
                "snapshot hash before seal",
            )
    write(q / "DONE", dict(summary=item, hashes=hs, source=sha()))
    return item
