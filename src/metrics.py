"""Frame and station diagnostics with sampling at common physical times."""
from __future__ import annotations

import json
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

import aviation as av
import compare3d as cmp
import physics as ph
import wallcheck as wall
from cases import cases
from compare3d import require, table

SPLIT = re.compile(r"^([A-G]1|[AB]2)_(.+)_n(\d+)(_f91)?$")
FIVE = ("scalar", "proj", "guard", "linchan", "hennemann")


class Flow(av.PlaneSampler):
    """Array access for parameterized, possibly cropped jobs. No time interpolation."""

    def __init__(self, name, path):
        match = SPLIT.fullmatch(name)
        require(match, name)
        self.code, self.method, n, suffix = match.groups()
        self.fv = self.method == "fv"
        self.name = name
        self.case = cases[self.code]
        self.n = int(n)
        self.path = Path(path)
        self.checked = set()
        with np.load(self.path / "history.npz", allow_pickle=False) as h:
            self.times = h["times"]
            require(
                np.isfinite(self.times).all()
                and self.times[0] == 0
                and np.all(np.diff(self.times) > 0),
                name,
            )
            if "job" in h:
                require(str(h["job"]) == name, f"history identity mismatch {name}")
            if "steps" in h:
                st = h["steps"]
                require(
                    np.isfinite(st).all()
                    and np.min(st[:, 1:4]) > 0
                    and abs(st[-1, 0] - self.times[-1]) < cmp.TOL
                    and np.max(st[:, 4]) <= 1.000000001,
                    name,
                )
                if "balance" in h:
                    require(float(h["balance"]) < 1e-9, name)
        if self.n >= (96 if self.fv else 12):
            expected = self.case.end * (1.5 if suffix else 1.0)
            np.testing.assert_allclose(
                self.times, np.linspace(0, expected, len(self.times)), rtol=0, atol=cmp.TOL
            )
        seal = self.path / "DONE"
        self.hashes = (
            json.loads(seal.read_text(encoding="utf-8")).get("hashes", {}) if seal.exists() else {}
        )
        self.check("history.npz")

    def check(self, key):
        p = self.path / key
        if key not in self.checked:
            if self.hashes:
                require(cmp.digest(p) == self.hashes[key], f"source altered {p}")
            self.checked.add(key)
        return p

    def index(self, t):
        i = int(np.argmin(abs(self.times - t)))
        require(abs(self.times[i] - t) < cmp.TOL, f"unmatched time {self.name} {t}")
        return i

    def frame(self, i):
        a = np.load(self.check(f"{i:03d}.npy"), mmap_mode="r", allow_pickle=False)
        l = self.n * (1 if self.fv else 4)
        require(
            a.shape == (l,) * (self.case.D - 1) + (2 * l, 5) and a.dtype == np.float64, self.name
        )
        return a

    def load(self, t):
        return self.frame(self.index(t))

    def small192(self, i):
        u = self.frame(i).reshape(96, 2, 96, 2, 192, 2, 5).mean(axis=(1, 3, 5))
        require(u.dtype == np.float64 and u.shape == (96, 96, 192, 5), "invalid FV192 restriction")
        return u

    def sample(self, t, ix, q=96):
        if self.fv and self.n == 192 and q == 96:
            return av.valid_state(self.small192(self.index(t))[:, :, ix, :])
        return super().sample(t, ix, q)


def head(j, i):
    return dict(job=j.name, i=int(i), case=j.code, method=j.method, n=j.n, t=j.times[i])


def pair_windows(c, q, sl, nom, omega):
    """Two separately tracked, clipped cores for case D1."""
    x, y, _ = cmp.mesh(c, q)
    X = x[sl][None, None, :], y[None, :, None], y[:, None, None]
    energy = sum(w * w for w in omega)
    weights, centres = [], []
    for z in c.centers:
        mu = [*nom[:2], z]
        clip = np.clip((0.5 - X[2]) * np.sign(0.5 - z) / (0.5 * c.R), 0.0, 1.0)
        wt = ph.window(X, mu, c.R) * clip * energy
        require(wt.sum() > 1e-20, "undefined D1 centre")
        mu[1:] = [
            np.clip((wt * r).sum() / wt.sum(), a - c.R, a + c.R) for r, a in zip(X[1:], mu[1:])
        ]
        weights.append(ph.window(X, mu, c.R) * clip)
        centres.append(mu)
    return sum(weights) / q**3, centres


class Field:
    """Common-grid fields and signed pressure columns."""

    def __init__(self, j, t, q, sl):
        c = j.case
        if j.fv and j.n == 192 and q == 96:
            U = j.small192(j.index(t))
        else:
            U = j.load(t)
        self.wall = None
        if c.turn and not j.fv:
            p = cmp.static(U[:, 0, :, :])
            z, x = np.unravel_index(np.argmax(p), p.shape)
            a = wall.nodes(2 * j.n)
            self.wall = dict(
                pmax=p.max(),
                pmin=p.min(),
                x_over_hcell=a[x],
                x_over_H=a[x] / j.n,
                z_over_H=a[z] / j.n,
                span_locked_fraction=np.mean(p.argmax(axis=1) == 5),
            )
        V = cmp.primitive(U, j.fv, q)
        del U
        self.rot = {0.018: cmp.curl_kt(V, c, q, sl, 0.018)}
        self.stations = cmp.sections(V, c, q)
        x, _, strip = cmp.mesh(c, q)
        self.pt = cmp.total(V)
        self.p = V[-1][:, strip]
        hp = V[-1] - gaussian_filter1d(V[-1], 0.018 * q, axis=2, mode="reflect")
        self.hp = hp[:, strip]
        if c.code == "B2":
            self.zone = np.where((x > 1.0) & (x < 1.22))[0]
            slx = slice(self.zone[0], self.zone[-1] + 1)
            self.px = V[-1][:, :, slx].copy()
            self.hx = hp[:, :, slx].copy()


def emit_columns(a, b, c, q, d, buf):
    x = cmp.mesh(c, q)[0][a.zone]
    dh = a.hx - b.hx
    dz = dh.mean(axis=(0, 1))
    square = np.mean(dh**2, axis=(0, 1))
    p = a.px.mean(axis=(0, 1))
    pr = b.px.mean(axis=(0, 1))
    hp = a.hx.mean(axis=(0, 1))
    hr = b.hx.mean(axis=(0, 1))
    # Validate exact recovery of the original fixed-band metric.
    in_band = (x > 1.04) & (x < 1.22)
    np.testing.assert_allclose(
        square[in_band].mean(), np.mean((a.hp - b.hp) ** 2), atol=1e-14, rtol=0
    )
    for k, u in enumerate(x):
        buf["B2_columns"].append(
            dict(
                d,
                x_H=u,
                xi_cell=(u - 1) * d["n"],
                fixed_band=int(in_band[k]),
                p=p[k],
                p_reference=pr[k],
                hp=hp[k],
                hp_reference=hr[k],
                hp_bias=dz[k],
                hp_mse=square[k],
                mean_mode_mse=dz[k] ** 2,
                transverse_mse=max(0.0, square[k] - dz[k] ** 2),
            )
        )


def group_frame(ref, candidates, ri, q, buf):
    c = ref.case
    t = ref.times[ri]
    sl, nom, _ = cmp.slab(c, q, t, False)
    b = Field(ref, t, q, sl)
    if c.code == "D1":
        W, centres = pair_windows(c, q, sl, nom, b.rot[0.018][0])
    else:
        W, cen = cmp.weight(c, q, sl, nom, b.rot[0.018][0])
        centres = [cen]
    for j, i in candidates:
        d = dict(head(j, i), reference=ref.name, q=q, reference_i=ri)
        for k, xyz in enumerate(centres):
            d.update({axis + str(k): v for axis, v in zip("xyz", xyz)})
        a = Field(j, t, q, sl)
        values = cmp.compare(a, b, dict(moving=W), cmp.mesh(c, q)[2])
        require(np.isfinite(list(values.values())).all(), d)
        buf["frames_squared"].append(dict(d, **values))
        buf["station_frames"].extend(dict(d, **s) for s in cmp.sections_diff(a, b, c, t))
        if a.wall:
            buf["A2_wall" if c.code == "A2" else "oblique_wall"].append(dict(d, **a.wall))
        if c.code == "B2":
            emit_columns(a, b, c, q, d, buf)
        del a


def station_frame(j, i, ref, q, buf):
    """Evaluate station diagnostics on the *same* matched frame. No temporal resampling."""
    c, t = j.case, j.times[i]
    d = dict(head(j, i), q=q, reference=ref.name)
    # av.geometry uses N. Evaluation is serial and restores its global on exit.
    old = av.N
    try:
        av.N = q
        xi = np.asarray(av.STATIONS) * q - 0.5
        left = np.floor(xi).astype(int)
        w = (xi - left)[None, None, :, None]

        def cuts(f):
            a = f.sample(t, np.r_[left, left + 1], q)
            return np.moveaxis(a[:, :, :4] * (1 - w) + a[:, :, 4:] * w, 2, 0)

        measured = cuts(j)
        truth = measured if j is ref else cuts(ref)
        for k, x in enumerate(av.STATIONS):
            values = {"FV": av.signed(c, x, truth[k])}
            tag = "FV" if j is ref else j.method
            if j is not ref:
                values[tag] = av.signed(c, x, measured[k])
            raw, sec = [], []
            av.diagnostics(c, i, t, x, values, raw, sec)
            for r in raw:
                if r["method"] != tag:
                    continue
                vel = values[tag][0]
                r["n_samples"] = r["n"]
                r.update(d)
                r["mean_p"] = measured[k, :, :, 4].mean()
                r["inclination_rms_deg"] = np.sqrt(
                    np.mean(
                        np.rad2deg(np.arctan2(np.linalg.norm(vel[..., 1:], axis=-1), vel[..., 0]))
                        ** 2
                    )
                )
                # These two additional variables always correspond to the entire section.
                buf["aviation_stations"].append(dict(d, **r))
            for r in sec:
                if r["method"] == tag:
                    r["n_samples"] = r["n"]
                    r.update(d)
                    buf["sectors"].append(dict(d, **r))
    finally:
        av.N = old


def channel(j, i, ref, buf):
    q = ref.n
    station_frame(j, i, ref, q, buf)
    x = (np.arange(2 * q) + 0.5) / q
    ids = np.flatnonzero((x >= 1.40) & (x <= 2.00))
    p = j.sample(j.times[i], ids, q)[..., 4]
    for k, xp in enumerate(x[ids]):
        buf["G1_xt"].append(
            dict(
                head(j, i),
                q=q,
                x_H=xp,
                mean_p=p[:, :, k].mean(),
                deviation_from_p2=p[:, :, k].mean() - j.case.jmp[1],
                rms_about_mean=p[:, :, k].std(),
            )
        )


def profile(j, i, buf):
    class At:
        def sample(self, unused, ix, q):
            return j.sample(j.times[i], ix, q)

    info = dict(
        head(j, i), sigma_H=0.018, after=int(j.times[i] >= j.case.hit + 0.25 / j.case.jmp[2])
    )
    # DG's native LGL abscissae are nonuniform. Report a matched-density 4n
    # uniform sampling in addition to q96, never call this an unfiltered point peak.
    for q in sorted({96, j.n if j.fv else 4 * j.n}):
        extra = dict(
            grid="FV_native"
            if j.fv and q == j.n
            else "FV_restricted"
            if j.fv
            else "DG_4n"
            if q == 4 * j.n
            else "DG_common"
        )
        summary, rows = av.profile(j.case, At(), q, j.method)
        buf["peak_summary"].append(dict(info, **extra, **summary))
        buf["omega_profiles"].extend(dict(info, **extra, **row) for row in rows)


@lru_cache(None)
def wall_grid(n):
    q = wall.Q
    d = wall.distance((np.arange(2 * q) + 0.5) / q, (np.arange(q)[:, None] + 0.5) / q)
    return (
        wall.linear(2 * n, 2 * q),
        wall.linear(n, q),
        np.where(d > 0, wall.P2, 1.0),
        (d > 0.04) & (d < 0.22),
    )


def e1(j, i, buf):
    j.xh = wall.nodes(2 * j.n)
    j.x = j.xh / j.n
    j.weight = np.tile(wall.WEIGHTS, 2 * j.n) / j.n
    row, _, _ = wall.e1_frame(j, i, j.frame(i), *wall_grid(j.n))
    # Preserve separate columns under case-insensitive CSV readers.
    row = {(k[:-2] + "_cell" if k.endswith("_h") else k): v for k, v in row.items()}
    buf["E1_history"].append(dict(head(j, i), **row))


def shear(j, i, ref, buf):
    """Historical C1 2-D moving window, radius 0.08 and filter width 0.0125."""
    q, t, c = ref.n, j.times[i], j.case
    d = dict(head(j, i), q=q, reference=ref.name)

    def load(f, k):
        return ph.fields(f.check(f"{k:03d}.npy"), f.n, 2, q, f.fv, True)

    a, b = load(j, i), load(ref, ref.index(t))
    x, y = np.meshgrid(
        (np.arange(2 * q) + 0.5) / q, (np.arange(q) + 0.5) / q, indexing="ij", sparse=True
    )
    xc = 0.45 + min(t, c.hit) * c.U * np.cos(c.theta) + max(0, t - c.hit) * c.jmp[2]
    W = ph.window([x, y], [xc, float(c.y(min(1, xc)))], 0.08) / q**2
    dist = (x * c.slope - y) / np.hypot(1, c.slope)
    strip = (dist > 0.04) & (dist < 0.22)
    dp = a[-1] - b[-1]
    hp = dp - gaussian_filter1d(dp, 0.018 * q, axis=0)

    def quantities(A):
        _, w, s, _, _ = ph.diagnostic(A, 0.0125)
        pt = A[-1] * (1 + A[0] * (A[1] ** 2 + A[2] ** 2) / (7 * A[-1])) ** 3.5
        return w, s["Ktrans"], s["shear"], pt

    va, ka, sa, pa = quantities(a)
    vb, kb, sb, pb = quantities(b)
    buf["C1_frames_squared"].append(
        dict(
            d,
            omega=np.sum((va - vb) ** 2 * W),
            kt=np.sum((ka - kb) ** 2 * W),
            shear=np.sum((sa - sb) ** 2 * W),
            hp=np.mean(hp[strip] ** 2),
            pressure=np.mean(dp[strip] ** 2),
            total_p=np.mean((pa - pb) ** 2),
            coverage_truncated=int(
                any((W.take(0, axis=k).max() > 0 or W.take(-1, axis=k).max() > 0) for k in (0, 1))
            ),
        )
    )


def process(root, out, selected=None):
    """Compute only selected jobs (name -> list of local file indices, or None=all).
    References need not be selected. Q144 and conservative q96 both use FV144.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    flows = {}

    def get(k):
        if k not in flows:
            require(k in root, f"Missing required run {k}")
            flows[k] = Flow(k, root[k])
        return flows[k]

    if selected is None:
        selected = {
            key: None
            for key in root
            if "_fv_" not in key and "_altfv_" not in key and SPLIT.fullmatch(key)
        }
    require(selected, "empty scientific selection")
    grouped = defaultdict(list)
    buf = defaultdict(list)
    for key, ids in sorted(selected.items()):
        j = get(key)
        code = j.code
        indices = list(range(len(j.times))) if ids is None else sorted(map(int, ids))
        require(
            indices
            and len(indices) == len(set(indices))
            and min(indices) >= 0
            and max(indices) < len(j.times),
            key,
        )
        for i in indices:
            t = j.times[i]
            if code == "G1":
                ref = get(
                    "G1_fv_n96_f91" if j.n >= 12 and "G1_fv_n96_f91" in root else "G1_fv_n24_f91"
                )
                channel(j, i, ref, buf)
                continue
            if code == "E1":
                e1(j, i, buf)
                continue
            if code == "C1":
                shear(j, i, get("C1_fv_n384"), buf)
                continue
            if code == "F1":
                profile(j, i, buf)
            if j.fv:
                require(code == "F1", key)
                continue

            def group(r, q):
                f = get(f"{code}_fv_n{r}")
                grouped[f.name, f.index(t), q].append((j, i))

            if j.n == 16:
                group(96, 96)
                if (
                    code in ("A2", "B2")
                    and j.method in FIVE
                    and i % 2 == 0
                    and f"{code}_fv_n144" in root
                ):
                    group(144, 144)
                    group(144, 96)
                if code == "F1" and i % 2 == 0 and "F1_fv_n192" in root:
                    group(192, 96)
                ref = get(f"{code}_fv_n96")
                if code != "D1":
                    station_frame(j, i, ref, 96, buf)
            elif j.n in (12, 24):
                if len(j.times) == 61 and i % 2:
                    continue
                group(144, 144)
                group(144, 96)
                station_frame(j, i, get(f"{code}_fv_n144"), 144, buf)
                if code == "F1":
                    group(192, 192)
                    group(192, 96)
                    group(96, 96)
            else:
                raise ValueError(key)
    for (name, ri, q), pairs in sorted(grouped.items()):
        if ri % 10 == 0:
            print(
                "metrics", name, "q", q, "frame", ri, "paired candidates", len(pairs), flush=True
            )
        group_frame(get(name), pairs, ri, q, buf)
    require(buf, "no data")
    for label, rows in buf.items():
        for row in rows:
            for k, v in row.items():
                if isinstance(v, (float, np.floating)):
                    require(np.isfinite(v), (label, k, row["job"], row["i"]))
        table(out, label, rows)
    return {k: len(v) for k, v in buf.items()}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("jobs", nargs="+")
    args = parser.parse_args()
    jobs = {p.name: p for p in args.root.iterdir() if (p / "history.npz").is_file()}
    args.out.mkdir(parents=True)
    for code in sorted({key[:2] for key in args.jobs}):
        print(process(jobs, args.out / code, {key: None for key in args.jobs if key[:2] == code}))
