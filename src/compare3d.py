"""Common-grid comparison of three-dimensional flow fields."""
from __future__ import annotations

import csv
import hashlib
from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter

from physics import interp

XS = (1.06, 1.18, 1.32, 1.48)
TOL = 2e-12


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def table(out, name, rows):
    if not rows:
        return
    path = out / (name + ".csv")
    tmp = path.with_suffix(".part")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def restrict(U):
    """144 to 96 only. Cell means a,b,c become (2a+b)/3 and (b+2c)/3."""
    for axis in range(3):
        v = np.moveaxis(U, axis, 0)
        require(len(v) % 3 == 0, "Expected an aligned 3:2 transfer")
        a = np.empty((len(v) // 3 * 2, *v.shape[1:]))
        a[::2] = (2 * v[::3] + v[1::3]) / 3
        a[1::2] = (2 * v[2::3] + v[1::3]) / 3
        U = np.moveaxis(a, 0, axis)
    return U


def lift(v, q):
    """DG nodal primitive -> FV cell centres, one-sided at element interfaces."""
    for axis in (0, 1, 2):
        a = np.moveaxis(v, axis, 0)
        n = len(a) // 4
        k = q * (2 if axis == 2 else 1)
        require(k % n == 0, "Expected nested evaluation cells")
        b = interp(k, n, True) @ a.reshape(len(a), -1)
        v = np.moveaxis(b.reshape((k, *a.shape[1:])), 0, axis)
    return np.ascontiguousarray(v)


def static(U):
    r, a, b, e, d = np.moveaxis(U, -1, 0)
    return 0.4 * (e - 0.5 * (a * a + b * b + d * d) / r)


def primitive(U, fv, q):
    if fv and len(U) != q:
        require(2 * len(U) == 3 * q, "Only 3:2 conservative restriction supported")
        U = restrict(U)
    r, a, b, _, d = np.moveaxis(U, -1, 0)
    V = (r, a / r, b / r, d / r, static(U))
    require(
        all(np.isfinite(f).all() for f in V) and min(r.min(), V[-1].min()) > 0, "Invalid field"
    )
    return tuple(np.ascontiguousarray(v) if fv else lift(v, q) for v in V)


def total(V):
    r, u, b, w, p = V
    return p * (1 + r * (u * u + b * b + w * w) / (7 * p)) ** 3.5


@lru_cache(None)
def mesh(c, q):
    x = (np.arange(2 * q) + 0.5) / q
    y = x[:q]
    d = (
        (c.slope * x - y[:, None]) / np.hypot(1, c.slope)
        if c.turn
        else np.broadcast_to(x - 1, (q, 2 * q))
    )
    return x, y, (d > 0.04) & (d < 0.22)


def slab(c, q, t, sensitivity):
    xc = 0.45 + min(t, c.hit) * c.U * np.cos(c.theta) + max(0, t - c.hit) * c.jmp[2]
    yc = float(c.y(min(1.0, xc)))
    fixed = (1.25, float(c.y(1.0)), 0.5)
    centres = [xc, fixed[0]] if sensitivity else [xc]
    # Include four Gaussian widths plus a derivative halo beyond all supports.
    halo = 2.9 * c.R + 4 * (0.036 if sensitivity else 0.018)
    sl = slice(
        max(0, int((min(centres) - halo) * q) - 3), min(2 * q, int((max(centres) + halo) * q) + 4)
    )
    return sl, (xc, yc, 0.5), fixed


def weight(c, q, sl, centre, anchor=None):
    x, y, _ = mesh(c, q)
    X, Y, Z = x[sl][None, None, :], y[None, :, None], y[:, None, None]

    def window(cx, cy, cz):
        r = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2 + (Z - cz) ** 2) / c.R
        return 0.5 + 0.5 * np.cos(np.pi * np.clip((r - 2.25) / 0.65, 0.0, 1.0))

    if anchor is not None:
        nom = window(*centre) * sum(w * w for w in anchor)
        require(nom.sum() > 1e-30, "Undefined reference centre")
        centre = (
            centre[0],
            *[
                mu + np.clip(((a - mu) * nom).sum() / nom.sum(), -c.R, c.R)
                for a, mu in zip((Y, Z), centre[1:])
            ],
        )
    return window(*centre) / q**3, centre


def curl_kt(V, c, q, sl, sig):
    r, u, b, w = [
        gaussian_filter(
            a[:, :, sl], sig * q, mode=("wrap", "nearest" if c.turn else "wrap", "nearest")
        )
        for a in V[:4]
    ]

    def diff(v, j):
        if j == 2 or (j == 1 and c.turn):
            return np.gradient(v, 1 / q, axis=j, edge_order=2)
        return 0.5 * q * (np.roll(v, -1, j) - np.roll(v, 1, j))

    return (diff(w, 1) - diff(b, 0), diff(u, 0) - diff(w, 2), diff(b, 2) - diff(u, 1)), 0.5 * r * (
        b * b + w * w
    )


def sections(V, c, q):
    den = (1 + 0.2 * c.M**2) ** 3.5
    out = {}
    for x in XS:
        f = x * q - 0.5
        i = int(f)
        cut = [(i + 1 - f) * a[:, :, i] + (f - i) * a[:, :, i + 1] for a in V]
        v = np.stack(cut[1:4], axis=-1)
        pt, w = total(cut) / den, cut[0] * np.maximum(cut[1], 0)
        for mask in ("full", "post"):
            y = mesh(c, q)[1]
            take = (
                (x * c.slope - y) / np.hypot(1, c.slope) > 0.04
                if c.turn and mask == "post"
                else np.ones(q, bool)
            )
            require(w[:, take].sum() > 0, "Empty forward flux")
            out[x, mask] = v[:, take], pt[:, take], np.average(pt[:, take], weights=w[:, take])
    return out


def compare(a, b, windows, strip):
    """Squared errors on fixed supports. sqrt follows aggregation over time."""
    dp = a.pt - b.pt
    obs = dict(
        total_p=np.mean(dp * dp),
        total_p_strip=np.mean(dp[:, strip] ** 2),
        pressure=np.mean((a.p - b.p) ** 2),
        hp=np.mean((a.hp - b.hp) ** 2),
    )
    for s, (u, k) in a.rot.items():
        v, h = b.rot[s]
        for win, W in windows.items():
            suffix = "" if s == 0.018 and win == "moving" else f"_{win}_s{round(s*1000):03d}"
            obs["omega" + suffix] = sum(np.sum(W * (x - y) ** 2) for x, y in zip(u, v))
            obs["kt" + suffix] = np.sum(W * (k - h) ** 2)
    return obs


def sections_diff(a, b, c, t):
    for (x, mask), (u, p, rec) in a.stations.items():
        v, r, ref = b.stations[x, mask]
        require(
            np.all(np.sum(u * u, axis=-1) > 0) and np.all(np.sum(v * v, axis=-1) > 0),
            "Zero velocity in a direction comparison",
        )
        alpha = np.degrees(
            np.arctan2(np.linalg.norm(np.cross(u, v), axis=-1), (u * v).sum(axis=-1))
        )
        yield dict(
            x=x,
            mask=mask,
            after=int(t >= c.hit + (x - 1) / c.jmp[2]),
            direction2=np.mean(alpha**2),
            pt_rms2=np.mean((p - r) ** 2),
            recovery=abs(rec - ref),
        )
