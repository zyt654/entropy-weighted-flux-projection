"""Station and space-time diagnostics. Axis order z,y,x, conserved rho,mx,my,E,mz."""
import numpy as np

from cases import cases, check
from records import X


def prim(a):
    r, mx, my, e, mz = np.moveaxis(a, -1, 0)
    p = 0.4 * (e - 0.5 * (mx * mx + my * my + mz * mz) / r)
    check(r.min() > 0 and p.min() > 0 and np.isfinite(a).all(), "nonphysical snapshot")
    return np.stack((r, mx / r, my / r, mz / r, p), axis=-1)


def lift(a, ix, n, q, axis):
    s = (np.asarray(ix) + 0.5) * n / q
    j = np.floor(s).astype(int)
    xi = np.array([0, (1 - 1 / np.sqrt(5)) / 2, (1 + 1 / np.sqrt(5)) / 2, 1])
    k = np.clip(np.searchsorted(xi, s - j) - 1, 0, 2)
    l = 4 * j + k
    shape = [1] * a.ndim
    shape[axis] = len(l)
    w = ((s - j - xi[k]) / (xi[k + 1] - xi[k])).reshape(shape)
    return (1 - w) * np.take(a, l, axis=axis) + w * np.take(a, l + 1, axis=axis)


def sample(U, fv, n, q, idx):
    if fv:
        check(n == q, "reference resolution")
        return prim(U[:, :, idx, :])
    a = lift(prim(U), idx, n, q, 2)
    for ax in (1, 0):
        a = lift(a, np.arange(q), n, q, ax)
    return a


def stations(a, q, offset=0):
    s = X * q - 0.5
    i = np.floor(s).astype(int)
    w = (s - i)[None, None, :, None]
    i -= offset
    check(i.min() >= 0 and i.max() + 1 < a.shape[2], "station extent")
    return np.moveaxis((1 - w) * a[:, :, i, :] + w * a[:, :, i + 1, :], 2, 0)


def snapshot(U, fv, n, q):
    # Evaluate from upstream of the shock, retaining all cell centres to the outlet.
    start = int(0.8 * q)
    v = sample(U, fv, n, q, np.arange(start, U.shape[2] * q // U.shape[0]))
    x = (np.arange(v.shape[2]) + start + 0.5) / q
    p = v[..., 4]
    xt = np.stack(
        [
            p.mean((0, 1)),
            v[..., 1].mean((0, 1)),
            v[..., 0].mean((0, 1)),
            p.std((0, 1)),
            (v[..., 1] - np.sqrt(1.4 * p / v[..., 0])).mean((0, 1)),
        ],
        axis=1,
    )
    jump = np.diff(xt[:, 0])
    ii = np.where((x[:-1] > 0.8) & (x[:-1] < 1.18))[0]
    shock = x[ii[np.argmax(jump[ii])]] + 0.5 / q
    return stations(v, q, start), x, xt, shock


def compare(a, b):
    def split(u):
        r, v, y, z, p = np.moveaxis(u, -1, 0)
        w = r * np.maximum(v, 0.0)
        check(
            w.sum() > 0 and np.isfinite(u).all() and r.min() > 0 and p.min() > 0, "invalid section"
        )
        rt = p * ((1 + r * (v * v + y * y + z * z) / (7 * p)) / (1 + 0.2 * 1.5**2)) ** 3.5
        return u[..., 1:4], rt, (rt * w).sum() / w.sum()

    v, pt, R = split(a)
    u, truth, F = split(b)
    theta = np.rad2deg(np.arctan2(np.linalg.norm(np.cross(v, u), axis=-1), (v * u).sum(-1)))
    return dict(
        direction=np.sqrt((theta**2).mean()),
        prms=np.sqrt(((pt - truth) ** 2).mean()),
        rec=abs(R - F),
        recovery=R,
        reference_recovery=F,
        signed_error=R - F,
        mean_p=a[..., 4].mean(),
        inclination=np.sqrt(
            np.mean(np.rad2deg(np.arctan2(np.linalg.norm(v[..., 1:], axis=-1), v[..., 0])) ** 2)
        ),
    )


def arrived(t, x):
    c = cases["G1"]
    check(x - 1 > 0.04, "all G1 station points must be postshock")
    return int(t >= c.hit + (x - 1) / c.jmp[2])


def reduce_window(rr):
    return dict(
        count=len(rr),
        mae=np.mean([a["rec"] for a in rr]),
        direction=np.sqrt(np.mean([a["direction"] ** 2 for a in rr])),
        prms=np.sqrt(np.mean([a["prms"] ** 2 for a in rr])),
    )


def windows(rr, last=90):
    ss = [r for r in rr if r["x"] == 1.48]
    spec = {
        "short": (55, 60),
        "long": (55, 90),
        "new30": (61, 90),
        "tail": (64, 90),
        "outlet": (33, 39),
    }
    if last > 90:
        spec["extension"] = (91, last)
    ans = {}
    for key, (a, b) in spec.items():
        part = [r for r in ss if a <= r["i"] <= b]
        check([r["i"] for r in part] == list(range(a, b + 1)), key)
        ans[key] = reduce_window(part)
    for end, count in [(60, 86), (90, 206)]:
        part = [r for r in rr if r["i"] <= end and r["after"]]
        check(len(part) == count, "arrival count")
        ans["combined" + str(end + 1)] = reduce_window(part)
    check(
        abs(36 * ans["long"]["mae"] - 6 * ans["short"]["mae"] - 30 * ans["new30"]["mae"]) < 1e-14,
        "window identity",
    )
    return ans
