"""Flow angle, swirl and total pressure at four streamwise stations."""
import numpy as np
from scipy.ndimage import gaussian_filter

N = 96
STATIONS = (1.06, 1.18, 1.32, 1.48)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def geometry(c, x):
    y, z = np.meshgrid(*([(np.arange(N) + 0.5) / N] * 2))
    dy, dz = y - float(c.y(1)), z - 0.5
    d = (x * c.slope - y) / np.hypot(1, c.slope) if c.turn else np.full_like(y, x - 1.0)
    theta = np.arctan2(dz, dy) % (2 * np.pi)
    zone = np.floor(theta * 4 / np.pi).astype(int) % 8
    rad = np.hypot(dy, dz)
    return y, z, dy, dz, d, zone, rad


def valid_state(u):
    require(
        u.dtype == np.float64 and np.isfinite(u).all() and u[..., 0].min() > 0,
        "invalid saved density/fields",
    )
    r, mx, my, e, mz = np.moveaxis(u, -1, 0)
    p = 0.4 * (e - 0.5 * (mx * mx + my * my + mz * mz) / r)
    require(p.min() > 0, "invalid saved pressure")
    return np.stack([r, mx / r, my / r, mz / r, p], axis=-1)


def lgl_indices(ix, n, q):
    # Mapping performed within each spectral element, with separate traces.
    s = (np.asarray(ix) + 0.5) * n / q
    j = np.floor(s).astype(int)
    xi = np.array([0, (1 - 1 / np.sqrt(5)) / 2, (1 + 1 / np.sqrt(5)) / 2, 1])
    k = np.clip(np.searchsorted(xi, s - j) - 1, 0, 2)
    return 4 * j + k, (s - j - xi[k]) / (xi[k + 1] - xi[k])


def lift_axis(arr, ix, n, q, axis):
    left, w = lgl_indices(ix, n, q)
    shape = [1] * arr.ndim
    shape[axis] = len(left)
    w = w.reshape(shape)
    return (1 - w) * np.take(arr, left, axis=axis) + w * np.take(arr, left + 1, axis=axis)


def reduce_axis(arr, axis):
    # Exact cell overlaps of 3 fine cells with 2 target cells.
    v = np.moveaxis(arr, axis, 0)
    require(v.shape[0] % 3 == 0, "FV restriction blocks")
    out = np.empty((len(v) // 3 * 2,) + v.shape[1:])
    out[::2] = (2 * v[::3] + v[1::3]) / 3
    out[1::2] = (2 * v[2::3] + v[1::3]) / 3
    return np.moveaxis(out, 0, axis)


class PlaneSampler:
    """Sample the streamwise support of a station using a frame reader."""

    def sample(self, t, ix, q=N):
        """Array [z,y,x,var] at common-grid cell centres. Interpolate time on U."""
        ix = np.asarray(ix, int)
        require(
            ix.min() >= 0
            and ix.max() < 2 * q
            and np.isfinite(t)
            and self.times[0] - 1.0e-13 <= t <= self.times[-1] + 1.0e-13,
            "sampling outside saved range",
        )
        i = int(np.argmin(abs(t - self.times)))

        def get(k):
            u = self.frame(k)
            if self.fv:
                if self.n == q:
                    return u[:, :, ix, :]
                require(2 * self.n == 3 * q, "unsupported FV ratio")
                ids, where = np.unique(ix // 2, return_inverse=True)
                fine = u[:, :, (3 * ids[:, None] + np.arange(3)).ravel(), :]
                for ax in (2, 1, 0):
                    fine = reduce_axis(fine, ax)
                return fine[:, :, 2 * where + (ix % 2), :]
            a, _ = lgl_indices(ix, self.n, q)
            return u[:, :, np.r_[a, a + 1], :]

        if abs(t - self.times[i]) < 1.0e-13:
            u = get(i)
        else:
            j = self.times.searchsorted(t)
            a = (t - self.times[j - 1]) / (self.times[j] - self.times[j - 1])
            u = (1 - a) * get(j - 1) + a * get(j)
        b = valid_state(u)
        if self.fv:
            return b
        k = len(ix)
        w = lgl_indices(ix, self.n, q)[1][None, None, :, None]
        b = b[:, :, :k, :] * (1 - w) + b[:, :, k:, :] * w
        for ax in [1, 0]:
            b = lift_axis(b, np.arange(q), self.n, q, ax)
        return b

    def planes(self, t):
        p = np.asarray(STATIONS) * N - 0.5
        l = np.floor(p).astype(int)
        k = len(l)
        v = self.sample(t, np.r_[l, l + 1])
        w = (p - l)[None, None, :, None]
        return np.moveaxis(v[:, :, :k] * (1 - w) + v[:, :, k:] * w, 2, 0)


def signed(c, x, a):
    _, _, dy, dz, _, _, rad = geometry(c, x)
    r, u, v, w, p = np.moveaxis(a, -1, 0)
    require(np.all(u * u + v * v + w * w > 0), "undefined angle for zero speed")
    tang = (w * dy - v * dz) / np.maximum(rad, 1.0e-100)
    angle = np.rad2deg(np.arctan2(tang, u))
    pt = p * ((1 + r * (u * u + v * v + w * w) / (7 * p)) / (1 + 0.2 * c.M * c.M)) ** 3.5
    return a[..., 1:4], pt, r * np.maximum(0, u), angle


def weighted(v, w, m):
    den = w[m].sum()
    return (v[m] * w[m]).sum() / den if den > 0 else None


def diagnostics(c, i, t, x, vals, raw, sector):
    _, _, _, _, d, zone, rad = geometry(c, x)
    post = d > 0.04
    after = int(t >= c.hit + (x - 1) / c.jmp[2])
    rv, rp, rm, ra = vals["FV"]
    for m, (vel, pt, flux, ang) in vals.items():
        info = dict(case=c.code, frame=i, t=t, x=x, after=after, method=m)
        da = angle_between(vel, rv)
        for name, keep in [("whole", np.ones_like(post)), ("post", post)]:
            require(keep.any(), "empty observation region")
            rec = weighted(pt, flux, keep)
            ref = weighted(rp, rm, keep)
            require(rec is not None and ref is not None, "empty forward flux")
            raw.append(
                dict(
                    **info,
                    region=name,
                    n=int(keep.sum()),
                    direction=np.sqrt(np.mean(da[keep] ** 2)),
                    prms=np.sqrt(np.mean((pt[keep] - rp[keep]) ** 2)),
                    rec=abs(rec - ref),
                    recovery=rec,
                    reference_recovery=ref,
                    reverse_area=np.mean(vel[..., 0][keep] < 0),
                )
            )
        disk = (rad > 0) & (rad <= 2 * c.R)
        norm = flux[post & disk].sum()
        for j in range(8):
            w = disk & (zone == j)
            k = w & post
            # The signed-angle error uses the same points for both fields and ref. weights.
            k2 = k & (rm > 0) & (flux > 0)
            e = weighted((ang - ra) ** 2, rm, k2)
            sector.append(
                dict(
                    **info,
                    sector=j,
                    from_deg=j * 45,
                    to_deg=(j + 1) * 45,
                    n=int(k.sum()),
                    coverage=k.sum() / w.sum(),
                    n_pair=int(k2.sum()),
                    flux_share=flux[k].sum() / norm if norm > 0 else None,
                    signed_deg=weighted(ang, flux, k),
                    abs_deg=weighted(abs(ang), flux, k),
                    recovery=weighted(pt, flux, k),
                    angle_rms_deg=np.sqrt(e) if e is not None else None,
                )
            )


def angle_between(v, vr):
    return np.rad2deg(np.arctan2(np.linalg.norm(np.cross(v, vr), axis=-1), (v * vr).sum(axis=-1)))


def profile(c, f, q, tag):
    require(c.code in ("B2", "F1"), "profile definition requires transverse periodicity")
    # Filter a local slab. The two central x points retain the complete Gaussian support.
    sigma = 0.018 * q
    k = int(4 * sigma + 0.5)
    xc = int(1.25 * q)
    a = f.sample(c.end, np.arange(xc - k - 1, xc + k + 1), q)
    v, w = [gaussian_filter(a[..., j], sigma, mode=["wrap", "wrap", "nearest"]) for j in (2, 3)]
    om = (
        0.5
        * q
        * (
            (np.roll(w, -1, axis=1) - np.roll(w, 1, axis=1))
            - (np.roll(v, -1, axis=0) - np.roll(v, 1, axis=0))
        )
    )
    val = om[q // 2 - 1 : q // 2 + 1, :, k : k + 2].mean(axis=(0, 2))
    y = (np.arange(q) + 0.5) / q
    lo = np.flatnonzero((y < 0.5) & (y > 0.5 - 2 * c.R))
    hi = np.flatnonzero((y > 0.5) & (y < 0.5 + 2 * c.R))
    l, r = [ids[np.argmax(val[ids])] for ids in (lo, hi)]
    mid = 0.5 * (val[q // 2 - 1] + val[q // 2])
    two = bool(l not in (lo[0], lo[-1]) and r not in (hi[0], hi[-1]) and min(val[l], val[r]) > mid)
    result = dict(
        case=c.code,
        method=tag,
        q=q,
        centre=mid,
        left_y=y[l],
        right_y=y[r],
        left=val[l],
        right=val[r],
        two_interior_peaks=two,
        separation=y[r] - y[l] if two else None,
        mean_peak_minus_centre=(val[l] + val[r]) / 2 - mid if two else None,
    )
    return result, [dict(case=c.code, method=tag, q=q, y=u, omega_x=b) for u, b in zip(y, val)]
