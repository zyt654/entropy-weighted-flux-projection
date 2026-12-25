"""Common-grid diagnostics. Scalar arrays in physical x,y[,z] order."""
from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter as gf
from scipy.sparse import csr_matrix


@lru_cache(None)
def interp(q, n, linear):
    x = (np.arange(q) + 0.5) * n / q
    b = x.astype(int)
    t = 2 * (x - b) - 1
    g = [-1, -np.sqrt(0.2), np.sqrt(0.2), 1]
    w = np.array([np.prod([(t - k) / (j - k) for k in g if j != k], axis=0) for j in g]).T
    if linear:
        w = np.array([np.interp(t, g, row) for row in np.eye(4)]).T
    return csr_matrix(
        (w.ravel(), (4 * b[:, None] + np.arange(4)).ravel(), np.arange(0, 4 * q + 1, 4)),
        shape=(q, 4 * n),
    )


def fields(path, n, D, q, fv, linear=False):
    U = np.load(path, mmap_mode="r")
    if U.shape[:-1] != (n * (1 if fv else 4),) * (D - 1) + (2 * n * (1 if fv else 4),):
        raise ValueError("grid")
    r = U[..., 0].T
    v = [U[..., j].T / r for j in [1, 2, 4][:D]]
    p = 0.4 * (U[..., 3].T - 0.5 * r * sum(a * a for a in v))
    A = np.array([r, *v, p])
    if not fv:
        for i in range(D, 0, -1):
            a = np.moveaxis(A, i, 0)
            L = interp(q * (1 + (i == 1)), n * (1 + (i == 1)), linear)
            A = np.moveaxis((L @ a.reshape(len(a), -1)).reshape((L.shape[0],) + a.shape[1:]), 0, i)
    if not np.isfinite(A).all() or min(A[0].min(), A[-1].min()) <= 0:
        raise ValueError(f"nonphysical reconstruction {path}")
    return A


def norm(a):
    return np.sqrt(np.sum(a * a, axis=0))


periodic = False


def grad(a, h):
    return np.stack(
        [np.gradient(a, h, axis=0, edge_order=2)]
        + [
            (np.roll(a, -1, j) - np.roll(a, 1, j)) / (2 * h)
            if j == 2 or periodic
            else np.gradient(a, h, axis=j, edge_order=2)
            for j in range(1, a.ndim)
        ]
    )


def curl(G):
    if len(G) == 2:
        return (G[1, 0] - G[0, 1])[None]
    return np.array([G[2, 1] - G[1, 2], G[0, 2] - G[2, 0], G[1, 0] - G[0, 1]])


def diagnostic(A, sigma):
    h = 1 / A.shape[-1]
    D = A.ndim - 1
    B = gf(
        A,
        [0] + [sigma / h] * D,
        mode=["nearest", "nearest", "wrap" if periodic else "nearest"] + ["wrap"] * (D - 2),
    )
    r, p = B[0], B[-1]
    v = B[1:-1]
    G = np.array([grad(a, h) for a in v])
    div = np.trace(G, axis1=0, axis2=1)
    w = curl(G)
    rho = grad(r, h)
    dp = grad(p, h)
    E = 0.5 * norm(w) ** 2
    K = 0.5 * r * np.sum(v[1:] ** 2, axis=0)
    if D == 2:
        baro = w[0] * (rho[0] * dp[1] - rho[1] * dp[0]) / r**2
        stretch = np.zeros_like(E)
    else:
        baro = np.sum(w * np.cross(rho, dp, axis=0), 0) / r**2
        stretch = np.einsum("i...,ij...,j...->...", w, G, w)
    # E=|w|²/2; conservative compression is -E div, material is -2E div.
    terms = dict(
        enstrophy=E,
        Ktrans=K,
        stretch=stretch,
        baroclinic=baro,
        compression=-E * div,
        pressure_work=-np.sum(v[1:] * dp[1:], axis=0),
        div=div,
        shear=norm(G[1:, 0]),
        gradp=norm(dp),
        gradrho=norm(rho),
    )
    return v, w, terms, rho, dp


def window(X, C, R):
    dist = np.sqrt(sum((a - b) ** 2 for a, b in zip(X, C)))
    return 0.5 + 0.5 * np.cos(np.pi * np.clip((dist / R - 2.25) / 0.65, 0, 1))


def budget(prev, E, K, v, W, h, dt):
    # Centered discrete product rule, including motion of the smooth volume indicator.
    if prev is None:
        return {}
    b, c, u, w = prev
    out = {}
    for tag, y, z in [("enstrophy", E, b), ("Ktrans", K, c)]:
        transport = 0.5 * (y * np.sum(v * grad(W, h), 0) + z * np.sum(u * grad(w, h), 0))
        motion = 0.5 * (y + z) * (W - w) / dt
        out[tag + "_adv_in"] = transport.sum() * h**E.ndim
        out[tag + "_moving_in"] = motion.sum() * h**E.ndim
        out[tag + "_net_in"] = out[tag + "_adv_in"] + out[tag + "_moving_in"]
    return out
