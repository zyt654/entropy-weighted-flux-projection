"""Wall-pressure measurements and reconstruction."""
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import csr_matrix

XG = np.array([0.0, (1.0 - 1.0 / math.sqrt(5)) / 2, (1.0 + 1.0 / math.sqrt(5)) / 2, 1.0])
WEIGHTS = np.array([1.0, 5.0, 5.0, 1.0]) / 12
# Analytic weak oblique shock. Positive larger cot(beta) gives the weak branch.
M, TURN = 2.5, math.pi / 12
BETA = math.atan(
    1
    / np.roots(
        [1.0, (1 + 1.2 * M * M) * math.tan(TURN), 1 - M * M, (1 + 0.2 * M * M) * math.tan(TURN)]
    ).max()
)
P2 = 1 + 7 / 6 * ((M * math.sin(BETA)) ** 2 - 1)
PHI = BETA - TURN
SUB = (np.arange(128) + 0.5) / 128
RECON = np.linalg.solve(np.vander(XG, 4).T, np.vander(SUB, 4).T).T
Q = 576


def require(cond, message):
    if not cond:
        raise ValueError(message)


def nodes(n):
    return (np.arange(n)[:, None] + XG).ravel()


def pressure(u):
    rho, mx, my, e, mz = np.moveaxis(u, -1, 0)
    return 0.4 * (e - 0.5 * (mx * mx + my * my + mz * mz) / rho)


def distance(x, y):
    return math.sin(PHI) * x - math.cos(PHI) * y


def linear(n, q):
    pos = (np.arange(q) + 0.5) * n / q
    cell = pos.astype(int)
    i = np.clip(np.searchsorted(XG, pos - cell) - 1, 0, 2)
    a = (pos - cell - XG[i]) / (XG[i + 1] - XG[i])
    ind = cell * 4 + i
    return csr_matrix(
        (
            np.column_stack((1 - a, a)).ravel(),
            np.column_stack((ind, ind + 1)).ravel(),
            2 * np.arange(q + 1),
        ),
        shape=(q, n * 4),
    )


def wall_samples(U, n):
    # Reconstruct conserved variables within each element and then evaluate p.
    rec = RECON @ U.reshape(-1, 4, 5)
    valid = (rec[..., 0] > 0) & np.isfinite(rec).all(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        p = pressure(rec)
    bad = int(np.sum(~valid | (p <= 0) | ~np.isfinite(p)))
    p = np.where(valid & np.isfinite(p), p, np.nan)
    require(np.isfinite(p).any(), "No usable wall reconstruction")
    i, j = np.unravel_index(np.nanargmax(p), p.shape)
    return 100 * (p[i, j] / P2 - 1), (i + SUB[j]) / n, bad, 100 * (p / P2 - 1)


def e1_frame(job, i, frame, ix, iy, ref, strip):
    n, wx = job.n, job.weight
    p = pressure(frame)
    require(np.isfinite(p).all() and p.min() > 0 and frame[..., 0].min() > 0, f"{job.name} {i}")
    pw = p[0]
    err = 100 * (pw / P2 - 1)
    idx = int(np.argmax(err))
    rpeak, rx, bad, rec = wall_samples(frame[0], n)
    signed = wx @ err / 2
    remote = job.x >= 0.05
    first_kept = 4 * (n // 12)
    int_far = (wx[first_kept:] @ err[first_kept:]) / wx[first_kept:].sum()
    rho, my = frame[0, :, 0], frame[0, :, 2]
    kappa = 1.25 if job.method in ("wallp", "walls") else 1.0
    proxy = pw + my * my / rho - 2 * kappa * my * (abs(my / rho) + np.sqrt(1.4 * pw / rho))
    # Primitive pressure is evaluated on LGL nodes before piecewise-linear remapping.
    delta = ((ix @ (iy @ p).T).T - ref) * (100 / P2)
    hp = delta - gaussian_filter1d(delta, 0.018 * Q, axis=1, mode="reflect")
    row = dict(
        job=job.name,
        frame=i,
        t=job.times[i],
        peak_pct=err[idx],
        peak_p=pw[idx],
        peak_node=idx,
        x_H=job.x[idx],
        x_h=job.xh[idx],
        min_pct=err.min(),
        min_no_corner_pct=err[1:].min(),
        peak_after_005_pct=err[remote].max(),
        length5_H=wx @ (err > 5),
        length5_h=n * (wx @ (err > 5)),
        mean_signed_pct=signed,
        mae_pct=wx @ abs(err) / 2,
        integral_p=wx @ pw,
        int_error_pct=abs(signed),
        int_far_error_pct=abs(int_far),
        flux_proxy_error_pct=abs(wx @ (100 * (proxy / P2 - 1)) / 2),
        recon_peak_pct=rpeak,
        recon_x_H=rx,
        recon_x_h=n * rx,
        recon_invalid=bad,
        global_mse_pct2=np.mean(delta**2),
        strip_mse_pct2=np.mean(delta[strip] ** 2),
        hp_mse_pct2=np.mean(hp[strip] ** 2),
    )
    return row, err, rec
