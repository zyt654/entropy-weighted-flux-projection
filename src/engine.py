"""Production FP64 stages. A2 timing uses the production shock kernels."""
import gc
from functools import lru_cache

import numpy as np

from cases import check
from gpu import cp, module
from records import ROOT


def cuda_source(timing=False):
    group = ["pre.cuh", "common_math.h", "five.h", "monitor.cuh"]
    group += (
        ["extra.cu", "fv.cu", "altfv.cu", "guard.cu"]
        if timing
        else ["extra_periodic.cu", "fv_extended.cu", "guard.cu", "measure.cu"]
    )
    return "#define THREE\n" + "\n".join((ROOT / f).read_text(encoding="utf8") for f in group)


@lru_cache(None)
def kernels(timing=False):
    m = module(cuda_source(timing))
    names = "sense bounds edges update entropy greedy fv compression budget restrict_flux capcheck"
    if not timing:
        names += " changed gauge"
    return {k: m.get_function(k) for k in names.split()}


def release():
    cp.cuda.get_current_stream().synchronize()
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()


class Engine:
    def __init__(self, U, m, h, bc, pout, timing=False, detail=False):
        self.K = kernels(timing)
        self.m = m
        self.h = h
        W, H = U.shape[-2], U.shape[-3]
        D = self.D = U.ndim - 1
        N = self.N = int(np.prod(U.shape[:-1]))
        nc = self.nc = N if m == 0 else N // 4**D
        check(
            U.dtype == np.float64
            and U.flags.c_contiguous
            and U.shape[-1] == 5
            and (m == 0 or W % 4 == H % 4 == 0)
            and D in (2, 3),
            "shape",
        )
        self.detail = detail
        pool = cp.get_default_memory_pool()
        prev = pool.used_bytes()
        self.fixed = cp.asarray(U)
        self.u = self.fixed.copy()
        self.o, self.a = cp.empty_like(self.u), cp.empty_like(self.u)
        grid = np.zeros(1, dtype=np.dtype("i4,i4,i4,i4,i4,f8,f8,u8", align=True))
        grid[0] = (W, H, N, D, bc, h, pout, self.fixed.data.ptr)
        check(grid.itemsize == 48, "Grid ABI")
        self.grid = cp.asarray(grid.view("u1"))
        self.zero = np.zeros(668)
        self.zero[:2] = 1e100
        self.st = cp.zeros(668)
        if m != 0:
            self.F = cp.empty((D, N, 5))
            self.R = cp.empty(((4 * D if m == 5 else D) + 2, N))
            self.b = cp.empty((N, 5))
            self.mark = cp.zeros(nc, cp.int32)
            self.blend = cp.zeros(nc)
            self.FS = self.st
            if m == 10:
                self.FS = cp.empty_like(self.F)
                self.shock = cp.zeros(nc, cp.int32)
                self.grad = cp.empty((N, 5))
                self.bound = cp.empty(2 * N)
                if detail:
                    self.before = cp.empty_like(self.F)
                    self.diff = cp.zeros(2)
                    self.changed = cp.zeros(nc, cp.int32)
        self.sync()
        self.workspace = pool.used_bytes() - prev

    def reset(self):
        self.u[:] = self.fixed
        self.st.set(self.zero)
        self.sync()

    def sync(self):
        cp.cuda.get_current_stream().synchronize()

    def call(self, k, count, *args):
        self.K[k](
            ((count + 127) // 128,),
            (128,),
            tuple(np.int32(x) if type(x) == int else x for x in args),
        )

    def prep(self, obs):
        if obs:
            self.st.set(self.zero)
        else:
            self.st[:23].set(self.zero[:23])
        self.mark.fill(0)
        self.call("sense", self.N, self.u, self.grid, self.mark)
        self.call(
            "bounds", self.N, self.u, self.grid, self.mark, self.b, self.st, self.m, self.blend
        )

    def attempt(self, remaining, factor=0.8, speed=0.0, obs=1):
        # Each attempt either commits all SSP stages, or restores the old state.
        N, D, m, G, st, op = self.N, self.D, self.m, self.grid, self.st, self.call
        self.o[:] = self.u
        self.details = []
        if m == 0:
            dt = min(remaining, 0.21 * self.h / speed)
            st.set(self.zero)
            for mix in (0.0, 0.5):
                op("fv", N, self.u, self.o, self.a, G, dt, mix, st)
                self.u, self.a = self.a, self.u
            z = st.get()
            cf = z[2] * dt / self.h
            check(0 < cf <= 1 / D and not z[5] and np.isfinite(z).all(), "FV safety")
            return dt, cf, [z]
        stage = []
        for rk, mix in enumerate((0.0, 0.75, 1 / 3)):
            self.prep(obs)
            if rk == 0:
                dt = min(remaining, factor * self.h / float(st[2]))
            op("edges", D * N, self.u, G, self.b, self.F, self.R, m, -1.0, st, obs, self.FS, st)
            if m == 10:
                self.shock.fill(0)
                op("compression", N, self.u, G, self.shock, 0.08, 0.02)
                op(
                    "budget",
                    N,
                    self.u,
                    self.o,
                    G,
                    self.F,
                    self.FS,
                    self.shock,
                    self.grad,
                    self.bound,
                    dt,
                    mix,
                    st,
                    obs,
                    0.5,
                )
                if self.detail:
                    self.before[:] = self.F
                op(
                    "restrict_flux",
                    N * D,
                    self.u,
                    G,
                    self.F,
                    self.FS,
                    self.grad,
                    self.bound,
                    self.R,
                    st,
                    obs,
                )
                if self.detail:
                    self.changed.fill(0)
                    self.diff.fill(0)
                    op("changed", N * D, G, self.before, self.F, self.diff, self.changed)
                    self.details.append(
                        (self.shock.get(), self.changed.get(), self.diff.get(), self.mark.get())
                    )
            if m == 5:
                op("greedy", N * D, self.u, G, self.F, self.R, st, obs)
            op("update", N, self.u, self.o, self.a, G, self.F, self.R, dt, mix, st, obs)
            if m == 10:
                op("capcheck", N, self.a, G, self.bound, st, obs)
            op("entropy", self.nc, G, self.R, st, obs)
            z = st.get() if obs else st[:23].get()
            cf = z[2] * (1 / self.h) * dt
            if cf > 1.000000001:
                self.u[:] = self.o
                return dt, cf, None
            check(
                dt > 1e-14
                and min(z[:2]) > 0
                and not (z[5] or z[15] or z[16])
                and np.isfinite(z).all(),
                ("DG safety", m, rk, z[:18]),
            )
            self.u, self.a = self.a, self.u
            stage.append(z)
        return dt, max(z[2] for z in stage) * dt * (1 / self.h), stage


def balance(a, init, flux, fv):
    w = 1.0
    for d, n in enumerate(a.shape[:-1]):
        if fv:
            continue
        s = [1] * a.ndim
        s[d] = n
        w = w * (np.tile([1, 5, 5, 1], n // 4).reshape(s) / 12)
    count = a[..., 0].size // (1 if fv else 4 ** (a.ndim - 1))
    delta = ((a - init) * w).reshape(-1, 5).sum(0) / count
    return float(np.max(abs(delta - flux / count)))
