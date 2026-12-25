"""Stage diagnostics. No mutation of trajectory, RK, solver or guard arrays."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from engine import cuda_source
from gpu import cp, module


@lru_cache(None)
def _kernels():
    mod = module(
        cuda_source() + "\n" + Path(__file__).with_suffix(".cu").read_text(encoding="utf8")
    )
    return {
        name: mod.get_function("obs_" + name)
        for name in ("sensor", "final", "marks", "nodes", "edges", "pack")
    }


# Columns 0..35 shared with observe.cu. Off's coefficients and endpoint
# decisions are counterfactual. Its committed flux is always the P candidate.
_columns = (
    "max_sensor raw_marks physical_raw expanded_marks invalid_candidate_nodes "
    "max_candidate_state_delta max_candidate_pressure_delta max_pressure_excess "
    "max_guard_pressure_excess p_above_cap_nodes max_p_shortfall max_p_margin "
    "positive_demand_nodes zero_budget_nodes near_zero_nonzero_budget_nodes "
    "sum_positive_demand sum_net_linear sum_budget cancellation_samples "
    "sum_cancellation max_cancellation p_fits_but_r_limited_nodes "
    "budget_rebuild_mismatch theta_lt_one theta_zero sum_one_minus_theta "
    "would_max_flux_change left_decides right_decides both_decide "
    "all_active_ends_fit_edges left_fits_requests right_fits_requests "
    "sensor_edge sensor_strict_pairs would_change_edges"
).split()
_ints = frozenset(
    [1, 2, 3, 4, 9, 12, 13, 14, 18, 21, 22, 23, 24, 27, 28, 29, 30, 31, 32, 33, 34, 35]
)


class Observer:
    """All four RK inputs remain live until capture returns.

    max_sensor and sensor_edge use the same edge, ties go to the smallest
    global index. Near-zero excludes exact zero. Budget tolerance and
    cancellation cutoff both use 64 eps * max(1, |p(V)|, |p(B)|).
    Endpoint counters use would-be changed edges, even for G-off.
    """

    def __init__(self, e):
        if e.D != 2 or e.m not in (-1, 1, 3, 10) or (e.m == 10 and not e.detail):
            raise ValueError("Observer expects the periodic wave engine with detail on G")
        self.e = e
        self.guard = e.m == 10
        self.k = _kernels()
        self.blocks = (2 * e.N + 127) // 128
        self.i = cp.empty(self.blocks, dtype=cp.int32)
        self.v = cp.empty(self.blocks, dtype=cp.float64)
        self.out = cp.empty(len(_columns), dtype=cp.float64)
        self.counts = cp.empty(3, dtype=cp.int32)
        self.ok = cp.empty(e.N, dtype=cp.int32)
        self.indices = cp.empty(2 * e.N, dtype=cp.int32)
        self.mask = e.shock if self.guard else cp.empty(e.nc, dtype=cp.int32)
        self.changed = 0

    def capture(self, dt, mix, off=False):
        e, k = self.e, self.k
        if off and not self.guard:
            raise ValueError("G-off must compute the full candidate")
        self.out.fill(0)
        self.counts.fill(0)
        if not self.guard:
            self.mask.fill(0)
            e.call("compression", e.N, e.u, e.grid, self.mask, 0.08, 0.02)
        k["sensor"]((self.blocks,), (128,), (e.grid, e.u, self.v, self.i, self.counts[1:]))
        k["final"]((1,), (128,), (self.v, self.i, np.int32(self.blocks), self.out, self.counts))
        k["marks"](((e.nc + 127) // 128,), (128,), (e.grid, self.mask, e.mark, self.out))
        if self.guard:
            k["nodes"](
                ((e.N + 127) // 128,),
                (128,),
                (
                    e.grid,
                    e.u,
                    e.o,
                    e.a,
                    e.before,
                    e.FS,
                    e.F,
                    e.grad,
                    e.bound,
                    np.float64(dt),
                    np.float64(mix),
                    self.out,
                    self.ok,
                ),
            )
            k["edges"](
                (self.blocks,),
                (128,),
                (
                    e.grid,
                    e.before,
                    e.FS,
                    e.F,
                    e.grad,
                    e.bound,
                    self.ok,
                    self.out,
                    self.indices,
                    self.counts[2:],
                ),
            )
        k["pack"]((1,), (32,), (self.counts, self.out))
        values = self.out.get()
        if not np.isfinite(values).all():
            raise ArithmeticError("nonfinite observation")
        if bool(values[1]) != bool(values[34]):
            raise ArithmeticError("raw pressure mark inconsistent with strict pair comparison")
        # A threshold division can round to 1 even when the multiplication
        # comparison succeeds. Only differences outside round-off are fatal.
        if (
            bool(values[1]) != bool(values[0] > 1.0)
            and abs(values[0] - 1.0) > 16 * np.finfo(float).eps
        ):
            raise ArithmeticError("joint maximum inconsistent with raw pressure mark")
        if self.guard and (values[4] or values[27:30].sum() != values[35]):
            raise ArithmeticError("invalid candidate pressure or endpoint attribution")
        row = {
            name: (
                "NA"
                if not self.guard and (4 <= j <= 32 or j == 35)
                else int(val)
                if j in _ints
                else float(val)
            )
            for j, (name, val) in enumerate(zip(_columns, values))
        }
        self.changed = int(values[35]) if self.guard and not off else 0
        row["changed_edges"] = self.changed if self.guard else "NA"
        row["max_flux_change"] = (0.0 if off else float(values[26])) if self.guard else "NA"
        return row

    def ids(self):
        """Sorted actual (committed) changed edges of most recent capture."""
        return (
            np.sort(self.indices[: self.changed].get()) if self.changed else np.empty(0, np.int32)
        )
