"""Time grid and identifiers for the periodic wave."""
from math import ceil, pi

T = 0.75 / (1.2 * 0.8 * (2 * pi / 12))


def steps(n):
    return ceil(T * 96 * 2.3 / (12 / n) * (n / 12) ** (1 / 3))


def run_id(n, d, name, policy="base", phase=0.0):
    return (
        f"n{n:03}_d{d}_{name}"
        + ("" if policy == "base" else "_" + policy)
        + ("" if not phase else f"_phase{phase:.14g}")
    )
