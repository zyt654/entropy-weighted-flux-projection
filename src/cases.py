"""Length in channel heights. x in [0,2]; other coordinates in [0,1]."""
import hashlib
import math
from dataclasses import dataclass

import numpy as np

g = 1.4


@dataclass(frozen=True)
class Case:
    code: str
    M: float
    turn: float
    swirl: float
    R: float = 0.095

    @property
    def D(self):
        return 2 if self.code[0] in "CE" else 3

    @property
    def U(self):
        return self.M * math.sqrt(g)

    @property
    def theta(self):
        return math.radians(self.turn)

    @property
    def beta(self):
        if not self.turn:
            return math.pi / 2
        a, b = math.asin(1 / self.M), math.radians(63)
        for _ in range(60):
            x = (a + b) / 2
            z = (
                2
                / math.tan(x)
                * (self.M**2 * math.sin(x) ** 2 - 1)
                / (self.M**2 * (g + math.cos(2 * x)) + 2)
            )
            if z < math.tan(self.theta):
                a = x
            else:
                b = x
        return (a + b) / 2

    @property
    def slope(self):
        return math.tan(self.beta - self.theta) if self.turn else 0.0

    @property
    def jmp(self):
        mn = self.M * math.sin(self.beta)
        r = (g + 1) * mn**2 / (2 + (g - 1) * mn**2)
        p = 1 + 2 * g / (g + 1) * (mn**2 - 1)
        return r, p, self.U * math.hypot(math.cos(self.beta), math.sin(self.beta) / r)

    @property
    def hit(self):
        return (1 - 0.45) / (self.U * math.cos(self.theta))

    @property
    def end(self):
        return self.hit + 0.56 / self.jmp[2] if self.D == 3 else 0.64

    @property
    def centers(self):
        return [0.5 - 2 * self.R, 0.5 + 2 * self.R] if self.code == "D1" else [0.5]

    def y(self, x):
        return (
            self.slope + (1 - x) * math.tan(self.theta) if self.turn else np.asarray(x) * 0 + 0.5
        )

    def period(self, d):
        return d == 2 or (d == 1 and not self.turn)


cases = {
    c.code: c
    for c in [
        Case("A1", 2.5, 10, 0.12),
        Case("A2", 2.5, 15, 0.12),
        Case("B1", 1.3, 0, 0.16),
        Case("B2", 1.5, 0, 0.16),
        Case("C1", 2.5, 12, 0, 0.045),
        Case("D1", 2.0, 0, 0.12, 0.075),
        Case("E1", 2.5, 15, 0),
        Case("F1", 1.5, 0, 0.32),
    ]
}
from channel import channel_case

cases["G1"] = channel_case(Case)
S, Q, P = "scalar", "sequential", "proj"
public = ["hennemann", "linchan"]
abl = ["identity", "axis", "strict", "pos"]
methods = [
    "fv",
    S,
    Q,
    P,
    "strict",
    "linchan",
    "hennemann",
    "identity",
    "axis",
    "pos",
    "guard",
    "trace",
]
# One factor at a time. Omitted factors are always set to the nominal values.
guard_params = {
    "guard": (0.08, 0.02, 0.5),
    "guard_pa": (0.04, 0.02, 0.5),
    "guard_pb": (0.12, 0.02, 0.5),
    "guard_va": (0.08, 0.01, 0.5),
    "guard_vb": (0.08, 0.03, 0.5),
    "guard_ka": (0.08, 0.02, 0.25),
    "guard_kb": (0.08, 0.02, 0.75),
}
modal_params = {
    "hennemann": (1.0, 0.5),
    "hennemann_ha1": (1.0, 1.0),
    "hennemann_htlo": (0.5, 0.5),
    "hennemann_hthi": (2.0, 0.5),
}


@dataclass(frozen=True)
class Job:
    code: str
    method: str
    n: int
    frames: int = 61
    end_scale: float = 1.0

    def __post_init__(self):
        if self.n < 1 or self.frames < 2:
            raise ValueError("invalid mesh or output count")
        if self.end_scale != 1.0 and (
            self.end_scale != 1.5 or self.code != "G1" or self.frames != 91
        ):
            raise ValueError("only G1 with 91 frames can extend to 1.5 T")
        if self.frames == 91 and self.end_scale != 1.5:
            raise ValueError("91 frames require end_scale=1.5")

    @property
    def name(self):
        return f"{self.code}_{self.method}_n{self.n}" + ("_f91" if self.end_scale != 1.0 else "")

    @property
    def final(self):
        return self.end_scale * (cases["B2"].end if self.code == "G1" else self.c.end)

    @property
    def guard(self):
        return guard_params.get(self.method, guard_params["guard"])

    @property
    def modal(self):
        return modal_params.get(self.method, modal_params["hennemann"])

    @property
    def c(self):
        return cases[self.code]

    @property
    def fv(self):
        return self.method in ("fv", "altfv")

    @property
    def kernel(self):
        if self.method in guard_params:
            return methods.index("guard")
        if self.method in modal_params:
            return methods.index("hennemann")
        aliases = dict(halfp=P, halfs=S, wallp=P, walls=S)
        return (
            -1 if self.method == "altfv" else methods.index(aliases.get(self.method, self.method))
        )

    @property
    def bc(self):
        return (
            3
            if self.code == "G1"
            else 4
            if self.method in ("wallp", "walls")
            else 1
            if self.c.turn
            else 2
        )

    @property
    def dt_factor(self):
        return 0.4 if self.method in ("halfp", "halfs") else 0.8

    @property
    def hnodes(self):
        return self.n * (1 if self.fv else 4)

    @property
    def size(self):
        return self.frames * 2 * self.hnodes**self.c.D * 40

    @property
    def shape(self):
        return (self.hnodes,) * (self.c.D - 1) + (2 * self.hnodes, 5)


def coord(n, fv):
    if fv:
        return (np.arange(n) + 0.5) / n
    xi = np.array([-1, -1 / np.sqrt(5), 1 / np.sqrt(5), 1.0])
    return ((np.arange(n)[:, None] + 0.5 + 0.5 * xi) / n).ravel()


def initial(j):
    c = j.c
    d = c.D
    a = coord(j.n, j.fv)
    x = np.r_[a, a + 1]
    x, y, z = np.meshgrid(x, a, a if d == 3 else [0.5], sparse=True, indexing="ij")
    r, p2, u2 = c.jmp
    # The LGL traces on a shock fitting the x=1 interface are one-sided.
    pre = (
        ((y > x * c.slope) | (x == 0))
        if c.turn
        else (np.arange(len(x))[:, None, None] < len(x) // 2)
    )
    t = c.theta
    co, si = math.cos(t), math.sin(t)
    # q transverse to incoming axis; tapered axial leading front of vortex tube.
    q = (y - c.y(x)) * co
    U = c.U
    vs = ws = 0.0
    p = 1.0
    amp = 0.5 * (1 - np.tanh((x - 0.45) / 0.065))
    if c.code == "C1":
        # Parallel finite-thickness layer, convected seed in initial data.
        U = c.U * (1 + 0.14 * np.tanh(q / c.R))
        vs = (
            0.012
            * c.U
            * np.sin(2 * np.pi * x / 0.32)
            * np.exp(-((q / 0.075) ** 2) - ((x - 0.41) / 0.22) ** 4)
        )
    for i, zc in enumerate(c.centers):
        rad = (q * q + (z - zc) ** 2) / c.R**2
        b = (-1) ** i * c.swirl * U * amp * np.exp(0.5 * (1 - rad))
        vs = vs - b * (z - zc) / c.R
        ws = ws + b * q / c.R
        p = p - 0.5 * b * b
    u = np.where(pre, U * co + vs * si, u2)
    v = np.where(pre, -U * si + vs * co, 0.0)
    w = np.where(pre, ws, 0.0)
    rho = np.where(pre, 1.0, r)
    p = np.where(pre, p, p2)
    e = p / (g - 1) + 0.5 * rho * (u * u + v * v + w * w)
    Z = np.stack(np.broadcast_arrays(rho, rho * u, rho * v, e, rho * w), axis=0).T
    return np.ascontiguousarray(Z if d == 3 else Z[0])


def digest(p):
    with open(p, "rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def check(x, msg):
    if not x:
        raise ArithmeticError(msg)
