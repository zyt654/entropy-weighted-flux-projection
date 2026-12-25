"""Experiment identifiers, initial states and atomic result files."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from cases import Job, check, digest, initial

ROOT = Path(__file__).resolve().parent

TAGS = {"S": "scalar", "P": "proj", "G": "guard", "F": "fv", "L": "linchan"}
X = np.array([1.06, 1.18, 1.32, 1.48])


def read(path):
    return json.loads(Path(path).read_bytes())


def convert(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, Path):
        return str(v)
    raise TypeError(type(v))


def write(path, d):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(
        json.dumps(d, indent=2, ensure_ascii=False, default=convert, allow_nan=False) + "\n",
        encoding="utf8",
    )
    tmp.replace(path)


def save(path, compress=False, **kw):
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as f:
        (np.savez_compressed if compress else np.savez)(f, **kw)
    tmp.replace(path)


def load(p):
    with np.load(p, allow_pickle=False) as z:
        return dict(z)


def rows(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def table(p, arr):
    check(len(arr) > 0, "empty table " + str(p))
    tmp = p.with_suffix(".part")
    with tmp.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(arr[0]))
        w.writeheader()
        w.writerows(arr)
    tmp.replace(p)


def hasharr(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def ginit(ell, fv, n, mini=False):
    check(ell in (2, 2.5, 3) and n % 2 == 0, "length")
    a = initial(Job("G1", "fv" if fv else "guard", n))
    H = n if fv else 4 * n
    check(a.shape == (H, H, 2 * H, 5) and a.dtype == np.float64, "G1 input")
    tail = a[0, 0, -1, :]
    check(np.all(a[:, :, H:, :] == tail), "nonuniform postshock")
    # Keep the two coincident LGL traces at x=1 on their original sides.
    b = np.empty((H, H, int(ell * H), 5), dtype=np.float64)
    b[:, :, : 2 * H, :] = a
    b[:, :, 2 * H :, :] = tail
    return b


def times(last):
    a = np.linspace(0, Job("G1", "guard", 16, 91, 1.5).final, 91)
    check(len(a) == 91 and last in (90, 140), "time grid")
    return np.r_[a, a[-1] + a[-1] / 90 * np.arange(1, last - 89)]


def seal(folder, meta, files):
    records = {str(p.relative_to(folder)): digest(p) for p in sorted(files)}
    check(len(records) > 0, "empty job")
    write(folder / "DONE", dict(meta=meta, files=records))


def verified(folder):
    rec = read(folder / "DONE")
    for k, v in rec["files"].items():
        p = (folder / k).resolve()
        check(p.is_relative_to(folder.resolve()) and digest(p) == v, "integrity " + str(p))
    return rec["meta"]


def release_id():
    files = sorted(p for p in ROOT.iterdir() if p.suffix in (".py", ".cu", ".cuh", ".cpp", ".h"))
    return hashlib.sha256("".join(p.name + digest(p) for p in files).encode()).hexdigest()


def files_for(folder):
    return [
        p
        for p in folder.rglob("*")
        if p.is_file()
        and p.name not in ("DONE", "resume.npz", "progress.json")
        and not p.name.endswith(".part")
    ]
