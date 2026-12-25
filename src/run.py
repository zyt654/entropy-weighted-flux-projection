"""Run one shock interaction from the experiment table."""
import argparse
import csv
from pathlib import Path

from cases import Job
from seal import seal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", help="Job identifier, e.g. B2_guard_n16")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    with (Path(__file__).resolve().parent.parent / "experiments.csv").open(
        encoding="utf-8", newline=""
    ) as file:
        jobs = {}
        for row in csv.DictReader(file):
            job = Job(
                row["case"],
                row["method"],
                int(row["n"]),
                int(row["frames"]),
                float(row["end_scale"]),
            )
            jobs[job.name] = job
    if args.job not in jobs:
        parser.error("Unknown job. See experiments.csv.")
    job = jobs[args.job]
    dest = args.out / job.name
    if dest.exists():
        parser.error("Choose a new output directory.")
    from solve import solve

    print(f"{job.name}: {job.frames} frames, {job.size / 1e9:.2f} GB of field data")
    dest.mkdir(parents=True)
    solve(job, dest)
    seal(job, dest)


if __name__ == "__main__":
    main()
