"""Check the public certificate, with explicit optional full recomputation."""
import argparse
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "certificate"


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def integrity():
    checks = json.loads((DATA / "integrity.json").read_text())
    for name, expected in checks["files"].items():
        assert digest(ROOT / name) == expected, name
    records = {name: json.loads((DATA / (name + ".json")).read_text())
               for name in ["sampled", "scalars", "final"]}
    for stage, record in records.items():
        for name, expected in record["sources_sha256"].items():
            assert digest(ROOT / "verification" / stage / name) == expected, (stage, name)
    sampled, scalars, final = (records[name] for name in ["sampled", "scalars", "final"])
    assert final["source_sha256"] == digest(DATA / "sampled.json")
    assert final["scalar_defects_sha256"] == digest(DATA / "scalars.json")
    assert scalars["source_sha256"] == digest(DATA / "quadrature-config.json")
    quadrature_hash = hashlib.sha256(json.dumps(sampled["quadrature_records"],
                                               separators=(",", ":")).encode()).hexdigest()
    assert scalars["quadrature_sha256"] == quadrature_hash
    config = json.loads((DATA / "quadrature-config.json").read_text())
    assert config["quadrature_records"] == sampled["quadrature_records"]
    endpoint = json.loads((DATA / "endpoints.json").read_text())
    for side in ["lower", "upper"]:
        assert endpoint["decimal_" + side] == final["decimal_" + side]
        assert Fraction(endpoint["decimal_" + side]) == Fraction(
            int(endpoint["decimal_" + side + "_numerator"]), int(endpoint["decimal_denominator"]))
    repeated = json.loads((DATA / "final-4608.json").read_text())
    assert repeated["bits"] == 4608
    for side in ["lower", "upper"]:
        assert repeated["decimal_" + side] == endpoint["decimal_" + side]
    lo, hi = (Fraction(endpoint["decimal_" + side]) for side in ["lower", "upper"])
    assert hi - lo == Fraction(178492467114, 10**774)
    prefix = (DATA / "digits.txt").read_text().strip()
    assert len(prefix.split(".")[1]) == 762
    assert all(endpoint["decimal_" + side].startswith(prefix) for side in ["lower", "upper"])
    assert endpoint["decimal_lower"][len(prefix)] != endpoint["decimal_upper"][len(prefix)]
    witness = json.loads((DATA / "witness.json").read_text())
    whole = hashlib.sha256()
    for part in witness["parts"]:
        path = DATA / part["file"]
        assert path.stat().st_size == part["bytes"]
        assert digest(path) == part["sha256"]
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                whole.update(chunk)
    assert whole.hexdigest() == witness["sha256"]
    print("Checked certificate files, frozen sources, quadrature bindings, and exact endpoints.", flush=True)
    return endpoint


def run(relative, *args):
    environment = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    subprocess.run([sys.executable, str(ROOT / relative), *map(str, args)],
                   cwd=ROOT, env=environment, check=True, stdout=subprocess.DEVNULL)


def final_replay(sampled, scalars, output, bits):
    run("verification/final/043_witness_weighted_lifting/refine.py", sampled,
        "--bits", bits, "--scalar-defects", scalars, "--asymptotic-gram",
        "--norm-residual", "--corner-gap", "--endpoint-guard-digits", "12", "--output", output)
    return json.loads(output.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--integrity-only", action="store_true")
    parser.add_argument("--full", action="store_true", help="Recompute the large products and quadrature; requires substantial resources")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--bits", type=int, default=8192, help="Precision of the inexpensive final calculation")
    args = parser.parse_args()
    assert args.workers >= 1
    if args.integrity_only and args.full:
        parser.error("Choose either --integrity-only or --full")
    expected = integrity()
    if args.integrity_only:
        print("Integrity checks completed; no interval calculation was repeated.")
        return
    work = ROOT / "work"
    work.mkdir(exist_ok=True)
    sampled, scalars = DATA / "sampled.json", DATA / "scalars.json"
    if args.full:
        proposal = work / "witness.json.gz"
        with proposal.open("wb") as output:
            for part in json.loads((DATA / "witness.json").read_text())["parts"]:
                with (DATA / part["file"]).open("rb") as source:
                    while chunk := source.read(1024 * 1024):
                        output.write(chunk)
        print("Recomputing the sampled products. This is the expensive stage.", flush=True)
        sampled = work / "sampled-replay.json"
        run("verification/sampled/038_fast_gaussian/replay.py", DATA / "sampled.json", proposal,
            "--bits", "7680", "--workers", args.workers, "--output", sampled)
        print("Recomputing the scalar Gaussian errors.", flush=True)
        scalars = work / "scalars-replay.json"
        run("verification/scalars/044_rational_quadrature_defects/defects.py", sampled,
            "--bits", "4256", "--workers", args.workers, "--output", scalars)
    result = final_replay(sampled, scalars, work / "final-replay.json", args.bits)
    lo, hi = (Fraction(result["decimal_" + side]) for side in ["lower", "upper"])
    elo, ehi = (Fraction(expected["decimal_" + side]) for side in ["lower", "upper"])
    if args.full:
        assert elo <= lo <= hi <= ehi, "Recomputed interval does not establish the published endpoints"
        print("Full recomputation completed and establishes the published interval.")
    else:
        assert (lo, hi) == (elo, ehi), "The final rational endpoints did not reproduce"
        print("Final interval calculation reproduced both rational endpoints (762 common decimal places).")
        print("The saved large-product and quadrature records were used as inputs; this was not a full replay.")


if __name__ == "__main__":
    main()
