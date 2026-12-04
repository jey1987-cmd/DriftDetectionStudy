#!/usr/bin/env python3
"""
Reproduce the simulated dataset (synthetic municipal-311 corpus) used in the study.

What this script does, in order:
  1. Regenerates the four single-seed arms (BASE, B, C, D; magnitude "medium",
     seed 20260821, 90 days x 2,000 records) with python/generate_311_corpus.py.
  2. Runs the generator's own validation gate on every regenerated arm
     (the reference window, days 15-34, must be statistically stable).
  3. Compares the SHA-256 checksum of every regenerated daily file with
     corpus_sha256.txt, the checksums of the corpus used in the paper.
     A match means the regenerated data are byte-for-byte identical.
  4. Optionally (--replicates N) regenerates N independent realizations of each arm
     (seeds 20260822 ... 20260821+N) with python/gen_replicates.py. These are not
     shipped in the repository; they are regenerated from the seed list, and each
     must pass the same gate.

Needs only Python 3.9+ and the standard library. No Snowflake account, no network,
no cost. Steps 1-3 take about 10 seconds; adding 10 replicates takes about 2.5 minutes (Linux, 1 CPU core).

Usage
    python reproduce_dataset.py                       # arms only, check checksums
    python reproduce_dataset.py --replicates 10       # also the 40 replicate corpora
    python reproduce_dataset.py --out /tmp/corpus_check
Exit status is 0 only if every gate passes and every checksum matches.
"""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
GEN = HERE / "python" / "generate_311_corpus.py"
REP = HERE / "python" / "gen_replicates.py"
SUMS = HERE / "corpus_sha256.txt"
ARMS = ["BASE", "B", "C", "D"]
MAGNITUDE = "medium"


def run(cmd):
    return subprocess.run([sys.executable, *map(str, cmd)], capture_output=True, text=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "reproduced_corpus",
                    help="where to write the regenerated corpus (default: %(default)s)")
    ap.add_argument("--replicates", type=int, default=0,
                    help="also regenerate N replicate realizations per arm (default: 0)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    ok = True
    for arm in ARMS:
        print(f"[1/3] generating arm {arm} ...", flush=True)
        r = run([GEN, "--arm", arm, "--magnitude", MAGNITUDE, "--out", args.out])
        if r.returncode != 0:
            print(r.stdout, r.stderr, sep="\n")
            return 1
    for arm in ARMS:
        r = run([GEN, "--validate", args.out / arm])
        passed = r.returncode == 0 and "GATE PASSED" in r.stdout
        print(f"[2/3] validation gate, arm {arm}: {'PASSED' if passed else 'FAILED'}")
        ok &= passed

    expected = {}
    for line in SUMS.read_text().splitlines():
        digest, name = line.split("  ", 1)
        expected[name] = digest
    checked = bad = 0
    for name, digest in expected.items():
        rel = Path(name).relative_to("corpus")
        f = args.out / rel
        checked += 1
        if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest() != digest:
            bad += 1
            print(f"  MISMATCH: {name}")
    print(f"[3/3] checksums: {checked - bad}/{checked} files identical to the paper's corpus")
    ok &= bad == 0

    if args.replicates:
        print(f"[+] generating {args.replicates} replicates per arm ...", flush=True)
        r = run([REP, "--n", args.replicates, "--magnitude", MAGNITUDE, "--out", args.out])
        print(r.stdout.strip().splitlines()[-2] if r.stdout.strip() else r.stderr)
        ok &= r.returncode == 0

    print("RESULT:", "REPRODUCED" if ok else "NOT REPRODUCED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
