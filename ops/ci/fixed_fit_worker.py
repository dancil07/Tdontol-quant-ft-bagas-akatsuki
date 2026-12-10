"""The worker with the aim exponent fixed at p = 2.2 (CI and the CPU gates only, never a pod).

src.freeform.recovery.fit_exponent_why runs as written; one line `ci.fixed-fit: p=2.2 natural=<its p | none>
points=<n> why=<its reason | ok>` reports it, and the caller gets (2.2, ""). Nothing else is replaced. p = 2.2 is the
median of eight fits on real tasks, rounded: on the tiny models of the CI tasks the gptq trials are too few and too
close for a usable fit, and the stages after the aim would never run there.

Run from the repository root (the supervisor starts the worker there): python <this file> <worker argv>
"""
import os
import sys

sys.path.insert(0, os.getcwd())

import src.freeform.recovery as recovery  # noqa: E402
import src.worker  # noqa: E402

FIXED_P = 2.2
_natural_fit = recovery.fit_exponent_why


def fixed_fit_exponent_why(points):
    points = list(points)
    p, why = _natural_fit(points)
    natural = "none" if p is None else f"{p:.4f}"
    print(f"ci.fixed-fit: p={FIXED_P} natural={natural} points={len(points)} why={why or 'ok'}", flush=True)
    return FIXED_P, ""


recovery.fit_exponent_why = fixed_fit_exponent_why

if __name__ == "__main__":
    sys.exit(src.worker.main(sys.argv[1:]))
