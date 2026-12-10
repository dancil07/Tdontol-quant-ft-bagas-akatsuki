"""Checks on the logs of the tiny tasks run in the image (standard library only).

  markers LOG...                       exit 1 when a log has a line that makes a run invalid (MARKERS)
  trained --asym LOG SYMMETRIC_LOG...  exit 1 when the asymmetric run published a trained candidate (block-AP or
                                       end to end) and a symmetric run on the same model and seed did not; also exit 1
                                       when the asymmetric run published none: then the runs show nothing about the
                                       symmetric formats' training, and a pass would be empty
  e-target LOG TASK_DIR                exit 1 unless the run printed `qc.aim: round 1 ... e_target=` and the value is
                                       min(knee - (priced - r) + SLOPE / (2 x curvature), knee - EVAL_GAP) - 1
                                       within 2e-5, with priced and r from the `qc: final` line before it and knee
                                       and curvature from the task's QUANT_TARGET

Usage: python3 ops/ci/check_runs.py <check> ...
"""
import json
import re
import sys
from pathlib import Path

MARKERS = ("Traceback", "stage failed:", "block-ap failed", "e2e failed", "lkd failed", "lkd: aborted",
           "FIXED-EXPORT-BROKEN", "FREEFORM-PUBLISH-BROKEN")
TRAINED = re.compile(r"published (blockap|e2e[\w-]*): r ")
FINAL = re.compile(r"qc: final: c=\S+ alloc=.* r=([0-9.]+) priced at ([0-9.]+) ")
AIM = re.compile(r"qc\.aim: round 1 c=\S+ .*e_target=(-?[0-9.]+)")
EVAL_GAP, SLOPE, TOLERANCE = 0.0045, 5.0, 2e-5  # src/core/constants.py FF_AIM_EVAL_GAP, SEARCH_DEFAULT_SLOPE


def lines(path):
    return Path(path).read_text(errors="replace").splitlines()


def markers(paths):
    bad = 0
    for path in paths:
        hits = [(i, line) for i, line in enumerate(lines(path), 1) if any(m in line for m in MARKERS)]
        for i, line in hits[:5]:
            print(f"MARKER {path}:{i}: {line.strip()}")
        print(f"{path}: {len(hits)} marker lines")
        bad += bool(hits)
    return 1 if bad else 0


def trained(asym, symmetric):
    def published(path):
        return [m.group(1) for m in map(TRAINED.search, lines(path)) if m]

    reference = published(asym)
    print(f"{asym}: trained candidates published {reference or 'none'}")
    bad = 0
    for path in symmetric:
        got = published(path)
        ok = bool(got) or not reference
        print(f"{path}: trained candidates published {got or 'none'} -> {'OK' if ok else 'MISSING'}")
        bad += not ok
    if not reference:
        print(f"{asym}: the asymmetric run published no trained candidate, so these runs cannot show that the "
              "symmetric formats train as it does: EMPTY")
        bad += 1
    return 1 if bad else 0


def e_target(log, task_dir):
    target = json.loads(json.loads((Path(task_dir) / "task.json").read_text())["env"]["QUANT_TARGET"])
    knee, curvature = float(target["knee"]), float(target["penalty_curvature"])
    final = None
    for line in lines(log):
        m = FINAL.search(line)
        if m:
            final = (float(m.group(1)), float(m.group(2)))
            continue
        m = AIM.search(line)
        if m:
            if final is None:
                print(f"{log}: an e_target line with no qc: final line before it: {line.strip()}")
                return 1
            r, priced = final
            printed = float(m.group(1))
            computed = min(knee - (priced - r) + SLOPE / (2.0 * curvature), knee - EVAL_GAP) - 1.0
            ok = abs(printed - computed) <= TOLERANCE
            print(f"{log}: knee {knee} curvature {curvature} r {r} priced {priced} -> e_target computed "
                  f"{computed:.6f}, printed {printed:.5f}, diff {printed - computed:+.6f}: {'OK' if ok else 'DIFFERENT'}")
            return 0 if ok else 1
    print(f"{log}: no `qc.aim: round 1 ... e_target=` line")
    return 1


def main():
    check, args = sys.argv[1], sys.argv[2:]
    if check == "markers":
        return markers(args)
    if check == "trained":
        if len(args) < 3 or args[0] != "--asym":
            raise SystemExit("usage: check_runs.py trained --asym LOG SYMMETRIC_LOG...")
        return trained(args[1], args[2:])
    if check == "e-target":
        return e_target(*args)
    raise SystemExit(f"unknown check {check!r}")


if __name__ == "__main__":
    sys.exit(main())
