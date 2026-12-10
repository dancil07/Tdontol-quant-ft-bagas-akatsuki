"""Checks on the logs of the tiny tasks run in the image (standard library only).

  markers LOG...                       exit 1 when a log has a line that makes a run invalid: MARKERS in every log,
                                       and FIXED_MARKERS (one candidate whose export or check failed, or whose
                                       score was not finite) in every log whose path holds `fx-`
  trained --asym LOG SYMMETRIC_LOG...  exit 1 unless the asymmetric run and every symmetric run each published a
                                       trained candidate (block-AP or end to end) with a gain of at least MIN_GAIN
                                       and every symmetric run had a room of at least MIN_HEADROOM; a run with less
                                       room cannot show here that it trains, and a run that published no trained
                                       candidate leaves nothing to compare
  attempted LOG...                     for a symmetric run that may have too little room for `trained`: with a room
                                       of at least MIN_HEADROOM, exit 1 unless it published a trained candidate with a
                                       gain of at least MIN_GAIN; with less room, exit 1 unless every layer 1..n has a
                                       `block-ap layer k/n: mse a -> b` line and b < a on each, there is an `after
                                       block-ap: cal loss` line, and there is a `published blockap: r` line or a
                                       `candidate blockap not published: r ... is not better than the published ...`
                                       line
  e-target LOG TASK_DIR                exit 1 unless the run printed `qc.aim: round 1 ... e_target=` and the value is
                                       min(knee - (priced - r) + SLOPE / (2 x curvature), knee - EVAL_GAP) - 1
                                       within 2e-5, with priced and r from the `qc: final` line before it and knee
                                       and curvature from the task's QUANT_TARGET

Floor r: the number of the first `published floor-measured: r` line. Trained r: the smallest number of the
`published blockap: r` and `published e2e...: r` lines (none: no trained candidate published). Room: floor r - 1.
Gain: floor r - trained r. The logs print r with 4 decimals; room and gain are rounded to 6 decimals before they
are compared, so a printed value exactly at a threshold reaches it.

Usage: python3 ops/ci/check_runs.py <check> ...
"""
import json
import re
import sys
from pathlib import Path

MARKERS = ("Traceback", "stage failed:", "block-ap failed", "e2e failed", "lkd failed", "lkd: aborted",
           "FIXED-EXPORT-BROKEN", "FREEFORM-PUBLISH-BROKEN")
FIXED_MARKERS = ("not published: export failed", "not published: check failed", "not published: score")
TRAINED = re.compile(r"published (blockap|e2e[\w-]*): r ([0-9.]+)")
FLOOR = re.compile(r"published floor-measured: r ([0-9.]+)")
LAYER = re.compile(r"block-ap layer (\d+)/(\d+): mse (\S+?) -> (\S+?),")
AFTER = "after block-ap: cal loss"
BLOCKAP = re.compile(r"published blockap: r ")
NOT_BETTER = re.compile(r"candidate blockap not published: r \S+ is not better than the published ")
MIN_GAIN = 0.05
MIN_HEADROOM = 0.10
FINAL = re.compile(r"qc: final: c=\S+ alloc=.* r=([0-9.]+) priced at ([0-9.]+) ")
AIM = re.compile(r"qc\.aim: round 1 c=\S+ .*e_target=(-?[0-9.]+)")
EVAL_GAP, SLOPE, TOLERANCE = 0.0045, 5.0, 2e-5  # src/core/constants.py FF_AIM_EVAL_GAP, SEARCH_DEFAULT_SLOPE


def lines(path):
    return Path(path).read_text(errors="replace").splitlines()


def floor_r(text):
    found = [float(m.group(1)) for m in map(FLOOR.search, text) if m]
    return found[0] if found else None


def trained_r(text):
    found = [float(m.group(2)) for m in map(TRAINED.search, text) if m]
    return min(found) if found else None


def show(v):
    return "none" if v is None else f"{v:.4f}"


def markers(paths):
    bad = 0
    for path in paths:
        own = MARKERS + (FIXED_MARKERS if "fx-" in str(path) else ())
        hits = [(i, line) for i, line in enumerate(lines(path), 1) if any(m in line for m in own)]
        for i, line in hits[:5]:
            print(f"MARKER {path}:{i}: {line.strip()}")
        print(f"{path}: {len(hits)} marker lines" + (" (fixed-run markers included)" if len(own) > len(MARKERS) else ""))
        bad += bool(hits)
    return 1 if bad else 0


def trained(asym, symmetric):
    bad = 0
    for path, sym in [(asym, False)] + [(p, True) for p in symmetric]:
        text = lines(path)
        floor, best = floor_r(text), trained_r(text)
        room = None if floor is None else round(floor - 1.0, 6)
        gain = None if floor is None or best is None else round(floor - best, 6)
        problems = []
        if floor is None:
            problems.append("no `published floor-measured: r` line")
        if best is None:
            problems.append("no trained candidate published")
        if gain is not None and gain < MIN_GAIN:
            problems.append(f"gain below MIN_GAIN {MIN_GAIN}")
        if sym and room is not None and room < MIN_HEADROOM:
            problems.append(f"room below MIN_HEADROOM {MIN_HEADROOM}: this run cannot show that it trains")
        print(f"{path} ({'symmetric' if sym else 'asymmetric'}): floor r {show(floor)}, trained r {show(best)}, "
              f"gain {show(gain)}, room {show(room)} -> {'; '.join(problems) or 'OK'}")
        bad += bool(problems)
    return 1 if bad else 0


def attempted(paths):
    bad = 0
    for path in paths:
        text = lines(path)
        floor = floor_r(text)
        room = None if floor is None else round(floor - 1.0, 6)
        problems = []
        if room is None:
            problems.append("no `published floor-measured: r` line")
            print(f"{path}: floor r none -> {'; '.join(problems)}")
            bad += 1
            continue
        if room >= MIN_HEADROOM:
            best = trained_r(text)
            gain = None if best is None else round(floor - best, 6)
            if best is None:
                problems.append("no trained candidate published")
            elif gain < MIN_GAIN:
                problems.append(f"gain below MIN_GAIN {MIN_GAIN}")
            print(f"{path}: floor r {show(floor)}, room {show(room)} (at least MIN_HEADROOM {MIN_HEADROOM}: the run "
                  f"must show that it trains), trained r {show(best)}, gain {show(gain)} -> {'; '.join(problems) or 'OK'}")
            bad += bool(problems)
            continue
        layers = [m for m in map(LAYER.search, text) if m]
        counts = sorted({int(m.group(2)) for m in layers})
        if not layers:
            problems.append("no `block-ap layer k/n: mse a -> b` line")
        elif len(counts) > 1:
            problems.append(f"the layer lines disagree on the number of layers {counts}")
        else:
            missing = sorted(set(range(1, counts[0] + 1)) - {int(m.group(1)) for m in layers})
            if missing:
                problems.append(f"no layer line for layer {missing} of {counts[0]}")
        for m in layers:
            try:
                down = float(m.group(4)) < float(m.group(3))
            except ValueError:
                down = False
            if not down:
                problems.append(f"layer {m.group(1)}/{m.group(2)}: mse {m.group(3)} -> {m.group(4)} is not lower")
        if not any(AFTER in line for line in text):
            problems.append(f"no `{AFTER}` line")
        if not any(BLOCKAP.search(line) or NOT_BETTER.search(line) for line in text):
            problems.append("no `published blockap: r` line and no `candidate blockap not published: r ... is not "
                            "better than the published ...` line")
        print(f"{path}: floor r {show(floor)}, room {show(room)}, {len(layers)} layer lines -> "
              f"{'; '.join(problems) or 'OK'}")
        bad += bool(problems)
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
    if check == "attempted":
        if not args:
            raise SystemExit("usage: check_runs.py attempted LOG...")
        return attempted(args)
    if check == "e-target":
        return e_target(*args)
    raise SystemExit(f"unknown check {check!r}")


if __name__ == "__main__":
    sys.exit(main())
