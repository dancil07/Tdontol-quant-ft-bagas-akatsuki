"""Build tiny tasks with the repository's own test helpers, laid out the way the validator's trainer mounts a job:
<out>/<name>/cache (read-only at /cache) and <out>/<name>/ckpt (read-write at /app/checkpoints). Writes
<out>/<name>/task.json with the in-container argv and environment, the track, and the same task in host form
(host_argv, host_env: the paths of this machine) for a run outside the image.

The tasks, by name:
  ff             freeform, a random model, the ratio target of the tests (knee 1.04)
  ff-strict      freeform on a model trained to memorise its train rows (the memorised regime, where the block-AP
                 rounds run and print e_target), with a nats target that has the penalty geometry of the 7 Dec R1
                 task: knee 1.0281, penalty_curvature 5062.1; its calibration rows are coin_rows
  fx             fixed W2A16_ASYM_G64, 300 train rows (block-AP has too few sequences: the floor)
  fx-<FORMAT>    fixed, one of the six launch formats (FORMATS below), 2400 train rows so that block-AP runs, on the
                 memorised model of ff-strict with coin_rows as calibration (memorised_task): every format starts from
                 the same model, rows and seed, and a trained candidate can beat the floor
  ff-mem         freeform on a 4-layer model trained by memorise(), the memorised regime in which the latent
                 distillation stage can arm; 1200 train rows: coin_rows and instruct_rows(1010), shuffled; calibration
                 rows: coin_rows, each with one more token at its end (its last token again, label -100), so that
                 the coin rows stay in the train split (prepare drops a train row with the tokens of a calibration
                 row); the ratio target of the tests on the calibration reference loss; 20 minutes (mem_task)

Run from the repository root:  PYTHONPATH=. uv run python ops/ci/make_tasks.py <out_dir> [name ...]
With no name: ff and fx.
"""
import json
import os
import random
import sys
from pathlib import Path

from tests.synth_hf import make_hf_model_dir
from tests.test_contract import SPEC_W2, TARGET_FF
from tests.test_data import INSTRUCT
from tests.test_fixed_route import fixed_task
from tests.test_prepare import WORDS, instruct_rows, make_task

HOURS = {"ff": "0.05", "ff-strict": "0.08", "fx": "0.05", "ff-mem": repr(20.0 / 60.0)}
FIXED_HOURS = "0.08"
DROP = {"--cache-root", "--checkpoints-root"}
KEEP_ENV = ("QUANT_TARGET", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")

# The fixed formats a task can carry (bits, group size, symmetric), named as the validator names them.
FORMATS = {
    "W3A16_ASYM_G128": (3, 128, False),
    "W3A16_SYM_G128": (3, 128, True),
    "W2A16_ASYM_G128": (2, 128, False),
    "W2A16_ASYM_G64": (2, 64, False),
    "W2A16_SYM_G64": (2, 64, True),
    "W2A16_ASYM_G32": (2, 32, False),
}

# ff-strict: the penalty a nats task sets (budget, cap in nats per token; curvature per nats squared), moved to the
# geometry in r that a task with reference loss REFERENCE_EMULATED has (the R1 task of 7 Dec 2026). The ratio fields
# follow from them exactly as the validator derives them for a nats task.
BUDGET_NATS, CAP_NATS, CURVATURE_NATS = 0.04, 0.08, 2500.0
REFERENCE_EMULATED = 1.4229691711


def large_rows(n, offset=0):
    """2400 train rows instead of 300 (the calibration rows are unchanged): enough sequences for block-AP."""
    return instruct_rows(n * 8 if n == 300 else n, offset)


def fixed_spec(fmt):
    bits, group, symmetric = FORMATS[fmt]
    return {**SPEC_W2, "weight_bits": bits, "group_size": group, "symmetric": symmetric}


def strict_target(reference_loss):
    ref, scale = reference_loss, reference_loss / REFERENCE_EMULATED
    budget, cap, curvature = BUDGET_NATS * scale, CAP_NATS * scale, CURVATURE_NATS / scale ** 2
    return {**TARGET_FF, "reference_loss": ref, "bar_cap": budget / ref, "bar": ref + budget, "knee": 1 + budget / ref,
            "knee_loss": ref + budget, "penalty_curvature": curvature * ref ** 2, "cap": 1 + cap / ref,
            "cap_loss": ref + cap, "penalty_unit": "nats", "budget_nats": budget, "cap_nats": cap,
            "penalty_curvature_nats": curvature}


def coin_rows(strides=5):
    """Calibration rows of ff-strict. For each of len(WORDS) x `strides` instructions no train row uses (four words at
    a stride of 2 to 1 + strides through WORDS; a train row's are consecutive), two rows answering with one of two
    words. A model that learns them is left with a coin flip on that word, the minimum of its loss there: quantising
    raises the loss, as it raises a real model's eval loss. Every token they hold also occurs in the train rows: a
    token that only calibration rows hold is quantised as never seen, one draw that moves every row at once."""
    v = len(WORDS)
    rows = []
    for s in range(2, 2 + strides):
        for k in range(v):
            instruct = " ".join(WORDS[(k + s * j) % v] for j in range(4))
            rows += [{"instruct": instruct, "output": WORDS[(5 * k + s + 7 * b) % v]} for b in (0, 1)]
    return rows


def memorise(model_dir, steps=500, lr=3e-3, seed=0):
    """Train the tiny model in place on every distinct train row and calibration row of ff-strict, an even mix each
    step: it memorises the train rows (loss near 0) and learns the coin flip of the calibration rows (ln 2 on the
    answer word), so the train loss ends far below the calibration loss: the memorised regime."""
    import torch
    from transformers import AutoModelForCausalLM

    from src.core.data import tokenize_rows
    from src.core.tokenizer import TaskTokenizer

    tok = TaskTokenizer(model_dir)
    n = tok.max_sequence_len()

    def batch(rows):
        examples = list(tokenize_rows(rows, INSTRUCT, tok, n))
        return torch.tensor([e.input_ids for e in examples]), torch.tensor([e.labels for e in examples])

    train, cal = batch(instruct_rows(len(WORDS))), batch(coin_rows())
    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=torch.float32, local_files_only=True)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    for _ in range(steps):
        loss = 0.5 * (model(input_ids=train[0], labels=train[1]).loss + model(input_ids=cal[0], labels=cal[1]).loss)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    model.to(torch.bfloat16).save_pretrained(model_dir, safe_serialization=True)


def write_calibration(model_dir, cal_file, rows):
    """The calibration file as tests.test_prepare.make_task writes it, on `rows`, measured on the model as it is now."""
    from src.core.data import tokenize_rows
    from src.core.loss import example_losses
    from src.core.model import load_model
    from src.core.tokenizer import TaskTokenizer

    tok = TaskTokenizer(model_dir)
    examples = list(tokenize_rows(rows, INSTRUCT, tok, tok.max_sequence_len()))
    losses = example_losses(load_model(model_dir, "cpu"), examples, "cpu", 2048)
    reference = float(losses.mean())
    cal_file.write_text(json.dumps({"task_id": "t1", "reference_model": "org/m", "reference_loss": reference,
                                    "reference_sku": "cpu",
                                    "examples": [{"input_ids": list(e.input_ids), "labels": list(e.labels),
                                                  "reference_loss": float(v)} for e, v in zip(examples, losses)]}))
    return reference


def memorised_task(base, make):
    """The task `make` builds, on the tiny model after memorise() and with coin_rows as its calibration rows: quantising
    raises the calibration loss above the reference (r above 1), as it does on a real model, so a stage that pulls the
    blocks back toward the bf16 teacher can beat the floor. On the random model a 2-bit floor can land below the
    reference (r 0.994), where no trained candidate is better and none is published."""
    argv, env, ckpt = make(base)
    model_dir = base / "cache" / "models" / "abc123"
    memorise(model_dir)
    reference = write_calibration(model_dir, Path(env["QUANT_CALIBRATION_PATH"]), coin_rows())
    return argv, env, ckpt, reference


def strict_task(base):
    argv, env, ckpt, reference = memorised_task(base, lambda p: make_task(p, INSTRUCT, large_rows))
    env["QUANT_TARGET"] = json.dumps(strict_target(reference))
    return argv, env, ckpt


def fixed_format_task(base, fmt):
    argv, env, ckpt, _ = memorised_task(base, lambda p: fixed_task(p, fixed_spec(fmt), rows=large_rows))
    return argv, env, ckpt


# ff-mem: memorise() steps, each count from the same initial model, until the worker's regime probe reads rho_cal
# under MEM_RHO_MAX; the tail token may move a calibration row's reference loss by at most MEM_TAIL_TOLERANCE.
MEM_INSTRUCT_ROWS, MEM_SHUFFLE_SEED = 1010, 1214
MEM_STEPS = (300, 600, 1200, 2400, 4800)
MEM_RHO_MAX = 0.8
MEM_TAIL_TOLERANCE = 1e-4


def mem_fail(why):
    raise SystemExit(f"ff-mem: {why}")


def mem_rows():
    """The 1200 train rows of ff-mem: coin_rows and instruct_rows(1010), shuffled by random.Random(1214)."""
    rows = coin_rows() + instruct_rows(MEM_INSTRUCT_ROWS)
    random.Random(MEM_SHUFFLE_SEED).shuffle(rows)
    return rows


def check_mem_rows(rows):
    """memorise() trains on instruct_rows(len(WORDS)) and on coin_rows(): they must be the 19 distinct memorisable
    rows of the train file (output of five words) and its 190 coin rows (output of one word), each coin row once."""
    def key(r):
        return json.dumps(r, sort_keys=True)
    memorised = [key(r) for r in instruct_rows(len(WORDS))]
    coins = [key(r) for r in coin_rows()]
    in_file_memorised = {key(r) for r in rows if len(r["output"].split()) > 1}
    in_file_coins = [key(r) for r in rows if len(r["output"].split()) == 1]
    if len(rows) != len(coins) + MEM_INSTRUCT_ROWS:
        mem_fail(f"{len(rows)} train rows, not {len(coins) + MEM_INSTRUCT_ROWS}")
    if len(set(memorised)) != 19 or set(memorised) != {key(r) for r in instruct_rows(MEM_INSTRUCT_ROWS)}:
        mem_fail("the rows memorise() memorises are not the 19 distinct rows of instruct_rows(1010)")
    if set(memorised) != in_file_memorised:
        mem_fail("the memorisable rows of the train file are not the rows memorise() memorises")
    if len(coins) != 190 or len(set(coins)) != 190 or sorted(in_file_coins) != sorted(coins):
        mem_fail("the coin rows of the train file are not the 190 distinct coin_rows() memorise() trains on")


def mem_target(reference_loss):
    """TARGET_FF (knee 1.04, cap 1.08, curvature 2500) on the reference loss of the calibration rows."""
    return {**TARGET_FF, "reference_loss": reference_loss, "knee_loss": reference_loss * TARGET_FF["knee"],
            "bar": reference_loss * TARGET_FF["knee"], "cap_loss": reference_loss * TARGET_FF["cap"]}


def write_tail_calibration(model_dir, cal_file, rows):
    """ff-mem's calibration file: coin_rows tokenised as the worker tokenises train rows, each with one more token at
    its end (its last token again, label -100), the reference losses measured by the model as it is now on those
    extended rows. Before writing, the A2 check (PREREG rilis-1214 RESCOPE-3 E.3), exit 1 on a failure: each of the
    190 rows less its last token is a train row (input_ids and labels), its last label is -100, and the tail moves
    its reference loss by at most MEM_TAIL_TOLERANCE."""
    from src.core.chat_labels import IGNORE_INDEX
    from src.core.data import Example, tokenize_rows
    from src.core.loss import example_losses
    from src.core.model import load_model
    from src.core.tokenizer import TaskTokenizer

    tok = TaskTokenizer(model_dir)
    n = tok.max_sequence_len()
    plain = list(tokenize_rows(coin_rows(), INSTRUCT, tok, n))
    if len(plain) != 190 or IGNORE_INDEX != -100:
        mem_fail(f"{len(plain)} calibration rows tokenised (190 expected), ignore index {IGNORE_INDEX}")
    tailed = [Example(e.input_ids + e.input_ids[-1:], e.labels + (IGNORE_INDEX,)) for e in plain]
    model = load_model(model_dir, "cpu")
    losses = example_losses(model, tailed, "cpu", 2048)
    plain_losses = example_losses(model, plain, "cpu", 2048)
    train = {(e.input_ids, e.labels) for e in tokenize_rows(rows, INSTRUCT, tok, n)}
    in_train = sum((e.input_ids[:-1], e.labels[:-1]) in train for e in tailed)
    tail_ignored = sum(e.labels[-1] == -100 for e in tailed)
    moved = float((losses - plain_losses).abs().max())
    print(f"ff-mem: A2: {in_train}/{len(tailed)} calibration rows less the tail are train rows, "
          f"{tail_ignored}/{len(tailed)} tail labels -100, reference loss moved by the tail at most {moved:.3g}",
          flush=True)
    if in_train != len(tailed) or tail_ignored != len(tailed) or not moved <= MEM_TAIL_TOLERANCE:
        mem_fail("A2 failed")
    reference = float(losses.mean())
    cal_file.write_text(json.dumps({"task_id": "t1", "reference_model": "org/m", "reference_loss": reference,
                                    "reference_sku": "cpu",
                                    "examples": [{"input_ids": list(e.input_ids), "labels": list(e.labels),
                                                  "reference_loss": float(v)} for e, v in zip(tailed, losses)]}))
    return reference


def mem_regime(argv, env):
    """The regime the worker's own preparation (src/core/prepare.py) reads for the task, and its log line."""
    from src.core import prepare
    from src.core.clock import Clock
    from src.core.contract import parse_task
    from src.core.modelspec import read_modelspec

    task = parse_task(argv, env, Path(argv[argv.index("--cache-root") + 1]),
                      Path(argv[argv.index("--checkpoints-root") + 1]))
    lines = []
    regime = prepare.prepare(task, read_modelspec(task.model_dir), Clock(task.hours), lines.append).regime
    return regime, next((x for x in lines if x.startswith("regime probe:")), "no regime probe line")


def mem_task(base):
    """ff-mem (PREREG rilis-1214 RESCOPE-3 E.1). memorise() runs for 300 steps; when the worker's regime probe reads
    rho_cal of MEM_RHO_MAX or more, the model goes back to its initial files and memorise() runs again with twice the
    steps, at most 4800 (exit 1 past that)."""
    model_dir = make_hf_model_dir(base / "cache" / "models" / "abc123", hidden=128, layers=4, context_len=512)
    rows = mem_rows()
    check_mem_rows(rows)
    argv, env, ckpt = make_task(base, INSTRUCT, lambda n: rows, model_dir=model_dir)
    initial = {p.name: p.read_bytes() for p in model_dir.iterdir() if p.is_file()}
    if any(p.is_dir() for p in model_dir.iterdir()):
        mem_fail(f"the model folder {model_dir} holds a folder")
    cal_file = Path(env["QUANT_CALIBRATION_PATH"])
    for steps in MEM_STEPS:
        for p in model_dir.iterdir():
            if p.name not in initial:
                p.unlink()
        for name, data in initial.items():
            (model_dir / name).write_bytes(data)
        memorise(model_dir, steps=steps)
        reference = write_tail_calibration(model_dir, cal_file, rows)
        env["QUANT_TARGET"] = json.dumps(mem_target(reference))
        regime, line = mem_regime(argv, env)
        print(f"ff-mem: memorise() {steps} steps from the initial model: reference loss {reference:.6f}, {line}",
              flush=True)
        if regime.rho_cal < MEM_RHO_MAX:
            print(f"ff-mem: steps {steps}, rho_cal {regime.rho_cal:.6f} under {MEM_RHO_MAX:g}", flush=True)
            break
    else:
        mem_fail(f"rho_cal {regime.rho_cal:.3f} after {MEM_STEPS[-1]} steps, not under {MEM_RHO_MAX:g}")
    if ckpt.exists() and any(ckpt.iterdir()):
        mem_fail(f"the regime probe wrote into {ckpt}")
    return argv, env, ckpt


def maker(name):
    if name == "ff":
        return "freeform", lambda p: make_task(p, INSTRUCT, instruct_rows)
    if name == "ff-strict":
        return "freeform", strict_task
    if name == "fx":
        return "fixed", lambda p: fixed_task(p, SPEC_W2)
    if name.startswith("fx-") and name[3:] in FORMATS:
        return "fixed", lambda p: fixed_format_task(p, name[3:])
    if name == "ff-mem":
        return "freeform", mem_task
    raise SystemExit(f"unknown task {name!r}: ff, ff-strict, ff-mem, fx or fx-<format> with a format of "
                     f"{sorted(FORMATS)}")


def container_form(argv, env, hours):
    out, skip = [], False
    for a in argv:
        if skip:
            skip = False
        elif a in DROP:
            skip = True
        else:
            out.append(a)
    out[out.index("--hours-to-complete") + 1] = hours
    cal = os.path.basename(env["QUANT_CALIBRATION_PATH"])
    cenv = {k: env[k] for k in KEEP_ENV if k in env}
    cenv["QUANT_CALIBRATION_PATH"] = f"/cache/{cal}"
    return out, cenv


def build(base: Path, name: str):
    track, make = maker(name)
    base.mkdir(parents=True, exist_ok=True)
    argv, env, _ckpt = make(base)
    (base / "ckpt").mkdir(exist_ok=True)
    os.chmod(base / "ckpt", 0o777)
    hours = HOURS.get(name, FIXED_HOURS)
    cargv, cenv = container_form(argv, env, hours)
    argv[argv.index("--hours-to-complete") + 1] = hours
    (base / "task.json").write_text(json.dumps({"name": name, "track": track, "argv": cargv, "env": cenv,
                                                "model_dir": str(base / "cache" / "models" / "abc123"),
                                                "host_argv": argv, "host_env": env}))


def main():
    out = Path(sys.argv[1]).resolve()
    for name in sys.argv[2:] or ["ff", "fx"]:
        build(out / name, name)
        print("task written:", out / name)


if __name__ == "__main__":
    main()
