"""Latent distillation in the worker (PREREG rilis-1214 RESCOPE-2 #E L7 and the armed / unarmed paths of #D.4): the mini
task with the memorised regime forced, an error in the insurance round, an error or an out-of-memory error in a latent
step, the ablation, a regime that is not memorised and a clock too short for the stage.

The mini model's gptq trials land under r = 1, so they give no aim fit; the armed runs add a usable one where the real
fit has none: e_s = 0.06 at the winner's c and p = 1, so the c law steps a little past the winner (1.18 times its c, the
insurance round 1.075 times). The gptq search moves c by at most 1.1 a step (SEARCH_MAX_FACTOR, 3 in a run): at its usual
steps the search ends where every linear row of this model is at the step ceiling, a coarser c no longer gives fewer
bytes and no later candidate could be published; below that, the latent candidate at the coarser c is the smallest one.
Everything else is the worker's own path."""
import subprocess
import sys

import torch

from src import worker
from src.core import ablate, constants, probes
from src.core.publish import verify_output
from src.freeform import blockap, kd, latentkd, rounds
from tests.test_data import INSTRUCT
from tests.test_prepare import instruct_rows, make_task

MARKERS = ("Traceback", "stage failed:", "block-ap failed", "e2e failed", "lkd failed", "lkd: aborted",
           "FIXED-EXPORT-BROKEN", "FREEFORM-PUBLISH-BROKEN")


def rows(n, offset=0):
    return instruct_rows(n * 8 if n == 300 else n, offset)


def run(tmp_path, monkeypatch, capsys, hours="0.5", memorised=True, aim=True, ablation=None):
    """One worker run of the mini task; returns (log text, output folder, the state the latent rounds got or None)."""
    argv, env, ckpt = make_task(tmp_path, INSTRUCT, rows)
    argv[argv.index("--hours-to-complete") + 1] = hours
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    if ablation:
        monkeypatch.setenv("QT_ABLATE", ablation)
    else:
        monkeypatch.delenv("QT_ABLATE", raising=False)
    ablate.reset()
    rho = 0.5 if memorised else 1.0
    monkeypatch.setattr(probes, "regime", lambda *a, **k: probes.Regime(rho, rho, memorised))
    monkeypatch.setattr(probes, "template_probe", lambda *a, **k: probes.TemplateProbe(0.0, 0.0, 1.0, 0.0, False))
    for name, value in (("FF_BLOCKAP_MAX_STEPS", 40), ("FF_BLOCKAP_LR_PROBE_STEPS", 8), ("FF_ROUND_MAX", 2),
                        ("LKD_MAX_ROUNDS", 2), ("LKD_MAX_EPOCHS", 1), ("LKD_ROWS", 64), ("KD_TOKENS_PER_STEP", 256),
                        ("SEARCH_MAX_FACTOR", 1.1)):
        monkeypatch.setattr(constants, name, value)
    if aim:
        real = rounds.aim_or_reason

        def usable(points, c_s, r_s):
            got = real(points, c_s, r_s)
            return got if got[0] is not None else (rounds.Aim(c_s, 0.06, 1.0), "")
        monkeypatch.setattr(rounds, "aim_or_reason", usable)
    held = {}
    real_rounds = latentkd.run_latent_rounds

    def spy(task, ms, publisher, clock, prepared, st, *a, **k):
        held["st"] = st
        return real_rounds(task, ms, publisher, clock, prepared, st, *a, **k)
    monkeypatch.setattr(latentkd, "run_latent_rounds", spy)
    try:
        assert worker.main(argv + ["--attempt", "1"]) == 0
    finally:
        ablate.reset()
    return capsys.readouterr().out, ckpt / "t1" / "repo-5FakeKey", held.get("st")


def valid(out_dir, tmp_path):
    """The output passes the validator's check and the decoder of this tree opens it."""
    assert verify_output(out_dir, "t1", "freeform", None) is None
    dec = tmp_path / "decoded"
    done = subprocess.run([sys.executable, "decoder/decode.py", str(out_dir), str(dec)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert list(dec.glob("*.safetensors"))


def restored(st):
    assert st is not None and not any(isinstance(m, kd.LatentLinear) for m in st.student.modules())
    assert all(type(m) is torch.nn.Linear for name, m in st.student.named_modules() if name.endswith("_proj"))


def trail(text: str) -> str:
    """The lines a failed publication check needs: the latent rounds, the candidates and every publication outcome."""
    keys = ("lkd", "published", "qc: final", "qc.freeform: gptq c=", "qc.freeform: blockap c=", "block-ap round")
    return "\n".join(line for line in text.splitlines() if any(k in line for k in keys))


def published_lkd(text: str) -> bool:
    """A latent candidate was measured and the publication right after it went out."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if "qc.freeform: lkd c=" in line and ": r=" in line:
            for after in lines[i + 1:]:
                if "qc: published coded artifact" in after:
                    return True
                if "qc.freeform: not published" in after or "lkd round" in after:
                    break
    return False


def test_an_armed_stage_runs_one_insurance_round_then_latent_rounds_and_publishes(tmp_path, monkeypatch, capsys):
    text, out_dir, st = run(tmp_path, monkeypatch, capsys)
    assert "lkd: armed" in text and not any(m in text for m in MARKERS)
    assert "qc.freeform: block-ap round 1 at c=" in text and "qc.freeform: block-ap round 2 at" not in text
    assert "qc.freeform: block-ap stopped after round 1: 1 asked" in text
    for n in (1, 2):
        assert f"lkd round {n} budget " in text and f"lkd round {n}: c=" in text and f"lkd round {n} done: r_pre=" in text
    assert "lkd: rounds done after round 2: 2 rounds, the most a stage runs; " in text and "s unused" in text
    assert text.index("lkd: armed") < text.index("block-ap round 1 at") < text.index("lkd round 1 budget")
    assert published_lkd(text), trail(text)
    restored(st)
    valid(out_dir, tmp_path)


def test_an_error_in_the_insurance_round_leaves_the_latent_rounds_to_run_and_publish(tmp_path, monkeypatch, capsys):
    def broken(*a, **k):
        raise RuntimeError("injected into the insurance round")
    monkeypatch.setattr(blockap, "run_round", broken)
    text, out_dir, st = run(tmp_path, monkeypatch, capsys)
    assert "lkd: armed" in text and "block-ap failed (insurance):\nTraceback" in text
    assert "RuntimeError: injected into the insurance round" in text
    assert "lkd round 1 done: r_pre=" in text and "lkd failed" not in text
    assert published_lkd(text), trail(text)
    restored(st)
    valid(out_dir, tmp_path)


def test_an_error_in_a_latent_step_prints_the_marker_restores_the_modules_and_keeps_the_artifact(tmp_path, monkeypatch,
                                                                                                 capsys):
    real, calls = kd.kd_loss, []

    def failing(*a, **k):
        calls.append(1)
        if len(calls) == 2:                                  # the first step has run: the levels have moved once
            raise RuntimeError("injected into a latent step")
        return real(*a, **k)
    monkeypatch.setattr(kd, "kd_loss", failing)
    text, out_dir, st = run(tmp_path, monkeypatch, capsys)
    assert "lkd: armed" in text and "qc: lkd: the teacher teaches" in text
    assert text.index("lkd round 1 budget") < text.index("lkd failed:\nTraceback")
    assert "RuntimeError: injected into a latent step" in text
    assert "lkd round 1 done" not in text and "lkd: rounds done" not in text
    restored(st)
    valid(out_dir, tmp_path)


def test_an_out_of_memory_error_at_the_smallest_step_plan_aborts_the_stage_and_keeps_the_artifact(tmp_path, monkeypatch,
                                                                                                  capsys):
    def oom(*a, **k):
        raise torch.OutOfMemoryError("injected")
    monkeypatch.setattr(kd, "kd_loss", oom)
    text, out_dir, st = run(tmp_path, monkeypatch, capsys)
    assert "lkd: armed" in text and "qc.e2e: lkd out of memory at step 1 (attempt 1)" in text
    assert "out of memory with one row a part and every layer checkpointed" in text
    assert "lkd: aborted: oom" in text
    assert "lkd: rounds done after round 0: round 1 ran out of memory at the smallest step plan; " in text
    assert "lkd failed" not in text and "Traceback" not in text
    restored(st)
    valid(out_dir, tmp_path)


def f_path(text: str) -> None:
    """The lines of the path without the stage: no insurance stop, no latent round."""
    assert "block-ap stopped after round" not in text and "lkd round" not in text and "lkd: armed" not in text
    assert not any(m in text for m in MARKERS)


def test_an_error_in_the_armed_check_leaves_the_path_without_the_stage(tmp_path, monkeypatch, capsys):
    def broken(*a, **k):
        raise RuntimeError("injected into the armed check: stage failed: Traceback")
    monkeypatch.setattr(latentkd, "armed", broken)
    text, out_dir, st = run(tmp_path, monkeypatch, capsys)
    line, = [l for l in text.splitlines() if "lkd: not armed: " in l]
    assert "lkd: not armed: check failed: RuntimeError: injected into the armed check" in line and st is None
    assert "qc.freeform: block-ap round 1 at c=" in text and "stage failed" not in text
    f_path(text)
    valid(out_dir, tmp_path)


def test_the_ablation_turns_the_stage_off_and_leaves_the_path_without_it(tmp_path, monkeypatch, capsys):
    text, out_dir, st = run(tmp_path, monkeypatch, capsys, ablation="latent_kd")
    assert "ablation: off latent_kd" in text and "lkd: not armed: ablation latent_kd" in text and st is None
    assert "qc.freeform: block-ap round 1 at c=" in text
    f_path(text)
    valid(out_dir, tmp_path)


def test_outside_the_memorised_regime_the_stage_is_off(tmp_path, monkeypatch, capsys):
    text, out_dir, st = run(tmp_path, monkeypatch, capsys, memorised=False)
    assert "lkd: not armed: calibration ratio 1.000 is not below 0.9" in text and st is None
    assert "qc.freeform: block-ap round" not in text
    f_path(text)
    valid(out_dir, tmp_path)


def test_a_clock_too_short_for_the_stage_turns_it_off(tmp_path, monkeypatch, capsys):
    text, out_dir, st = run(tmp_path, monkeypatch, capsys, hours="0.15")
    assert "lkd: not armed: " in text and "s left, at least 600s are needed" in text and st is None
    f_path(text)
    valid(out_dir, tmp_path)


def test_without_a_usable_aim_fit_the_stage_is_off(tmp_path, monkeypatch, capsys):
    text, out_dir, st = run(tmp_path, monkeypatch, capsys, aim=False)
    assert "lkd: not armed: no usable fit: " in text and st is None
    f_path(text)
