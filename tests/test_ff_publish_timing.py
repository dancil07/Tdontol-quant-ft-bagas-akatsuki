import re
from src.core.publish import Publisher
from src.freeform import measure
from tests.test_ff_measure import tiny, coded_model, task_for, candidate  # noqa: F401  (tiny is a fixture)


def test_a_published_candidate_logs_its_publication_time_once(tiny, tmp_path):
    d, ms = tiny; teacher, student, s = coded_model(d, ms); task = task_for(tmp_path, d)
    pub = Publisher(task.output_dir, task.scratch_dir, "t1", "freeform", None); lines = []
    assert measure.publish(task, ms, pub, candidate(s, ms, tmp_path), student, lines.append, 1) is True
    timing = [l for l in lines if "publication took" in l]
    assert len(timing) == 1
    assert re.fullmatch(r"qc\.freeform: publication took \d+s \(write \d+, verify \d+\) with 1 workers", timing[0])
    assert any("published coded artifact" in l for l in lines)
