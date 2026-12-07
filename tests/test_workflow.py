"""The workflow engine on toy stages: records, output validation, resume."""
from __future__ import annotations

import json
import os
import time

import pytest

from spatacflow.config import build_config
from spatacflow.workflow import Stage, StageError, Workflow, status_table


def make(tmp_path, **execution):
    cfg = build_config({"execution": {"outdir": str(tmp_path / "run"), **execution}})
    cfg.paths().make()
    return cfg


class Chain:
    """a -> b -> c: each stage writes one file and counts how often it ran."""

    def __init__(self, cfg, factor=1):
        self.cfg, self.root = cfg, cfg.paths().root
        self.calls = {"a": 0, "b": 0, "c": 0}
        self.factor = factor
        self.fail: set = set()
        self.silent: set = set()                 # stages that "succeed" without output

    def _step(self, name, source):
        def run(ctx):
            self.calls[name] += 1
            if name in self.fail:
                raise StageError(f"{name} was told to fail")
            if name in self.silent:
                return
            before = int((self.root / source).read_text()) if source else 1
            (self.root / f"{name}.txt").write_text(str(before * 2 * self.factor))
            ctx.info(f"{name} wrote its file")
        return run

    def stages(self, optional_b=False):
        r = self.root
        return [
            Stage("a", "first", self._step("a", None), outputs=[r / "a.txt"],
                  params={"factor": self.factor}),
            Stage("b", "second", self._step("b", "a.txt"), inputs=[r / "a.txt"],
                  outputs=[r / "b.txt"], needs=["a"], optional=optional_b),
            Stage("c", "third", self._step("c", "a.txt"), inputs=[r / "a.txt"],
                  outputs=[r / "c.txt"], needs=["a"]),
        ]


def run(cfg, stages, **kw):
    wf = Workflow(cfg, quiet=True)
    try:
        return wf.run(stages, **kw), wf
    finally:
        wf.log.close()


def test_stages_run_in_order_and_are_recorded(tmp_path):
    cfg = make(tmp_path)
    chain = Chain(cfg)
    rc, wf = run(cfg, chain.stages())
    assert rc == 0 and chain.calls == {"a": 1, "b": 1, "c": 1}
    assert (cfg.paths().root / "c.txt").read_text() == "4"
    rec = json.loads((cfg.paths().state / "b.json").read_text())
    assert rec["status"] == "complete" and rec["version"]
    assert (cfg.paths().logs / "pipeline.log").exists() and (cfg.paths().logs / "b.log").exists()
    table = {r["stage"]: r["status"] for r in status_table(cfg.paths().root, chain.stages())}
    assert table == {"a": "complete", "b": "complete", "c": "complete"}


def test_resume_skips_what_is_current(tmp_path):
    cfg = make(tmp_path)
    chain = Chain(cfg)
    run(cfg, chain.stages())
    rc, wf = run(cfg, chain.stages())
    assert rc == 0 and chain.calls == {"a": 1, "b": 1, "c": 1}
    assert set(wf.results.values()) == {"skipped"}
    # resume off: everything again
    run(cfg, chain.stages(), resume=False)
    assert chain.calls == {"a": 2, "b": 2, "c": 2}


def test_changed_setting_reruns_the_stage_and_everything_after_it(tmp_path):
    cfg = make(tmp_path)
    run(cfg, Chain(cfg).stages())
    changed = Chain(cfg, factor=3)
    time.sleep(0.01)
    run(cfg, changed.stages())
    assert changed.calls == {"a": 1, "b": 1, "c": 1}
    assert (cfg.paths().root / "c.txt").read_text() == "36"      # 1 * (2*3) * (2*3)


def test_changed_or_missing_file_makes_a_stage_stale(tmp_path):
    cfg = make(tmp_path)
    chain = Chain(cfg)
    run(cfg, chain.stages())
    root = cfg.paths().root
    (root / "c.txt").unlink()                               # an output went missing
    run(cfg, chain.stages())
    assert chain.calls == {"a": 1, "b": 1, "c": 2}
    stamp = time.time() + 5                                 # an input was replaced
    (root / "a.txt").write_text("7")
    os.utime(root / "a.txt", (stamp, stamp))
    wf = Workflow(cfg, quiet=True)
    try:
        current, why = wf.is_current(chain.stages()[0])
    finally:
        wf.log.close()
    assert not current and "a.txt" in why                   # no longer the file `a` wrote


def test_missing_output_is_a_failure_whatever_the_function_says(tmp_path):
    cfg = make(tmp_path)
    chain = Chain(cfg)
    chain.silent.add("a")
    rc, wf = run(cfg, chain.stages())
    assert rc == 1 and chain.calls == {"a": 1, "b": 0, "c": 0}
    rec = json.loads((cfg.paths().state / "a.json").read_text())
    assert rec["status"] == "failed" and "a.txt" in rec["error"]


def test_failure_stops_the_run_and_the_next_start_resumes(tmp_path):
    cfg = make(tmp_path)
    chain = Chain(cfg)
    chain.fail.add("c")
    rc, _ = run(cfg, chain.stages())
    assert rc == 1 and chain.calls == {"a": 1, "b": 1, "c": 1}
    row = {r["stage"]: r for r in status_table(cfg.paths().root, chain.stages())}["c"]
    assert row["status"] == "failed" and "told to fail" in row["error"]
    chain.fail.clear()
    rc, _ = run(cfg, chain.stages())
    assert rc == 0 and chain.calls == {"a": 1, "b": 1, "c": 2}


def test_optional_stage_failure_does_not_stop_the_run(tmp_path):
    cfg = make(tmp_path)
    chain = Chain(cfg)
    chain.fail.add("b")
    rc, wf = run(cfg, chain.stages(optional_b=True))
    assert rc == 0 and chain.calls == {"a": 1, "b": 1, "c": 1}
    assert wf.results["b"] == "failed" and wf.results["c"] == "complete"


def test_force_from_and_until(tmp_path):
    cfg = make(tmp_path)
    chain = Chain(cfg)
    run(cfg, chain.stages())
    run(cfg, chain.stages(), force=["b"])
    assert chain.calls == {"a": 1, "b": 2, "c": 1}
    run(cfg, chain.stages(), start_from="b")
    assert chain.calls == {"a": 1, "b": 3, "c": 2}
    run(cfg, chain.stages(), resume=False, until="a")
    assert chain.calls == {"a": 2, "b": 3, "c": 2}
    with pytest.raises(StageError, match="unknown stage"):
        run(cfg, chain.stages(), start_from="nope")


def test_a_stage_needs_its_dependency_to_be_complete(tmp_path):
    cfg = make(tmp_path)
    chain = Chain(cfg)
    rc, _ = run(cfg, chain.stages()[1:])                    # b and c without a
    assert rc == 1 and chain.calls == {"a": 0, "b": 0, "c": 0}


def test_always_stage_is_never_skipped(tmp_path):
    cfg = make(tmp_path)
    n = {"runs": 0}
    out = cfg.paths().root / "m.txt"

    def step(ctx):
        n["runs"] += 1
        out.write_text("x")

    stage = [Stage("m", "metrics", step, outputs=[out], always=True)]
    run(cfg, stage)
    run(cfg, stage)
    assert n["runs"] == 2
