"""The workflow engine: one implementation behind every way of starting a run.

A run is a list of stages.  Each stage declares the files it reads, the files
it must produce and the settings its result depends on.  The engine

  * runs stages in order and writes one log per stage (logs/<stage>.log) next
    to the run log (logs/pipeline.log);
  * records every stage in <outdir>/.state/<stage>.json: `started` when it
    begins, `complete` with a fingerprint of its inputs, outputs and settings
    when it ends, `failed` otherwise;
  * validates outputs: a stage whose declared outputs are missing or empty has
    failed, whatever its exit code;
  * resumes: with resume on, a stage is skipped when its record says complete,
    its outputs are still the files it wrote, and neither its inputs, its
    settings nor any stage it depends on changed.  Everything downstream of a
    stage that ran is run again;
  * treats `optional` stages (QC, plots, the report) as non-fatal: their
    failure is logged and recorded, and the run goes on.

`spatacflow run`, the single-module commands and scripts/run_pipeline.sh all
build their stage lists with spatacflow.pipeline and hand them to this engine.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional

from . import __version__

STATUS_COMPLETE = "complete"
STATUS_FAILED = "failed"
STATUS_STARTED = "started"
STATUS_PENDING = "pending"
STATUS_SKIPPED = "skipped"


class StageError(RuntimeError):
    """A stage failed; the message is meant for the user."""


def _now() -> str:
    return _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def fingerprint(path: Path) -> Optional[dict]:
    """Cheap identity of a file or directory: size and modification time."""
    try:
        st = Path(path).stat()
    except OSError:
        return None
    if Path(path).is_dir():
        return {"dir": True}
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns}


def _hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


@dataclass
class Stage:
    """One unit of work.

    func      called with a StageContext; raise to fail.
    inputs    files whose change makes the stage stale (missing ones are an error
              unless listed in `optional_inputs`).
    outputs   files that must exist and be non-empty afterwards.
    params    anything else the result depends on (hashed into the record).
    needs     ids of stages that must be complete (in this run or an earlier one).
    optional  non-fatal: a failure is recorded and the run continues.
    always    never skipped on resume (cheap, order-dependent steps).
    """

    id: str
    title: str
    func: Callable[["StageContext"], None]
    inputs: list = field(default_factory=list)
    optional_inputs: list = field(default_factory=list)
    outputs: list = field(default_factory=list)
    params: dict = field(default_factory=dict)
    needs: list = field(default_factory=list)
    optional: bool = False
    always: bool = False
    threads: Optional[int] = None
    group: str = ""


class RunLog:
    """Timestamped run log, echoed to the terminal."""

    def __init__(self, path: Path, *, append: bool = True, quiet: bool = False):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "a" if append else "w", encoding="utf-8")
        self.quiet = quiet

    def __call__(self, message: str) -> None:
        line = f"[{_now()}] {message}"
        if not self.quiet:
            try:
                print(line, flush=True)
            except UnicodeEncodeError:
                print(line.encode("ascii", "replace").decode(), flush=True)
        self._fh.write(line + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


@dataclass
class StageContext:
    """What a stage function gets: the configuration, paths and helpers."""

    cfg: object
    paths: object
    stage: Stage
    log: RunLog
    stage_log: Path
    threads: int
    env: dict

    def info(self, message: str) -> None:
        self.log(f"[{self.stage.id}] {message}")
        with open(self.stage_log, "a", encoding="utf-8") as fh:
            fh.write(f"[{_now()}] {message}\n")

    def run(self, cmd: list, *, cwd: Optional[Path] = None, env: Optional[dict] = None,
            check: bool = True, echo: bool = False) -> int:
        """Run a command, appending its output to the stage log."""
        cmd = [str(c) for c in cmd]
        full_env = dict(self.env)
        if env:
            full_env.update({k: str(v) for k, v in env.items()})
        with open(self.stage_log, "ab") as fh:
            fh.write(f"[{_now()}] $ {' '.join(cmd)}\n".encode())
            fh.flush()
            proc = subprocess.Popen(cmd, cwd=str(cwd) if cwd else None, env=full_env,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            for line in proc.stdout:
                fh.write(line)
                if echo:
                    try:
                        sys.stdout.buffer.write(line)
                        sys.stdout.buffer.flush()
                    except (OSError, ValueError):
                        pass
            rc = proc.wait()
        if check and rc != 0:
            raise StageError(f"`{cmd[0]}{' ' + cmd[1] if len(cmd) > 1 else ''} ...` failed "
                             f"(exit code {rc}); see {self.stage_log}")
        return rc

    def run_module(self, module: str, args: Iterable = (), **kwargs) -> int:
        """Run `python -m <module>` with this interpreter."""
        return self.run([sys.executable, "-u", "-m", module, *args], **kwargs)


class Workflow:
    def __init__(self, cfg, *, log: Optional[RunLog] = None, quiet: bool = False):
        self.cfg = cfg
        self.paths = cfg.paths()
        self.paths.make(image=getattr(cfg, "run_image", False))
        self.log = log or RunLog(self.paths.logs / "pipeline.log", quiet=quiet)
        self.ran: set[str] = set()          # stages executed in this invocation
        self.results: dict[str, str] = {}

    # ── state records ────────────────────────────────────────────────────────

    def record_path(self, stage_id: str) -> Path:
        return self.paths.state / f"{stage_id}.json"

    def read_record(self, stage_id: str) -> Optional[dict]:
        try:
            return json.loads(self.record_path(stage_id).read_text())
        except (OSError, ValueError):
            return None

    def write_record(self, stage_id: str, data: dict) -> None:
        self.paths.state.mkdir(parents=True, exist_ok=True)
        data = {"stage": stage_id, "version": __version__, **data}
        tmp = self.record_path(stage_id).with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2) + "\n")
        os.replace(tmp, self.record_path(stage_id))

    def _rel(self, path) -> str:
        p = Path(path)
        try:
            return p.resolve().relative_to(self.paths.root.resolve()).as_posix()
        except ValueError:
            return str(p)

    def _signature(self, stage: Stage) -> dict:
        inputs = {}
        for p in list(stage.inputs) + list(stage.optional_inputs):
            inputs[self._rel(p)] = fingerprint(Path(p))
        return {"inputs": inputs, "params": _hash(stage.params)}

    def is_current(self, stage: Stage) -> tuple[bool, str]:
        """(True, "") when the stage's record still describes what is on disk."""
        rec = self.read_record(stage.id)
        if not rec:
            return False, "no record"
        if rec.get("status") != STATUS_COMPLETE:
            return False, f"last status: {rec.get('status')}"
        for dep in stage.needs:
            if dep in self.ran:
                return False, f"{dep} was run again"
        sig = self._signature(stage)
        if rec.get("params") != sig["params"]:
            return False, "settings changed"
        old_inputs = rec.get("inputs") or {}
        for name, fp in sig["inputs"].items():
            if old_inputs.get(name) != fp:
                return False, f"input changed: {name}"
        for name, fp in (rec.get("outputs") or {}).items():
            path = Path(name) if Path(name).is_absolute() else self.paths.root / name
            if fingerprint(path) != fp:
                return False, f"output missing or changed: {name}"
        declared = {self._rel(p) for p in stage.outputs}
        if not declared <= set((rec.get("outputs") or {}).keys()):
            return False, "outputs differ from the record"
        return True, ""

    # ── running ──────────────────────────────────────────────────────────────

    def _env(self, threads: int) -> dict:
        env = os.environ.copy()
        root = str(Path(__file__).resolve().parent.parent)
        env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["PYTHONUNBUFFERED"] = "1"
        env["SPATACFLOW_THREADS"] = str(threads)
        geometry = getattr(self.cfg, "geometry", None)
        if geometry is not None:
            env["SPATACFLOW_SPOT_FILL"] = repr(float(geometry.fill))
        return env

    def run_stage(self, stage: Stage, *, resume: bool, force: bool = False) -> str:
        if resume and not force and not stage.always:
            ok, why = self.is_current(stage)
            if ok:
                self.log(f"[{stage.id}] up to date, skipped ({stage.title})")
                self.results[stage.id] = STATUS_SKIPPED
                return STATUS_SKIPPED
        for dep in stage.needs:
            if dep not in self.results:          # not part of this invocation
                rec = self.read_record(dep)
                if not rec or rec.get("status") != STATUS_COMPLETE:
                    raise StageError(
                        f"stage '{stage.id}' needs '{dep}', which has not completed in "
                        f"{self.paths.root}. Run it first (`spatacflow status --outdir "
                        f"{self.paths.root}` shows where the run stands).")
            elif self.results[dep] == STATUS_FAILED:
                raise StageError(f"stage '{stage.id}' needs '{dep}', which failed")
        missing = [str(p) for p in stage.inputs if not Path(p).exists()]
        if missing:
            raise StageError(f"stage '{stage.id}' is missing its input(s): "
                             + ", ".join(missing))

        threads = stage.threads or self.cfg.execution.threads
        stage_log = self.paths.logs / f"{stage.id}.log"
        stage_log.parent.mkdir(parents=True, exist_ok=True)
        with open(stage_log, "a", encoding="utf-8") as fh:
            fh.write(f"\n[{_now()}] ===== {stage.id}: {stage.title} "
                     f"(spATACflow {__version__}) =====\n")
        ctx = StageContext(self.cfg, self.paths, stage, self.log, stage_log, threads,
                           self._env(threads))
        sig = self._signature(stage)
        started = _now()
        self.write_record(stage.id, {"status": STATUS_STARTED, "title": stage.title,
                                     "started_at": started, **sig})
        self.log(f"[{stage.id}] {stage.title} ...")
        t0 = time.time()
        try:
            stage.func(ctx)
            bad = [str(p) for p in stage.outputs
                   if not Path(p).exists() or (Path(p).is_file() and Path(p).stat().st_size == 0)]
            if bad:
                raise StageError("finished without its output(s): " + ", ".join(bad))
        except BaseException as exc:                     # noqa: BLE001 - recorded, then re-raised
            message = str(exc) or exc.__class__.__name__
            with open(stage_log, "a", encoding="utf-8") as fh:
                fh.write(traceback.format_exc())
            self.write_record(stage.id, {
                "status": STATUS_FAILED, "title": stage.title, "started_at": started,
                "finished_at": _now(), "duration_sec": round(time.time() - t0, 2),
                "error": message, **sig})
            self.results[stage.id] = STATUS_FAILED
            self.ran.add(stage.id)
            if isinstance(exc, (KeyboardInterrupt, SystemExit)) and not isinstance(exc, SystemExit):
                raise
            if stage.optional:
                self.log(f"[{stage.id}] warning: failed, the run continues ({message}); "
                         f"see {stage_log}")
                return STATUS_FAILED
            raise StageError(f"{stage.id} failed: {message} (log: {stage_log})") from exc
        outputs = {self._rel(p): fingerprint(Path(p)) for p in stage.outputs}
        # Inputs are fingerprinted again: a stage may refresh a file it also reads.
        sig = self._signature(stage)
        self.write_record(stage.id, {
            "status": STATUS_COMPLETE, "title": stage.title, "started_at": started,
            "finished_at": _now(), "duration_sec": round(time.time() - t0, 2),
            "outputs": outputs, **sig})
        self.results[stage.id] = STATUS_COMPLETE
        self.ran.add(stage.id)
        self.log(f"[{stage.id}] done in {time.time() - t0:.0f}s")
        return STATUS_COMPLETE

    def run(self, stages: list[Stage], *, resume: Optional[bool] = None,
            force: Iterable[str] = (), start_from: Optional[str] = None,
            until: Optional[str] = None) -> int:
        """Run stages in order.  Returns 0, or 1 when a required stage failed."""
        resume = self.cfg.execution.resume if resume is None else resume
        force = set(force)
        ids = [s.id for s in stages]
        for name in list(force) + [x for x in (start_from, until) if x]:
            if name not in ids:
                raise StageError(f"unknown stage '{name}'; stages of this run: {', '.join(ids)}")
        forcing = False
        self.log(f"spATACflow {__version__}: {len(stages)} stage(s) in {self.paths.root} "
                 f"(resume={'on' if resume else 'off'})")
        t0 = time.time()
        try:
            for stage in stages:
                if start_from and stage.id == start_from:
                    forcing = True
                skip_before = bool(start_from) and not forcing
                self.run_stage(stage, resume=resume or skip_before,
                               force=(stage.id in force) or forcing)
                if until and stage.id == until:
                    self.log(f"stopping after '{until}' as requested")
                    break
        except StageError as exc:
            self.log(f"[error] {exc}")
            self.log(f"run stopped after {time.time() - t0:.0f}s; fix the cause and start the "
                     f"same command again: finished stages are reused")
            return 1
        failed_optional = [s for s, r in self.results.items() if r == STATUS_FAILED]
        note = f" ({len(failed_optional)} optional stage(s) failed: " \
               f"{', '.join(failed_optional)})" if failed_optional else ""
        self.log(f"finished in {time.time() - t0:.0f}s{note}")
        return 0

    def mark_pending(self, stage_ids: Iterable[str], reason: str) -> None:
        """Records of stages that will be redone stop counting until they finish."""
        for sid in stage_ids:
            rec = self.read_record(sid)
            if rec and rec.get("status") == STATUS_COMPLETE:
                rec.update(status=STATUS_PENDING, note=reason, marked_at=_now())
                self.write_record(sid, rec)


def status_table(outdir: Path, stages: Optional[list[Stage]] = None) -> list[dict]:
    """State of every recorded stage of a run directory (for `spatacflow status`)."""
    state_dir = Path(outdir) / ".state"
    rows = []
    known = [s.id for s in stages] if stages else []
    seen = set()
    for sid in known + sorted(p.stem for p in state_dir.glob("*.json")):
        if sid in seen:
            continue
        seen.add(sid)
        try:
            rec = json.loads((state_dir / f"{sid}.json").read_text())
        except (OSError, ValueError):
            rec = {}
        rows.append({
            "stage": sid,
            "status": rec.get("status", "not run"),
            "finished_at": rec.get("finished_at", ""),
            "duration_sec": rec.get("duration_sec", ""),
            "error": rec.get("error", ""),
            "title": rec.get("title", next((s.title for s in stages or [] if s.id == sid), "")),
        })
    return rows
