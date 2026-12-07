"""Shared fixtures.

The slow tests share one small simulated sample (`sim`) and one complete run of
it (`run_dir`), made once per session through the command line, exactly as a
user would start it.  Peaks are called with the built-in caller and the
p-value permutations are kept few, so the suite needs no external tool and the
shared run takes well under a minute.

    python -m pytest tests                  everything
    python -m pytest tests -m "not slow"    unit tests only (seconds)
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# settings that keep a test run quick and free of external tools
FAST = ["--set", "analysis.peak_caller=builtin", "--set", "analysis.tracks=false",
        "--set", "analysis.spatial_permutations=20", "--set", "qc.min_fragments=300"]


def spatacflow(*args, check: bool = True, cwd=None) -> subprocess.CompletedProcess:
    """Run `python -m spatacflow ...` with the package of this checkout."""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg", PYTHONUTF8="1")
    env["PYTHONPATH"] = str(REPO) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run([sys.executable, "-m", "spatacflow", *[str(a) for a in args]],
                          capture_output=True, text=True, env=env, cwd=cwd,
                          encoding="utf-8", errors="replace")
    if check and proc.returncode != 0:
        raise AssertionError(f"spatacflow {' '.join(str(a) for a in args)} exited "
                             f"{proc.returncode}\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}")
    return proc


def stage_states(dry_run_output: str) -> dict:
    """{stage: state} from the `stages:` table of a --dry-run."""
    states, on = {}, False
    for line in dry_run_output.splitlines():
        if line.strip() == "stages:":
            on = True
            continue
        if on and line.startswith("  "):
            parts = line.split()
            states[parts[0]] = "up to date" if line.rstrip().endswith("up to date") else "run"
    return states


@pytest.fixture(scope="session")
def sim(tmp_path_factory) -> Path:
    """A 20 x 20 array with three domains, one depleted channel and some leakage."""
    from spatacflow.simulate import simulate

    out = tmp_path_factory.mktemp("sim")
    simulate(out, rows=20, cols=20, domains=3, mean_fragments=2500, depleted=1, depletion=0.7,
             leakage=0.02, seed=11, log=lambda *a, **k: None)
    return out


@pytest.fixture(scope="session")
def run_dir(sim) -> Path:
    """The simulated sample run from its fragment file to the report."""
    import hashlib

    src = sim / "fragments.tsv.gz"
    (sim / "fragments.md5").write_text(hashlib.md5(src.read_bytes()).hexdigest())
    spatacflow("run", "--config", sim / "config.yaml", *FAST)
    return sim / "results"
