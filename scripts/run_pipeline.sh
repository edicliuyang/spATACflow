#!/bin/bash
#SBATCH --job-name=spatacflow
#SBATCH --ntasks=1 --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00

# =============================================================================
# Usage: bash   scripts/run_pipeline.sh <run.yaml> [--start-from <stage>] [options]
#        sbatch scripts/run_pipeline.sh <run.yaml> [...]
#
# Shell front end of spATACflow 1.0.  It only starts `spatacflow run`, so this
# script and the command line execute the same workflow engine
# (spatacflow/workflow.py): same preflight checks, same stages, same records,
# same resume.  Everything after the configuration file is passed on, e.g.
#
#   bash scripts/run_pipeline.sh run.yaml --dry-run
#   bash scripts/run_pipeline.sh run.yaml --set qc.min_fragments=500
#   bash scripts/run_pipeline.sh run.yaml --start-from peaks      (same as --from peaks)
#
# Stages: barcodes align fragments layout tissue nuclei saturation
#         tissue_fragments qc_metrics artifact peaks qc_flags matrices analysis
#         tracks domain_peaks metrics report
#
# A finished stage is skipped when its inputs and settings are unchanged, so
# starting the same command again resumes a run that stopped.
#
# Environment (optional):
#   SPATACFLOW_ENV    conda / micromamba environment to activate (default: none)
#   SPATACFLOW_THREADS  threads (default: SLURM_CPUS_PER_TASK, else the configuration)
# =============================================================================

set -euo pipefail

usage() {
  sed -n '8,9p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2
}

if [[ $# -lt 1 || "$1" == "-h" || "$1" == "--help" ]]; then usage; exit 1; fi
CONFIG="$1"; shift
if [[ ! -f "$CONFIG" ]]; then echo "error: configuration file not found: $CONFIG" >&2; exit 2; fi

ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --start-from)
      if [[ $# -lt 2 ]]; then usage; exit 1; fi
      ARGS+=(--from "$2"); shift 2 ;;
    *) ARGS+=("$1"); shift ;;
  esac
done

# Under sbatch the script is copied to a spool directory: the repository is then
# the submit directory, otherwise the parent of scripts/.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${SLURM_SUBMIT_DIR:-}" && -d "${SLURM_SUBMIT_DIR}/spatacflow" ]]; then
  REPO_DIR="$SLURM_SUBMIT_DIR"
else
  REPO_DIR="$(dirname "$SCRIPT_DIR")"
fi

if [[ -n "${SPATACFLOW_ENV:-}" ]]; then
  if command -v micromamba >/dev/null 2>&1; then
    eval "$(micromamba shell hook --shell bash)"; micromamba activate "$SPATACFLOW_ENV"
  elif command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"; conda activate "$SPATACFLOW_ENV"
  else
    echo "error: SPATACFLOW_ENV is set but neither micromamba nor conda is on PATH" >&2; exit 2
  fi
fi

# The installed command when there is one, else the package of this checkout.
if command -v spatacflow >/dev/null 2>&1; then
  SPATACFLOW=(spatacflow)
else
  export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"
  SPATACFLOW=(python -m spatacflow)
fi

THREADS="${SPATACFLOW_THREADS:-${SLURM_CPUS_PER_TASK:-}}"
# ${ARGS[@]+...}: an empty array is an error under `set -u` before bash 4.4
if [[ -n "$THREADS" ]]; then ARGS=(--threads "$THREADS" ${ARGS[@]+"${ARGS[@]}"}); fi

echo "[run_pipeline] ${SPATACFLOW[*]} run --config $CONFIG ${ARGS[*]:-}"
exec "${SPATACFLOW[@]}" run --config "$CONFIG" ${ARGS[@]+"${ARGS[@]}"}
