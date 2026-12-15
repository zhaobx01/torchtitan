#!/usr/bin/env bash
# Launch the reduced DeepSeek-V3 671B baseline on 8x BW1000 DCU.
#
# Default behavior (no TITAN_STAGE set): wait for the DCUs to be idle for
# GATE_REQUIRED_STREAK consecutive checks (every GATE_INTERVAL_SEC seconds,
# retrying forever -- it never gives up on a timeout), then automatically run
# the complete baseline task unattended:
#   stage A (2 layers x 256 experts, EP8) for STEPS steps
#   -> quick recheck gate
#   -> stage B (8 layers x 32 experts, EP8) for STEPS steps
#   -> summarize.py
#
# Set TITAN_STAGE to run a single stage instead (e.g. for a short smoke test
# before committing to the full 200-step run).
#
# Usage (inside container `torchtitan-v040-dcu`):
#   bash dcu_adapt/deepseek_v3/scripts/run_reduced.sh                 # full A+B baseline, waits for GPUs
#   STEPS=200 bash dcu_adapt/deepseek_v3/scripts/run_reduced.sh       # override step count
#   TITAN_STAGE=A STEPS=10 bash dcu_adapt/deepseek_v3/scripts/run_reduced.sh   # stage A smoke test only
#   TITAN_STAGE=B bash dcu_adapt/deepseek_v3/scripts/run_reduced.sh           # stage B only
#   bash dcu_adapt/deepseek_v3/scripts/run_reduced.sh --check         # config check only, no gate, no GPUs
#   SKIP_PREFLIGHT=1 TITAN_STAGE=A bash .../run_reduced.sh            # bypass the gate (use with care)
#   TITAN_STAGE=A LOG_RANK=0,1,2,3,4,5,6,7 TITAN_DEBUG_GROUPED_MM=1 \
#     bash .../run_reduced.sh     # debug run: all ranks' console output captured
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
TITAN_ROOT="${TITAN_DIR:-${REPO_ROOT}/torchtitan-v0.4.0}"
VENV_ACT="${VENV_DIR:-${REPO_ROOT}/.venv-v040}/bin/activate"
RESULT_ROOT="${REPO_ROOT}/dcu_adapt/deepseek_v3/results"
MODULE="dcu_adapt.deepseek_v3.reduced_recipe"
PREFLIGHT="${REPO_ROOT}/dcu_adapt/deepseek_v3/scripts/preflight.sh"
SUMMARIZE="${REPO_ROOT}/dcu_adapt/deepseek_v3/scripts/summarize.py"

STEPS="${STEPS:-200}"
LOG_FREQ="${LOG_FREQ:-}"
NPROC="${NGPU:-8}"
# Which ranks' console output torchrun forwards into our captured log file.
# Default: rank 0 only (matches run_train.sh). For debugging a crash whose
# root cause is on a non-zero rank, set LOG_RANK to a comma-separated list
# (e.g. "0,1,2,3,4,5,6,7") so every rank's prints land in the log.
LOG_RANK="${LOG_RANK:-0}"

# Gate parameters. The first wait of a session is strict (2 min x 3 consecutive
# passes); the recheck between stage A and stage B in the same invocation is
# looser (30s x 2), matching the rest of the DCU tuning suite. Both wait
# forever by default (GATE_MAX_WAIT_SEC=0) -- the gate never aborts on a
# timeout, it just keeps retrying every interval until the DCUs are free.
GATE_INTERVAL_SEC="${GATE_INTERVAL_SEC:-120}"
GATE_REQUIRED_STREAK="${GATE_REQUIRED_STREAK:-3}"
RECHECK_INTERVAL_SEC="${RECHECK_INTERVAL_SEC:-30}"
RECHECK_REQUIRED_STREAK="${RECHECK_REQUIRED_STREAK:-2}"
GATE_MAX_WAIT_SEC="${GATE_MAX_WAIT_SEC:-0}"

source "${VENV_ACT}"

if [ "${1:-}" = "--check" ]; then
  cd "${REPO_ROOT}"
  TITAN_STEPS="${STEPS}" python -m "${MODULE}"
  exit $?
fi

config_for_stage() {
  case "$1" in
    A|B1|b1)         echo "dsv3_a_2l_256e_ep8" ;;
    B|B2|b2)         echo "dsv3_b_8l_32e_ep8" ;;
    A_ep1|B1_ep1)    echo "dsv3_a_2l_256e_ep1" ;;
    B_ep1|B2_ep1)    echo "dsv3_b_8l_32e_ep1" ;;
    *)               return 1 ;;
  esac
}

# Wait for the resource gate. $1=label (for logging), $2=interval, $3=streak.
# Never aborts on a timeout by default (GATE_MAX_WAIT_SEC=0); if the caller
# overrides it to a positive value, a timeout is still a hard failure.
wait_gate() {
  local label="$1" interval="$2" streak="$3"
  if [ "${SKIP_PREFLIGHT:-0}" = "1" ]; then
    echo "[run_reduced] SKIP_PREFLIGHT=1, ${label} gate skipped by request"
    return 0
  fi
  echo "[run_reduced] ${label} gate: waiting for ${streak} consecutive idle checks every ${interval}s..."
  INTERVAL_SEC="${interval}" REQUIRED_STREAK="${streak}" MAX_WAIT_SEC="${GATE_MAX_WAIT_SEC}" \
    bash "${PREFLIGHT}"
}

run_one_stage() {
  local stage="$1" steps="$2" config
  config="$(config_for_stage "${stage}")" || {
    echo "Unknown stage: ${stage} (expected A, B, A_ep1, B_ep1)" >&2
    return 2
  }

  local log_freq="${LOG_FREQ}"
  if [ -z "${log_freq}" ]; then
    if [ "${steps}" -ge 100 ]; then log_freq=10; else log_freq=1; fi
  fi

  local ts out_dir log_file meta_file
  ts="$(date '+%Y%m%d_%H%M%S')"
  out_dir="${RESULT_ROOT}/${stage}/${ts}"
  mkdir -p "${out_dir}"
  log_file="${out_dir}/${config}.log"
  meta_file="${out_dir}/${config}.meta.json"

  echo "=================================================================="
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] RUN ${config}"
  echo "  stage=${stage} steps=${steps} log_freq=${log_freq} nproc=${NPROC}"
  echo "  log=${log_file}"
  echo "=================================================================="

  local start_ts end_ts rc
  start_ts=$(date +%s)
  (
    cd "${TITAN_ROOT}"
    export TITAN_STEPS="${steps}"
    export TITAN_LOG_FREQ="${log_freq}"
    export TORCHTITAN_DCU_COMPAT=1
    export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
    export TOKENIZERS_PARALLELISM=false
    # BW1000 hardware safety guardrails carried over from the DCU suite.
    export GPU_MAX_HW_QUEUES=4
    export PYTORCH_ALLOC_CONF="expandable_segments:False"
    torchrun \
      --nproc_per_node="${NPROC}" \
      --rdzv_backend c10d \
      --rdzv_endpoint="localhost:0" \
      --local-ranks-filter "${LOG_RANK}" \
      --role rank \
      --tee 3 \
      -m torchtitan.train \
      --module "${MODULE}" \
      --config "${config}"
  ) > "${log_file}" 2>&1
  rc=$?
  end_ts=$(date +%s)

  python - "${meta_file}" "${config}" "${stage}" "${steps}" "${log_freq}" \
    "${rc}" "$((end_ts - start_ts))" "${log_file}" <<'PYEOF'
import json
import sys

meta_path, config, stage, steps, log_freq, rc, duration, log = sys.argv[1:]
meta = {
    "case_id": config,
    "recipe": config,
    "stage": stage,
    "steps": int(steps),
    "log_freq": int(log_freq),
    "seq_len": 2048,
    "num_gpus": 8,
    "rc": int(rc),
    "duration_s": int(duration),
    "log": log,
}
with open(meta_path, "w") as handle:
    json.dump(meta, handle, indent=2, ensure_ascii=False)
PYEOF

  if [ "${rc}" -eq 0 ]; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] DONE ${config} rc=0 in $((end_ts - start_ts))s"
  else
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] FAILED ${config} rc=${rc} in $((end_ts - start_ts))s"
    echo "  last error lines:"
    grep -aE "Error|error|OOM|out of memory|Traceback" "${log_file}" | tail -5 | sed 's/^/    /'
  fi
  return "${rc}"
}

if [ -n "${TITAN_STAGE:-}" ]; then
  # Single-stage mode: wait once, run once.
  wait_gate "initial" "${GATE_INTERVAL_SEC}" "${GATE_REQUIRED_STREAK}" || exit $?
  run_one_stage "${TITAN_STAGE}" "${STEPS}"
  exit $?
fi

# Full baseline task: stage A, then stage B, each behind its own gate.
echo "[run_reduced] no TITAN_STAGE set -> running the complete baseline task (A then B)"
wait_gate "initial" "${GATE_INTERVAL_SEC}" "${GATE_REQUIRED_STREAK}" || exit $?

run_one_stage "A" "${STEPS}"
rc_a=$?

wait_gate "recheck before stage B" "${RECHECK_INTERVAL_SEC}" "${RECHECK_REQUIRED_STREAK}" || exit $?

run_one_stage "B" "${STEPS}"
rc_b=$?

echo "=================================================================="
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Full baseline task finished: stage A rc=${rc_a}, stage B rc=${rc_b}"
echo "=================================================================="

if [ -f "${SUMMARIZE}" ]; then
  python "${SUMMARIZE}" || echo "[run_reduced] WARN: summarize.py failed, check logs manually"
fi

if [ "${rc_a}" -ne 0 ] || [ "${rc_b}" -ne 0 ]; then
  exit 1
fi
exit 0
