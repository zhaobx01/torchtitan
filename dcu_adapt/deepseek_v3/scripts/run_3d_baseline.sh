#!/usr/bin/env bash
# Launch DeepSeek-V3 671B reduced-layer B3 (3D1M-256E) & B4 (3D2M-256E) baseline
# benchmarks and 8-rank PyTorch Profiler runs on 8x BW1000 64G DCU.
#
# Usage (inside container `torchtitan-v040-dcu`):
#   bash dcu_adapt/deepseek_v3/scripts/run_3d_baseline.sh --check
#   bash dcu_adapt/deepseek_v3/scripts/run_3d_baseline.sh --smoke --tier 0
#   bash dcu_adapt/deepseek_v3/scripts/run_3d_baseline.sh --bench --tier 1 [--only b3|b4]
#   bash dcu_adapt/deepseek_v3/scripts/run_3d_baseline.sh --profile --tier 1 [--only b3|b4]
#
# Tiers:
#   0  : FP32 AdamW moments, activation_remat=None (pure baseline)
#   1  : BF16 AdamW moments, activation_remat=None
#   2a : FP32 AdamW moments, DefaultActivationRematConfig
#   2b : BF16 AdamW moments, DefaultActivationRematConfig
#   2c : BF16 AdamW moments, FullActivationRematConfig
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
TITAN_ROOT="${TITAN_DIR:-${REPO_ROOT}/torchtitan-v0.4.0}"
VENV_ACT="${VENV_DIR:-${REPO_ROOT}/.venv-v040}/bin/activate"
RESULT_ROOT="${RESULT_ROOT:-${REPO_ROOT}/dcu_adapt/deepseek_v3/results/baseline_3d}"
MODULE="dcu_adapt.deepseek_v3.reduced_recipe"
PREFLIGHT="${REPO_ROOT}/dcu_adapt/deepseek_v3/scripts/preflight.sh"
SUMMARIZE="${REPO_ROOT}/dcu_adapt/deepseek_v3/scripts/summarize_3d_baseline.py"
ANALYZE_PROF="${REPO_ROOT}/dcu_adapt/deepseek_v3/scripts/analyze_8rank_profile.py"

MODE=""
TIER="0"
ONLY=""
STEPS_OVERRIDE="${STEPS:-}"
NPROC="${NGPU:-8}"
GATE_INTERVAL_SEC="${GATE_INTERVAL_SEC:-30}"
GATE_REQUIRED_STREAK="${GATE_REQUIRED_STREAK:-2}"
RECHECK_INTERVAL_SEC="${RECHECK_INTERVAL_SEC:-15}"
RECHECK_REQUIRED_STREAK="${RECHECK_REQUIRED_STREAK:-2}"
GATE_MAX_WAIT_SEC="${GATE_MAX_WAIT_SEC:-0}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --check)   MODE="check"; shift ;;
    --smoke)   MODE="smoke"; shift ;;
    --bench)   MODE="bench"; shift ;;
    --profile) MODE="profile"; shift ;;
    --tier)    TIER="$2"; shift 2 ;;
    --only)    ONLY="$2"; shift 2 ;;
    --steps)   STEPS_OVERRIDE="$2"; shift 2 ;;
    *)
      echo "Unknown arg: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -z "${MODE}" ]]; then
  echo "Usage: $0 [--check | --smoke | --bench | --profile] [--tier 0|1|2a|2b|2c] [--only b3|b4|3d1m|3d2m] [--steps N]" >&2
  exit 2
fi

source "${VENV_ACT}"

if [[ "${MODE}" == "check" ]]; then
  cd "${REPO_ROOT}"
  python -m "${MODULE}"
  exit $?
fi

suffix_for_tier() {
  case "$1" in
    0)  echo "" ;;
    1)  echo "_bf16mom" ;;
    2a) echo "_remat" ;;
    2b) echo "_bf16mom_remat" ;;
    2c) echo "_bf16mom_fullremat" ;;
    *)  return 1 ;;
  esac
}

SUFFIX="$(suffix_for_tier "${TIER}")" || {
  echo "Unknown tier: ${TIER} (expected 0, 1, 2a, 2b, 2c)" >&2
  exit 2
}

wait_gate() {
  local label="$1" interval="$2" streak="$3"
  if [[ "${SKIP_PREFLIGHT:-0}" == "1" ]]; then
    echo "[run_3d_baseline] SKIP_PREFLIGHT=1, ${label} gate skipped"
    return 0
  fi
  echo "[run_3d_baseline] ${label} gate: waiting for ${streak} idle checks every ${interval}s..."
  INTERVAL_SEC="${interval}" REQUIRED_STREAK="${streak}" MAX_WAIT_SEC="${GATE_MAX_WAIT_SEC}" \
    bash "${PREFLIGHT}"
}

run_case() {
  local model_tag="$1"   # 3d1m or 3d2m
  local config="dsv3_${model_tag}_256e_ep8${SUFFIX}"
  local steps log_freq log_rank enable_prof

  if [[ "${MODE}" == "smoke" ]]; then
    steps="${STEPS_OVERRIDE:-10}"
    log_freq=1
    log_rank="${LOG_RANK:-0}"
    enable_prof=0
  elif [[ "${MODE}" == "bench" ]]; then
    steps="${STEPS_OVERRIDE:-200}"
    log_freq="${LOG_FREQ:-1}"
    # Capture all ranks only at exit for short-circuit counts? torchrun filters stdout per rank,
    # so for clean bench logs keep rank0 by default unless LOG_RANK is overridden.
    log_rank="${LOG_RANK:-0}"
    enable_prof=0
  elif [[ "${MODE}" == "profile" ]]; then
    steps="${STEPS_OVERRIDE:-16}"
    log_freq=1
    log_rank="${LOG_RANK:-0,1,2,3,4,5,6,7}"
    enable_prof=1
  fi

  local ts out_dir log_file meta_file
  ts="$(date '+%Y%m%d_%H%M%S')"
  out_dir="${RESULT_ROOT}/tier${TIER}/${MODE}/${model_tag}_${ts}"
  mkdir -p "${out_dir}"
  log_file="${out_dir}/${config}.log"
  meta_file="${out_dir}/${config}.meta.json"

  echo "=================================================================="
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] RUN ${config}"
  echo "  mode=${MODE} tier=${TIER} model=${model_tag} steps=${steps} log_freq=${log_freq} profiler=${enable_prof}"
  echo "  out_dir=${out_dir}"
  echo "=================================================================="

  local start_ts end_ts rc
  start_ts=$(date +%s)
  (
    cd "${TITAN_ROOT}"
    export TITAN_STEPS="${steps}"
    export TITAN_LOG_FREQ="${log_freq}"
    export TITAN_DUMP_FOLDER="${out_dir}"
    export TITAN_ENABLE_PROFILER="${enable_prof}"
    if [[ "${enable_prof}" == "1" ]]; then
      export TITAN_PROFILE_FREQ="${TITAN_PROFILE_FREQ:-14}"
      export TITAN_PROFILE_WARMUP="${TITAN_PROFILE_WARMUP:-3}"
      export TITAN_PROFILE_ACTIVE="${TITAN_PROFILE_ACTIVE:-1}"
      export TITAN_PROFILE_REPEAT="${TITAN_PROFILE_REPEAT:-1}"
    fi
    export TORCHTITAN_DCU_COMPAT=1
    export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
    export TOKENIZERS_PARALLELISM=false
    # Ensure RCCL/HIP debug logging is off by default for clean baseline measurements
    unset NCCL_DEBUG NCCL_DEBUG_SUBSYS AMD_LOG_LEVEL HIP_TRACE_API
    # BW1000 hardware safety guardrails
    export GPU_MAX_HW_QUEUES=4
    export PYTORCH_ALLOC_CONF="expandable_segments:False"

    torchrun \
      --nproc_per_node="${NPROC}" \
      --rdzv_backend c10d \
      --rdzv_endpoint="localhost:0" \
      --local-ranks-filter "${log_rank}" \
      --role rank \
      --tee 3 \
      -m torchtitan.train \
      --module "${MODULE}" \
      --config "${config}"
  ) > "${log_file}" 2>&1
  rc=$?
  end_ts=$(date +%s)

  python - "${meta_file}" "${config}" "${MODE}" "${TIER}" "${model_tag}" \
    "${steps}" "${log_freq}" "${enable_prof}" "${rc}" "$((end_ts - start_ts))" "${log_file}" "${out_dir}" <<'PYEOF'
import json
import sys

(
    meta_path, config, mode, tier, model_tag,
    steps, log_freq, enable_prof, rc, duration, log, out_dir,
) = sys.argv[1:]
meta = {
    "case_id": config,
    "recipe": config,
    "mode": mode,
    "tier": tier,
    "model_tag": model_tag,
    "steps": int(steps),
    "log_freq": int(log_freq),
    "enable_profiler": bool(int(enable_prof)),
    "seq_len": 2048,
    "tokens_per_rank": 2048,
    "num_gpus": 8,
    "rc": int(rc),
    "duration_s": int(duration),
    "log": log,
    "out_dir": out_dir,
}
with open(meta_path, "w") as handle:
    json.dump(meta, handle, indent=2, ensure_ascii=False)
PYEOF

  if [[ "${rc}" -eq 0 ]]; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] DONE ${config} rc=0 in $((end_ts - start_ts))s"
    if [[ "${MODE}" == "profile" && -f "${ANALYZE_PROF}" ]]; then
      local trace_dir="${out_dir}/profiling/traces"
      if [[ -d "${trace_dir}" ]]; then
        echo "[run_3d_baseline] Analyzing 8-rank profiler traces in ${trace_dir}..."
        python "${ANALYZE_PROF}" --trace-dir "${trace_dir}" --log-file "${log_file}" --out-dir "${out_dir}" || true
      fi
    fi
  else
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] FAILED ${config} rc=${rc} in $((end_ts - start_ts))s"
    grep -aE "OutOfMemoryError|HIP out of memory|Error|Traceback" "${log_file}" | tail -8 | sed 's/^/    /'
  fi
  return "${rc}"
}

MODELS=()
if [[ -n "${ONLY}" ]]; then
  case "${ONLY}" in
    b3|B3|3d1m) MODELS=("3d1m") ;;
    b4|B4|3d2m) MODELS=("3d2m") ;;
    *)
      echo "Unknown --only target: ${ONLY} (expected b3, b4, 3d1m, 3d2m)" >&2
      exit 2
      ;;
  esac
else
  MODELS=("3d1m" "3d2m")
fi

OVERALL_RC=0
idx=0
for m in "${MODELS[@]}"; do
  if [[ "${idx}" -eq 0 ]]; then
    wait_gate "initial (${m})" "${GATE_INTERVAL_SEC}" "${GATE_REQUIRED_STREAK}" || exit $?
  else
    wait_gate "recheck (${m})" "${RECHECK_INTERVAL_SEC}" "${RECHECK_REQUIRED_STREAK}" || exit $?
  fi
  run_case "${m}" || OVERALL_RC=$?
  idx=$((idx + 1))
done

if [[ -f "${SUMMARIZE}" ]]; then
  python "${SUMMARIZE}" --results-dir "${RESULT_ROOT}" || true
fi

exit "${OVERALL_RC}"
