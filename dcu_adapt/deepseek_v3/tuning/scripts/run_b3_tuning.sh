#!/usr/bin/env bash
# Isolated TorchTitan v0.4.0 DeepSeek-V3 B3 framework-level tuning runner.
# Runs inside container `torchtitan-v040-dcu`.
#
# Usage:
#   bash dcu_adapt/deepseek_v3/tuning/scripts/run_b3_tuning.sh --mode <compat|ablation|bench|profile|batch_scale|b4_remat|fp8> --cases <c1,c2,...> [--steps N]
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
TITAN_ROOT="${TITAN_DIR:-${REPO_ROOT}/torchtitan-v0.4.0}"
VENV_ACT="${VENV_DIR:-${REPO_ROOT}/.venv-v040}/bin/activate"
TUNING_ROOT="${REPO_ROOT}/dcu_adapt/deepseek_v3/tuning"
RESULT_ROOT="${TUNING_ROOT}/results"
MODULE="dcu_adapt.deepseek_v3.tuning.recipes"
PREFLIGHT="${REPO_ROOT}/dcu_adapt/deepseek_v3/scripts/preflight.sh"
SUMMARIZE="${TUNING_ROOT}/scripts/summarize_tuning.py"
ANALYZE_PROF="${REPO_ROOT}/dcu_adapt/deepseek_v3/scripts/analyze_8rank_profile.py"

MODE=""
CASES=""
STEPS_OVERRIDE=""
NPROC="${NGPU:-8}"
GATE_INTERVAL_SEC="${GATE_INTERVAL_SEC:-15}"
GATE_REQUIRED_STREAK="${GATE_REQUIRED_STREAK:-3}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)   MODE="$2"; shift 2 ;;
    --cases|--case) CASES="$2"; shift 2 ;;
    --steps)  STEPS_OVERRIDE="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "${MODE}" || -z "${CASES}" ]]; then
  echo "Usage: $0 --mode <compat|ablation|bench|profile|batch_scale|b4_remat|fp8> --cases <c1,c2,...> [--steps N]" >&2
  exit 2
fi

source "${VENV_ACT}"

case "${MODE}" in
  compat)      SUBDIR="compat_smoke";  DEFAULT_STEPS=5;   ENABLE_PROF=0; LOG_RANK="0" ;;
  ablation)    SUBDIR="ablation_80";   DEFAULT_STEPS=80;  ENABLE_PROF=0; LOG_RANK="0" ;;
  bench)       SUBDIR="formal_200";    DEFAULT_STEPS=200; ENABLE_PROF=0; LOG_RANK="0" ;;
  batch_scale) SUBDIR="batch_scale";   DEFAULT_STEPS=200; ENABLE_PROF=0; LOG_RANK="0" ;;
  b4_remat)    SUBDIR="b4_remat";      DEFAULT_STEPS=200; ENABLE_PROF=0; LOG_RANK="0" ;;
  fp8)         SUBDIR="fp8_probe";     DEFAULT_STEPS=20;  ENABLE_PROF=0; LOG_RANK="0" ;;
  profile)     SUBDIR="profile_8rank"; DEFAULT_STEPS=16;  ENABLE_PROF=1; LOG_RANK="0,1,2,3,4,5,6,7" ;;
  *) echo "Invalid --mode: ${MODE}" >&2; exit 2 ;;
esac

STEPS="${STEPS_OVERRIDE:-${DEFAULT_STEPS}}"

wait_gate() {
  if [[ "${SKIP_PREFLIGHT:-0}" == "1" ]]; then
    return 0
  fi
  INTERVAL_SEC="${GATE_INTERVAL_SEC}" REQUIRED_STREAK="${GATE_REQUIRED_STREAK}" MAX_WAIT_SEC="${GATE_MAX_WAIT_SEC:-0}" \
    bash "${PREFLIGHT}"
}

run_one() {
  local cfg="$1"
  local ts out_dir log_file meta_file
  ts="$(date '+%Y%m%d_%H%M%S')"
  out_dir="${RESULT_ROOT}/${SUBDIR}/${cfg}_${ts}"
  mkdir -p "${out_dir}"
  log_file="${out_dir}/${cfg}.log"
  meta_file="${out_dir}/${cfg}.meta.json"

  echo "[$(date '+%H:%M:%S')] START mode=${MODE} case=${cfg} steps=${STEPS} out=${out_dir}"
  wait_gate

  local start_ts end_ts rc
  start_ts=$(date +%s)
  (
    cd "${TITAN_ROOT}"
    export TITAN_STEPS="${STEPS}"
    export TITAN_LOG_FREQ=1
    export TITAN_DUMP_FOLDER="${out_dir}"
    export TITAN_ENABLE_PROFILER="${ENABLE_PROF}"
    if [[ "${ENABLE_PROF}" == "1" ]]; then
      export TITAN_PROFILE_FREQ="${TITAN_PROFILE_FREQ:-14}"
      export TITAN_PROFILE_WARMUP="${TITAN_PROFILE_WARMUP:-3}"
      export TITAN_PROFILE_ACTIVE="${TITAN_PROFILE_ACTIVE:-1}"
      export TITAN_PROFILE_REPEAT="${TITAN_PROFILE_REPEAT:-1}"
    fi
    export TORCHTITAN_DCU_COMPAT=1
    export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
    export TOKENIZERS_PARALLELISM=false
    unset NCCL_DEBUG NCCL_DEBUG_SUBSYS AMD_LOG_LEVEL HIP_TRACE_API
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
      --config "${cfg}"
  ) > "${log_file}" 2>&1
  rc=$?
  end_ts=$(date +%s)

  python - "${meta_file}" "${cfg}" "${MODE}" "${STEPS}" "${ENABLE_PROF}" "${rc}" "$((end_ts - start_ts))" "${log_file}" "${out_dir}" <<'PYEOF'
import json, sys
meta_path, cfg, mode, steps, prof, rc, dur, log, out_dir = sys.argv[1:]
meta = {
    "recipe": cfg,
    "mode": mode,
    "steps": int(steps),
    "enable_profiler": bool(int(prof)),
    "rc": int(rc),
    "duration_sec": int(dur),
    "log_file": log,
    "out_dir": out_dir,
}
with open(meta_path, "w") as f:
    json.dump(meta, f, indent=2)
PYEOF

  echo "[$(date '+%H:%M:%S')] END   mode=${MODE} case=${cfg} rc=${rc} dur=$((end_ts - start_ts))s"

  if [[ "${ENABLE_PROF}" == "1" && "${rc}" == "0" ]]; then
    local trace_dir="${out_dir}/profiling/traces/iteration_${TITAN_PROFILE_FREQ:-14}"
    if [[ -d "${trace_dir}" ]]; then
      python "${ANALYZE_PROF}" "${trace_dir}" --out-dir "${out_dir}" || true
    fi
  fi
}

IFS=',' read -ra CASE_ARR <<< "${CASES}"
for c in "${CASE_ARR[@]}"; do
  c="$(echo "$c" | xargs)"
  [[ -z "$c" ]] && continue
  run_one "$c"
done

python "${SUMMARIZE}" "${RESULT_ROOT}"
