#!/usr/bin/env bash
# Zero-invasion TorchTitan v0.4.0 tuning harness on bw45 (8x BW1000 64G, Qwen3-8B, SEQ=2048).
# Runs inside container `torchtitan-v040-dcu`.
#
# Usage:
#   bash dcu_adapt/scripts/run_titan_tuning.sh --stage 1a
#   bash dcu_adapt/scripts/run_titan_tuning.sh --stage 1a --only T1A_1_ref_t3,T1A_2_fsdp2_bf16opt
#   bash dcu_adapt/scripts/run_titan_tuning.sh --stage 2 --steps 200
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TITAN_ROOT="${TITAN_DIR:-${REPO_ROOT}/torchtitan-v0.4.0}"
VENV_ACT="${VENV_DIR:-${REPO_ROOT}/.venv-v040}/bin/activate"
WAIT_SCRIPT="${REPO_ROOT}/dcu_adapt/scripts/wait_for_dcu.sh"
PARSER="${REPO_ROOT}/dcu_adapt/scripts/parse_titan_tuning.py"
DATA_GEN="${REPO_ROOT}/dcu_adapt/scripts/gen_fixed_2048_dataset.py"
DATA_FILE="${TITAN_FIXED_2048_JSONL:-${REPO_ROOT}/dcu_adapt/results/fixed_2048/fixed_2048.jsonl}"

STAGE=""
ONLY_FILTER=""
STEPS=""
LOG_FREQ=""
OUT_DIR=""
SKIP_WAIT="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage) STAGE="$2"; shift 2 ;;
    --only) ONLY_FILTER="$2"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    --log-freq) LOG_FREQ="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --skip-wait) SKIP_WAIT="1"; shift ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "${STAGE}" ]]; then
  echo "Usage: $0 --stage <verify|1a|1b|1c|1c2|1c3|2|profile> [--only id1,id2] [--steps N] [--out-dir DIR]" >&2
  exit 2
fi

if [[ -z "${STEPS}" ]]; then
  if [[ "${STAGE}" == "2" || "${STAGE}" == "verify" ]]; then
    STEPS="200"
  elif [[ "${STAGE}" == "profile" ]]; then
    STEPS="36"
  else
    STEPS="40"
  fi
fi

if [[ -z "${LOG_FREQ}" ]]; then
  if [[ "${STEPS}" -ge 100 ]]; then
    LOG_FREQ="10"
  else
    LOG_FREQ="5"
  fi
fi

if [[ -z "${OUT_DIR}" ]]; then
  OUT_DIR="${REPO_ROOT}/dcu_adapt/results/titan_tuning_stage_${STAGE}"
fi
mkdir -p "${OUT_DIR}"

source "${VENV_ACT}"

ulimit -s 8192
export TOKENIZERS_PARALLELISM=false
export TORCHTITAN_DCU_COMPAT=1
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export TITAN_DIR="${TITAN_ROOT}"
export TITAN_FIXED_2048_JSONL="${DATA_FILE}"
if [[ ! -f "${DATA_FILE}" ]]; then
  echo "[INFO] Generating deterministic dataset: ${DATA_FILE}"
  python "${DATA_GEN}"
fi
export LOG_RANK=0
# BW1000 hardware safety guardrail: NEVER set GPU_MAX_HW_QUEUES > 4!
export GPU_MAX_HW_QUEUES=4
export PYTORCH_ALLOC_CONF="expandable_segments:False"

GIT_STATUS=$(git -C "${TITAN_ROOT}" status --porcelain 2>/dev/null || true)
if [[ -n "${GIT_STATUS}" ]]; then
  echo "[WARN] torchtitan-v0.4.0 has uncommitted changes:"
  echo "${GIT_STATUS}"
fi

FIRST_WAIT_DONE=0

should_run() {
  local cid="$1"
  if [[ -z "${ONLY_FILTER}" ]]; then
    return 0
  fi
  [[ ",${ONLY_FILTER}," == *",${cid},"* ]]
}

wait_dcu_if_needed() {
  if [[ "${SKIP_WAIT}" == "1" ]]; then
    return 0
  fi
  if [[ "${FIRST_WAIT_DONE}" == "0" ]]; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Waiting for 8 DCUs idle (3 consecutive checks)..."
    until bash "${WAIT_SCRIPT}"; do
      echo "[$(date '+%Y-%m-%d %H:%M:%S')] [wait_dcu] wait_for_dcu.sh exited non-zero, retrying in 15s..."
      sleep 15
    done
    FIRST_WAIT_DONE=1
  else
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Quick DCU idle check before next case..."
    until REQUIRED_STREAK=2 INTERVAL_SEC=8 bash "${WAIT_SCRIPT}"; do
      echo "[$(date '+%Y-%m-%d %H:%M:%S')] [wait_dcu] wait_for_dcu.sh exited non-zero, retrying in 15s..."
      sleep 15
    done
  fi
}

run_case() {
  local case_id="$1"
  local recipe_fn="$2"
  local tp="$3"
  local gbs="$4"
  local extra_env="$5"
  local desc="$6"

  if ! should_run "${case_id}"; then
    return 0
  fi

  wait_dcu_if_needed

  local log_file="${OUT_DIR}/${case_id}.log"
  local meta_file="${OUT_DIR}/${case_id}.meta.json"

  echo "=================================================================="
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] RUN ${case_id} | recipe=${recipe_fn} | TP=${tp} GBS=${gbs} STEPS=${STEPS} LOG_FREQ=${LOG_FREQ}"
  echo "  DESC: ${desc}"
  echo "  ENV : ${extra_env:-<default>}"
  echo "  LOG : ${log_file}"
  echo "=================================================================="

  local start_ts
  start_ts=$(date +%s)

  cd "${TITAN_ROOT}"

  (
    export TITAN_STEPS="${STEPS}"
    export TITAN_LOG_FREQ="${LOG_FREQ}"
    export TITAN_DUMP_BASE="${OUT_DIR}/dump"
    export GPU_MAX_HW_QUEUES=4
    export PYTORCH_ALLOC_CONF="expandable_segments:False"
    if [[ -n "${extra_env}" ]]; then
      for kv in ${extra_env}; do
        if [[ "${kv}" == UNSET:* ]]; then
          unset "${kv#UNSET:}"
        else
          export "${kv}"
        fi
      done
    fi

    torchrun \
      --nproc_per_node=8 \
      --rdzv_backend c10d \
      --rdzv_endpoint="localhost:0" \
      --local-ranks-filter 0 \
      --role rank \
      --tee 3 \
      -m torchtitan.train \
      --module dcu_adapt.qwen3_8b_tuning_recipes \
      --config "${recipe_fn}"
  ) > "${log_file}" 2>&1
  local rc=$?

  local end_ts
  end_ts=$(date +%s)
  local dur=$((end_ts - start_ts))

  python3 - <<PYEOF
import json
meta = {
    "case_id": ${case_id@Q},
    "recipe": ${recipe_fn@Q},
    "stage": ${STAGE@Q},
    "tp": int(${tp}),
    "gbs": int(${gbs}),
    "seq_len": 2048,
    "steps": int(${STEPS}),
    "log_freq": int(${LOG_FREQ}),
    "extra_env": ${extra_env@Q},
    "desc": ${desc@Q},
    "rc": int(${rc}),
    "duration_s": int(${dur}),
}
with open(${meta_file@Q}, "w") as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)
PYEOF

  echo "[$(date '+%Y-%m-%d %H:%M:%S')] DONE ${case_id} | rc=${rc} | duration=${dur}s"
  if [[ "${rc}" -ne 0 ]]; then
    echo "  Tail of ${log_file}:"
    tail -n 12 "${log_file}" | sed 's/^/    /'
  fi
  sleep 3
}

case "${STAGE}" in
  1a)
    run_case "T1A_1_ref_t3" "T1A_1_ref_t3" 1 8 "" \
      "T3 reference: TP=1 FSDP2=8, reduce=fp32, moment=fp32, local_compile=ON, full CE"

    run_case "T1A_2_fsdp2_bf16opt" "T1A_2_fsdp2_bf16opt" 1 8 "" \
      "TP=1 FSDP2=8 + reduce=bf16 + AdamW(moment_dtype=bf16, fused=True)"

    run_case "T1A_3_fsdp2_reshard_never" "T1A_3_fsdp2_reshard_never" 1 8 "" \
      "T1A_2 + fsdp_reshard_after_forward=never (ZeRO-2 style)"

    run_case "T1A_4_hsdp_2x4" "T1A_4_hsdp_2x4" 1 8 "" \
      "HSDP (dp_replicate=2, dp_shard=4) + reduce=bf16 + moment=bf16"

    run_case "T1A_5_tp2_sp_ga2" "T1A_5_tp2_sp_ga2" 2 8 "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "TP=2 SP + FSDP2=4 + defer_grad_reduce=True, tokens/mb=2048 (GA=2, GBS=8)"

    run_case "T1A_6_tp2_sp_ga1_mb4k" "T1A_6_tp2_sp_ga1_mb4k" 2 8 "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "TP=2 SP + FSDP2=4, tokens/mb=4096 (GA=1, GBS=8)"
    ;;

  1b)
    run_case "T1B_1_tp2_reshard_never" "T1B_1_tp2_reshard_never" 2 8 "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "T1A_6 + fsdp_reshard_after_forward=never (ZeRO-2 style on TP=2)"

    run_case "T1B_2_runtime_clean" "T1B_2_runtime_clean" 2 8 "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "T1B_1 + structured_logging=False, trace_buf=0, gc_freq=100, prefetch=2"

    run_case "T1B_3_fused_swiglu" "T1B_3_fused_swiglu" 2 8 "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "T1B_1 + bundled Triton fused_swiglu override"

    run_case "T1B_4_symm_mem" "T1B_4_symm_mem" 2 8 "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "T1B_1 + fsdp_symm_mem_scope=all"

    run_case "T1B_5_async_tp" "T1B_5_async_tp" 2 8 "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "T1B_1 + AsyncTensorParallelTransform"

    run_case "T1B_6_tp2_no_sp" "T1B_6_tp2_no_sp" 2 8 "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "T1B_1 + enable_sequence_parallel=False"

    run_case "T1B_7_tp2_chunked_loss" "T1B_7_tp2_chunked_loss" 2 8 "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "T1B_1 + ChunkedLossWrapper"

    run_case "T1B_8_tp1_reshard_never_clean" "T1B_8_tp1_reshard_never_clean" 1 8 "" \
      "TP=1 FSDP2=8 + reshard=never + BF16 opt + runtime clean"

    run_case "T1B_9_tp2_conn_default" "T1B_1_tp2_reshard_never" 2 8 "UNSET:CUDA_DEVICE_MAX_CONNECTIONS PYTORCH_ALLOC_CONF=expandable_segments:True" \
      "T1B_1 + default MAX_CONNECTIONS (unset 1) + expandable_segments=True"

    run_case "T1B_10_combo_all" "T1B_10_combo_all" 2 8 "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "Track A Combo: TP=2 SP + reshard=never + symm_mem=all + fused_swiglu + BF16 opt + runtime clean"

    run_case "T1B_11_tp4_sp_combo" "T1B_11_tp4_sp_combo" 4 8 "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "TP=4 SP + FSDP2=2 (GBS=8, GA=1, 8192/dp) + reshard=never + symm_mem=all + fused_swiglu + BF16 opt + runtime clean"
    ;;

  1c)
    run_case "T1C_1_tp2_m3_g120_nore_fullce" "T1C_1_tp2_m3_g120_nore_fullce" 2 120 "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "Track B: TP=2 SP, MBS=3/GPU (12288/dp), GBS=120 (GA=5), reshard=never, full CE, AC=OFF"

    run_case "T1C_2_tp2_m5_g120_def_fullce" "T1C_2_tp2_m5_g120_def_fullce" 2 120 "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "Track B: TP=2 SP, MBS=5/GPU (20480/dp), GBS=120 (GA=3), reshard=default, full CE, AC=OFF"

    run_case "T1C_3_tp2_m5_g120_def_chunk" "T1C_3_tp2_m5_g120_def_chunk" 2 120 "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "Track B: TP=2 SP, MBS=5/GPU (20480/dp), GBS=120 (GA=3), reshard=default, ChunkedLoss, AC=OFF"

    run_case "T1C_4_tp2_m5_g120_nore_chunk" "T1C_4_tp2_m5_g120_nore_chunk" 2 120 "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "Track B: TP=2 SP, MBS=5/GPU (20480/dp), GBS=120 (GA=3), reshard=never, ChunkedLoss, AC=OFF"

    run_case "T1C_5_tp1_m3_g120_def_fullce" "T1C_5_tp1_m3_g120_def_fullce" 1 120 "" \
      "Track B: TP=1 FSDP2=8, MBS=3/GPU (6144/dp), GBS=120 (GA=5), reshard=default, full CE, AC=OFF"

    run_case "T1C_6_tp1_m3_g120_nore_chunk" "T1C_6_tp1_m3_g120_nore_chunk" 1 120 "" \
      "Track B: TP=1 FSDP2=8, MBS=3/GPU (6144/dp), GBS=120 (GA=5), reshard=never, ChunkedLoss, AC=OFF"

    run_case "T1C_7_tp1_m5_g120_def_chunk" "T1C_7_tp1_m5_g120_def_chunk" 1 120 "" \
      "Track B: TP=1 FSDP2=8, MBS=5/GPU (10240/dp), GBS=120 (GA=3), reshard=default, ChunkedLoss, AC=OFF"

    run_case "T1C_8_tp2_m5_g240_def_chunk" "T1C_8_tp2_m5_g240_def_chunk" 2 240 "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "Track B: TP=2 SP, MBS=5/GPU (20480/dp), GBS=240 (GA=6), reshard=default, ChunkedLoss, AC=OFF"

    run_case "T1C_9_tp2_m6_g144_selattn" "T1C_9_tp2_m6_g144_selattn" 2 144 "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "Track B: TP=2 SP, MBS=6/GPU (24576/dp), GBS=144 (GA=3), ChunkedLoss + selective inner_attention remat"
    ;;

  1c2)
    run_case "T1C2_1_tp2_m3_g120_def_fullce" "T1C2_1_tp2_m3_g120_def_fullce" 2 120 "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "Track B: TP=2 SP, MBS=3/GPU (12288/dp), GBS=120 (GA=5), reshard=default, full CE, AC=OFF"

    run_case "T1C2_2_tp2_m3_g120_nore_chunk" "T1C2_2_tp2_m3_g120_nore_chunk" 2 120 "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "Track B: TP=2 SP, MBS=3/GPU (12288/dp), GBS=120 (GA=5), reshard=never, ChunkedLoss, AC=OFF"

    run_case "T1C2_3_tp2_m3_g120_nore_nodefer" "T1C2_3_tp2_m3_g120_nore_nodefer" 2 120 "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "Track B: TP=2 SP, MBS=3/GPU (12288/dp), GBS=120 (GA=5), reshard=never, full CE, defer_grad_reduce=False"

    run_case "T1C2_4_tp2_m4_g128_def_chunk" "T1C2_4_tp2_m4_g128_def_chunk" 2 128 "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "Track B: TP=2 SP, MBS=4/GPU (16384/dp), GBS=128 (GA=4), reshard=default, ChunkedLoss, AC=OFF"

    run_case "T1C2_5_tp1_m2_g128_nore_fullce" "T1C2_5_tp1_m2_g128_nore_fullce" 1 128 "" \
      "Track B: TP=1 FSDP2=8, MBS=2/GPU (4096/dp), GBS=128 (GA=8), reshard=never, full CE, AC=OFF"

    run_case "T1C2_6_tp1_m3_g120_def_chunk" "T1C2_6_tp1_m3_g120_def_chunk" 1 120 "" \
      "Track B: TP=1 FSDP2=8, MBS=3/GPU (6144/dp), GBS=120 (GA=5), reshard=default, ChunkedLoss, AC=OFF"

    run_case "T1C2_7_tp2_m5_g120_selw13" "T1C2_7_tp2_m5_g120_selw13" 2 120 "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "Track B: TP=2 SP, MBS=5/GPU (20480/dp), GBS=120 (GA=3), reshard=never, ChunkedLoss + selective w13 remat"

    run_case "T1C2_8_tp2_m5_g120_fullac" "T1C2_8_tp2_m5_g120_fullac" 2 120 "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "Track B: TP=2 SP, MBS=5/GPU (20480/dp), GBS=120 (GA=3), reshard=never, full CE + Full AC"

    run_case "T1C2_9_tp2_m8_g128_fullac" "T1C2_9_tp2_m8_g128_fullac" 2 128 "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "Track B: TP=2 SP, MBS=8/GPU (32768/dp), GBS=128 (GA=2), reshard=never, ChunkedLoss + Full AC"
    ;;

  1c3)
    run_case "T1C3_1_tp2_m2_g128_nore_fullce" "T1C3_1_tp2_m2_g128_nore_fullce" 2 128 "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "Track B: TP=2 SP, MBS=2/GPU (8192/dp), GBS=128 (GA=8), reshard=never, full CE, AC=OFF"

    run_case "T1C3_2_tp2_m2p5_g120_nore_fullce" "T1C3_2_tp2_m2p5_g120_nore_fullce" 2 120 "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "Track B: TP=2 SP, MBS=2.5/GPU (10240/dp), GBS=120 (GA=6), reshard=never, full CE, AC=OFF"

    run_case "T1C3_3_tp2_m2p5_g120_def_fullce" "T1C3_3_tp2_m2p5_g120_def_fullce" 2 120 "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "Track B: TP=2 SP, MBS=2.5/GPU (10240/dp), GBS=120 (GA=6), reshard=default, full CE, AC=OFF"

    run_case "T1C3_4_tp1_m2_g128_def_fullce" "T1C3_4_tp1_m2_g128_def_fullce" 1 128 "" \
      "Track B: TP=1 FSDP2=8, MBS=2/GPU (4096/dp), GBS=128 (GA=8), reshard=default, full CE, AC=OFF"

    run_case "T1C3_5_tp1_m5_g120_fullac_fullce" "T1C3_5_tp1_m5_g120_fullac_fullce" 1 120 "" \
      "Track B: TP=1 FSDP2=8, MBS=5/GPU (10240/dp), GBS=120 (GA=3), reshard=never, full CE + Full AC"

    run_case "T1C3_6_tp2_m4_g128_saveattn" "T1C3_6_tp2_m4_g128_saveattn" 2 128 "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "Track B: TP=2 SP, MBS=4/GPU (16384/dp), GBS=128 (GA=4), reshard=never, full CE + selective save_attn_only"
    ;;

  verify)
    run_case "T3_baseline_local_compile" "T1A_1_ref_t3" 1 8 "" \
      "Baseline (v0.4.0 default local_compile): TP=1 FSDP2=8, GBS=8, FP32 reduce/moments, AC=OFF"

    run_case "T_opt_A_gbs8" "T_opt_A_gbs8" 2 8 "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "Track A Winner (GBS=8, AC=OFF): TP=2 SP + FSDP2=4 + reshard=never + symm_mem=all + fused_swiglu + BF16 reduce/moments"

    run_case "T_opt_B_g120" "T_opt_B_g120" 2 120 "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "Track B GBS=120 Aligned Winner (AC=OFF): TP=2 SP, MBS=2.5/GPU (10240/dp), GA=6, reshard=default + defer_grad_reduce"

    run_case "T_opt_B_peak_g128" "T_opt_B_peak_g128" 2 128 "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "Track B Peak Winner (GBS=128, AC=OFF): TP=2 SP, MBS=2/GPU (8192/dp), GA=8, reshard=never + defer_grad_reduce"
    ;;

  2)
    run_case "T_opt_A_gbs8" "T_opt_A_gbs8" 2 8 "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "Track A Winner (GBS=8, AC=OFF): TP=2 SP + FSDP2=4 + reshard=never + symm_mem=all + fused_swiglu + BF16 reduce/moments + runtime clean"

    run_case "T_opt_B_g120" "T_opt_B_g120" 2 120 "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "Track B GBS=120 Aligned Winner (AC=OFF): TP=2 SP, MBS=2.5/GPU (10240/dp), GA=6, reshard=default + defer_grad_reduce + symm_mem=all + fused_swiglu + full CE"

    run_case "T_opt_B_peak_g128" "T_opt_B_peak_g128" 2 128 "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "Track B Peak Winner (GBS=128, AC=OFF): TP=2 SP, MBS=2/GPU (8192/dp), GA=8, reshard=never + defer_grad_reduce + symm_mem=all + fused_swiglu + full CE"
    ;;

  profile)
    run_case "T_opt_A_gbs8_prof" "T_opt_A_gbs8_prof" 2 8 "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "ProfilerStep#34 capture for T_opt_A_gbs8 (36 steps)"
    STEPS=13 LOG_FREQ=5 run_case "T_opt_B_m1_g64_prof" "T_opt_B_m1_g64_prof" 2 64 "CUDA_DEVICE_MAX_CONNECTIONS=1" \
      "ProfilerStep#10 capture for Track B GA=8 (13 steps, safe 35 GiB VRAM)"
    ;;

  *)
    echo "Stage '${STAGE}' not yet populated" >&2
    exit 2
    ;;
esac

START_STEP=15
if [[ "${STEPS}" -ge 100 ]]; then
  START_STEP=30
fi
python3 "${PARSER}" "${OUT_DIR}" \
  --start-step "${START_STEP}" \
  --title "TorchTitan v0.4.0 调优结果 (Stage ${STAGE})"
chmod -R a+rwX "${OUT_DIR}" 2>/dev/null || true
