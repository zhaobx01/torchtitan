#!/usr/bin/env bash
# TorchTitan v0.4.0 Hygon BW1000 DCU — One-Click Automated Acceptance & Regression Suite
# Run inside container `torchtitan-v040-dcu`:
#   bash ${REPO_ROOT}/dcu_adapt/scripts/run_tests.sh --quick          # ~5 min Eager core acceptance
#   bash ${REPO_ROOT}/dcu_adapt/scripts/run_tests.sh --full           # Full official + synthetic regression
#   bash ${REPO_ROOT}/dcu_adapt/scripts/run_tests.sh --retest-triton  # Verify all Triton/aillvm/compile tests
set -u

MODE="${1:---quick}"
case "$MODE" in
  --quick|--full|--retest-triton) ;;
  -h|--help)
    echo "Usage: $0 [--quick | --full | --retest-triton]"
    exit 0
    ;;
  *)
    echo "Unknown mode: $MODE (expected --quick, --full, or --retest-triton)"
    exit 2
    ;;
esac

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TITAN_DIR="${TITAN_DIR:-${REPO_ROOT}/torchtitan-v0.4.0}"
VENV_DIR="${VENV_DIR:-${REPO_ROOT}/.venv-v040}"
source "${VENV_DIR}/bin/activate"
export TORCHTITAN_DCU_COMPAT=1
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

# Guard: wait until all DCUs are idle (VRAM% <= 1%, 3 consecutive checks @ 10s interval)
bash ${REPO_ROOT}/dcu_adapt/scripts/wait_for_dcu.sh || exit $?

TS="$(date '+%Y%m%d_%H%M%S')"
OUT_DIR="${REPO_ROOT}/dcu_adapt/results/suite_${MODE#--}_${TS}"
mkdir -p "$OUT_DIR"
SUMMARY_TXT="$OUT_DIR/summary.txt"
SUMMARY_JSONL="$OUT_DIR/results.jsonl"
: > "$SUMMARY_TXT"
: > "$SUMMARY_JSONL"

PASS_CNT=0
FAIL_CNT=0

run_step() {
  local name="$1"
  shift
  local log="$OUT_DIR/${name}.log"
  local t0 t1 elapsed rc status
  t0=$(date +%s)
  echo ">>> [$(date '+%H:%M:%S')] START $name" | tee -a "$SUMMARY_TXT"
  (cd ${TITAN_DIR} && "$@") > "$log" 2>&1
  rc=$?
  t1=$(date +%s)
  elapsed=$((t1 - t0))
  if [ "$rc" -eq 0 ]; then
    status="PASS"
    PASS_CNT=$((PASS_CNT + 1))
  else
    status="FAIL"
    FAIL_CNT=$((FAIL_CNT + 1))
  fi
  printf '{"suite": "%s", "status": "%s", "rc": %d, "elapsed_sec": %d, "log": "%s"}\n' \
    "$name" "$status" "$rc" "$elapsed" "$log" >> "$SUMMARY_JSONL"
  echo "<<< [$(date '+%H:%M:%S')] END   $name | $status (rc=$rc, ${elapsed}s)" | tee -a "$SUMMARY_TXT"
}

echo "=== TorchTitan v0.4.0 DCU Suite (mode=$MODE, out=$OUT_DIR) ===" | tee -a "$SUMMARY_TXT"
echo "Host=$(hostname) | PyTorch=$(python -c 'import torch; print(torch.__version__)') | GPUs=$(python -c 'import torch; print(torch.cuda.device_count(), torch.cuda.get_device_name(0))')" | tee -a "$SUMMARY_TXT"
echo "aillvm_present=$([ -d /opt/dtk/aillvm ] && echo true || echo false) | upstream_git_dirty=$(git -C ${TITAN_DIR} status -s | wc -l)" | tee -a "$SUMMARY_TXT"

if [ "$MODE" = "--retest-triton" ]; then
  echo "Checking /opt/dtk/aillvm presence..." | tee -a "$SUMMARY_TXT"
  ls -ld /opt/dtk/aillvm 2>&1 | tee -a "$SUMMARY_TXT" || true
  run_step "T2_varlen_compile_fp32" python -m pytest tests/unit_tests/gpu/models/common/test_varlen_attention.py -k "compile" -vv
  run_step "T2_flex_and_swiglu" python -m pytest ${REPO_ROOT}/dcu_adapt/tests/test_core_ops.py -k "flex" -vv
  run_step "T2_official_triton_ops" python -m pytest tests/unit_tests/cpu/models/common/test_flex_attention.py tests/unit_tests/gpu/models/common/test_gated_rmsnorm.py tests/unit_tests/gpu/models/common/test_swiglu.py tests/unit_tests/gpu/models/common/test_situglu.py -vv
  run_step "T4_remat_torchao" python -m pytest tests/unit_tests/gpu/distributed/test_remat_all_to_all.py -k "test_torchao_padded_dispatch_matches_unpadded" -vv
  run_step "T4_fsdp_flex" python -m pytest tests/unit_tests/gpu/distributed/test_fsdp_cpu_offload.py tests/unit_tests/gpu/distributed/test_fsdp_moe_sharding.py -k "TestConditionalVisionFSDP or TestVisionHSDP or test_with_ep_keeps_output_postprocess_on_sparse_mesh" -vv
  run_step "T4_compile_override" python -m pytest tests/unit_tests/gpu/models/qwen3_5/test_rope_compile.py tests/unit_tests/gpu/models/common/test_moe_aux_loss_compile.py tests/unit_tests/gpu/recipes/test_fused_swiglu.py tests/unit_tests/gpu/recipes/test_fused_swiglu_override.py -vv
else
  # Core Eager Acceptance Gates
  run_step "S1_env_and_tools" python -m pytest ${REPO_ROOT}/dcu_adapt/tests/test_env.py tests/unit_tests/cpu/tools/test_tools_utils.py -vv
  run_step "S2_varlen_dcu" python -m pytest ${REPO_ROOT}/dcu_adapt/tests/test_varlen_attn.py -vv
  run_step "S2_core_ops_eager" python -m pytest ${REPO_ROOT}/dcu_adapt/tests/test_core_ops.py -k "gemm or rmsnorm or rope" -vv
  run_step "S3_dist_w8" torchrun --nproc_per_node=8 --rdzv_backend c10d --rdzv_endpoint=localhost:29531 ${REPO_ROOT}/dcu_adapt/tests/test_distributed_basic.py
  run_step "S4_framework_w8" torchrun --nproc_per_node=8 --rdzv_backend c10d --rdzv_endpoint=localhost:29541 ${REPO_ROOT}/dcu_adapt/tests/test_framework_core.py
  run_step "S5_micro_and_profiler" python ${REPO_ROOT}/dcu_adapt/tests/bench_micro_ops.py
  run_step "S5_dist_rccl_and_stability" torchrun --nproc_per_node=8 --rdzv_backend c10d --rdzv_endpoint=localhost:29551 ${REPO_ROOT}/dcu_adapt/tests/bench_dist_stability.py

  if [ "$MODE" = "--full" ]; then
    run_step "F2_official_varlen" python -m pytest tests/unit_tests/gpu/models/common/test_varlen_attention.py -m "not multi_gpu" -vv
    run_step "F3_official_cpu_dist" python -m pytest tests/unit_tests/cpu/distributed/ -vv
    run_step "F3_official_gpu_dist" python -m pytest tests/unit_tests/gpu/models/common/test_tensor_parallel_feed_forward.py tests/unit_tests/gpu/models/common/test_async_linear.py tests/unit_tests/gpu/models/common/test_varlen_attention.py -k "TestTensorParallelFeedForward or TestAsyncTensorParallel or TestVarlenUlyssesNumerics" -vv
    run_step "F4_official_gpu_ac_remat" python -m pytest tests/unit_tests/gpu/distributed/test_activation_checkpoint.py tests/unit_tests/gpu/distributed/test_remat.py tests/unit_tests/gpu/distributed/test_remat_all_to_all.py -vv
    run_step "F4_official_gpu_fsdp" python -m pytest tests/unit_tests/gpu/distributed/test_fsdp_embedding.py tests/unit_tests/gpu/distributed/test_fsdp_cpu_offload.py tests/unit_tests/gpu/distributed/test_fsdp_moe_sharding.py -vv
    run_step "F4_official_gpu_ema" python -m pytest tests/unit_tests/gpu/components/optim/test_ema.py -vv
    run_step "F4_official_gpu_cudagraph" python -m pytest tests/unit_tests/gpu/distributed/test_cuda_graph_group_replay.py tests/unit_tests/gpu/distributed/test_cuda_graph_train_eval.py -vv
    run_step "F4_official_cpu_core" python -m pytest tests/unit_tests/cpu/components/checkpointer/ tests/unit_tests/cpu/config/ tests/unit_tests/cpu/components/data/test_grain_data.py tests/unit_tests/cpu/components/data/test_text_dataset_packing.py tests/unit_tests/cpu/components/data/test_dataset_checkpointing.py tests/unit_tests/cpu/components/optim/ tests/unit_tests/cpu/components/test_loss.py tests/unit_tests/cpu/components/test_invalid_loss.py -vv
    run_step "F4_official_gpu_compile" python -m pytest tests/unit_tests/gpu/models/qwen3_5/test_rope_compile.py tests/unit_tests/gpu/models/common/test_moe_aux_loss_compile.py tests/unit_tests/gpu/recipes/test_fused_swiglu.py tests/unit_tests/gpu/recipes/test_fused_swiglu_override.py -vv
  fi
fi

echo "=== SUMMARY: PASS=$PASS_CNT FAIL=$FAIL_CNT (details: $OUT_DIR) ===" | tee -a "$SUMMARY_TXT"
[ "$FAIL_CNT" -eq 0 ]
