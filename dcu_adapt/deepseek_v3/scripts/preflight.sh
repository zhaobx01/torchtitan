#!/usr/bin/env bash
# Resource gate for the reduced DeepSeek-V3 baseline runs.
#
# Samples DCU VRAM every INTERVAL_SEC seconds and only returns 0 once
# REQUIRED_STREAK consecutive samples are below MAX_MEM_PCT. Nothing is
# launched unless this script exits 0.
#
# Defaults: 120 s interval, 3 consecutive passes, <= 1% VRAM on every card,
# NO timeout -- it keeps retrying forever until the DCUs are idle for the
# required streak. Set MAX_WAIT_SEC > 0 to give up after that many seconds
# instead.
#
# Usage (inside container `torchtitan-v040-dcu`):
#   bash dcu_adapt/deepseek_v3/scripts/preflight.sh
#   INTERVAL_SEC=30 REQUIRED_STREAK=2 bash .../preflight.sh   # quick recheck
#   MAX_WAIT_SEC=3600 bash .../preflight.sh                   # give up after 1h
#   SKIP_DCU_WAIT=1 bash .../preflight.sh                     # environment only
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
INTERVAL_SEC="${INTERVAL_SEC:-120}"
REQUIRED_STREAK="${REQUIRED_STREAK:-3}"
MAX_MEM_PCT="${MAX_MEM_PCT:-1}"
MAX_WAIT_SEC="${MAX_WAIT_SEC:-0}"
EXPECTED_DEVICES="${EXPECTED_DEVICES:-8}"
MIN_DISK_GB="${MIN_DISK_GB:-20}"
MIN_MEM_GB="${MIN_MEM_GB:-64}"
WAIT_SCRIPT="${REPO_ROOT}/dcu_adapt/scripts/wait_for_dcu.sh"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] [preflight] $*"; }
fail() { log "FAIL: $*"; exit 1; }

log "repo=${REPO_ROOT}"
if [ "${MAX_WAIT_SEC}" -eq 0 ]; then
  log "gate: every ${INTERVAL_SEC}s, ${REQUIRED_STREAK} consecutive passes, VRAM% <= ${MAX_MEM_PCT}, no timeout (waits until idle)"
else
  log "gate: every ${INTERVAL_SEC}s, ${REQUIRED_STREAK} consecutive passes, VRAM% <= ${MAX_MEM_PCT}, timeout ${MAX_WAIT_SEC}s"
fi

# 1. Monitoring tool
command -v hy-smi >/dev/null 2>&1 || fail "hy-smi not found in PATH"

# 2. All expected DCUs visible
device_count=$(hy-smi --showmemuse 2>/dev/null | grep -c "HCU memory use (%)")
[ "${device_count}" -eq "${EXPECTED_DEVICES}" ] \
  || fail "expected ${EXPECTED_DEVICES} DCUs, hy-smi reports ${device_count}"

# 3. Disk headroom for run logs / dumps
disk_free_gb=$(df -Pk "${REPO_ROOT}" | awk 'NR==2 {print int($4/1048576)}')
[ "${disk_free_gb}" -ge "${MIN_DISK_GB}" ] \
  || fail "only ${disk_free_gb} GB free on ${REPO_ROOT}, need >= ${MIN_DISK_GB} GB"

# 4. Host memory headroom (the model is small, but the loader buffers are not)
mem_free_gb=$(awk '/^MemAvailable:/ {print int($2/1048576)}' /proc/meminfo)
[ "${mem_free_gb}" -ge "${MIN_MEM_GB}" ] \
  || fail "only ${mem_free_gb} GB available memory, need >= ${MIN_MEM_GB} GB"

# 5. Report existing training processes. Not fatal: a legitimately running job
#    simply keeps the DCU memory gate closed until it exits.
existing=$(pgrep -af "torchrun|torchtitan\.train" 2>/dev/null | grep -v "preflight.sh" || true)
if [ -n "${existing}" ]; then
  log "WARN: training processes already present; the memory gate will wait for them:"
  echo "${existing}" | sed 's/^/    /'
fi

if [ "${SKIP_DCU_WAIT:-0}" = "1" ]; then
  log "SKIP_DCU_WAIT=1, environment checks passed, skipping the memory gate"
  exit 0
fi

# 6. Memory gate: reuse the shared idle-wait implementation so PASS/BUSY
#    accounting stays identical to the rest of the DCU suite.
INTERVAL_SEC="${INTERVAL_SEC}" \
REQUIRED_STREAK="${REQUIRED_STREAK}" \
MAX_MEM_PCT="${MAX_MEM_PCT}" \
MAX_WAIT_SEC="${MAX_WAIT_SEC}" \
  bash "${WAIT_SCRIPT}"
gate_rc=$?

if [ "${gate_rc}" -eq 0 ]; then
  log "PASS: ${REQUIRED_STREAK} consecutive idle samples, clearing for launch"
  exit 0
fi
if [ "${gate_rc}" -eq 124 ]; then
  fail "DCUs still busy after ${MAX_WAIT_SEC}s; refusing to launch"
fi
fail "idle check exited with ${gate_rc}; refusing to launch"
