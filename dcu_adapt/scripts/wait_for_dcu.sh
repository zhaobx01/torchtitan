#!/usr/bin/env bash
# Wait until all DCUs have low VRAM utilization for N consecutive checks.
# Defaults: check every 10s, require 3 consecutive passes with VRAM% <= 1%.
#
# Usage:
#   bash dcu_adapt/scripts/wait_for_dcu.sh
#   MAX_MEM_PCT=5 INTERVAL_SEC=10 REQUIRED_STREAK=3 bash dcu_adapt/scripts/wait_for_dcu.sh
#   SKIP_DCU_WAIT=1 ...   # bypass wait if explicitly requested
set -euo pipefail

if [ "${SKIP_DCU_WAIT:-0}" = "1" ]; then
  echo "[wait_for_dcu] SKIP_DCU_WAIT=1 set, skipping VRAM check."
  exit 0
fi

MAX_MEM_PCT="${MAX_MEM_PCT:-1}"
INTERVAL_SEC="${INTERVAL_SEC:-10}"
REQUIRED_STREAK="${REQUIRED_STREAK:-3}"
MAX_WAIT_SEC="${MAX_WAIT_SEC:-0}"   # 0 = wait indefinitely

if ! command -v hy-smi >/dev/null 2>&1; then
  echo "[wait_for_dcu] ERROR: hy-smi not found in PATH." >&2
  exit 1
fi

streak=0
start_ts=$(date +%s)

echo "[wait_for_dcu] Checking DCU VRAM% every ${INTERVAL_SEC}s (threshold <= ${MAX_MEM_PCT}%, required consecutive passes: ${REQUIRED_STREAK})..."

while true; do
  # Parse all "HCU memory use (%): <N>" lines from hy-smi --showmemuse
  mem_list=$(hy-smi --showmemuse 2>/dev/null | awk -F':' '/HCU memory use \(%\)/ {gsub(/[^0-9.]/, "", $3); print $3}')
  if [ -z "$mem_list" ]; then
    echo "[$(date '+%H:%M:%S')] [wait_for_dcu] WARN: failed to parse hy-smi --showmemuse output; retrying in ${INTERVAL_SEC}s..."
    streak=0
  else
    max_val=$(echo "$mem_list" | awk 'BEGIN{m=0} {if ($1+0 > m) m=$1+0} END{print m}')
    joined=$(echo "$mem_list" | paste -sd ',' -)
    is_idle=$(awk -v v="$max_val" -v t="$MAX_MEM_PCT" 'BEGIN{print (v <= t) ? 1 : 0}')

    if [ "$is_idle" = "1" ]; then
      streak=$((streak + 1))
      echo "[$(date '+%H:%M:%S')] [wait_for_dcu] PASS (${streak}/${REQUIRED_STREAK}) | VRAM%=[${joined}] (max=${max_val}% <= ${MAX_MEM_PCT}%)"
      if [ "$streak" -ge "$REQUIRED_STREAK" ]; then
        echo "[$(date '+%H:%M:%S')] [wait_for_dcu] Ready! ${REQUIRED_STREAK} consecutive checks passed."
        exit 0
      fi
    else
      if [ "$streak" -gt 0 ]; then
        echo "[$(date '+%H:%M:%S')] [wait_for_dcu] BUSY (streak reset ${streak}->0) | VRAM%=[${joined}] (max=${max_val}% > ${MAX_MEM_PCT}%)"
      else
        echo "[$(date '+%H:%M:%S')] [wait_for_dcu] BUSY (0/${REQUIRED_STREAK}) | VRAM%=[${joined}] (max=${max_val}% > ${MAX_MEM_PCT}%)"
      fi
      streak=0
    fi
  fi

  if [ "$MAX_WAIT_SEC" -gt 0 ]; then
    now_ts=$(date +%s)
    if [ $((now_ts - start_ts)) -ge "$MAX_WAIT_SEC" ]; then
      echo "[$(date '+%H:%M:%S')] [wait_for_dcu] TIMEOUT after ${MAX_WAIT_SEC}s waiting for idle DCUs." >&2
      exit 124
    fi
  fi

  sleep "$INTERVAL_SEC"
done
