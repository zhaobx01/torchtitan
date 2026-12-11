#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONTAINER_NAME="${CONTAINER_NAME:-torchtitan-v040-dcu}"
IMAGE="${IMAGE:-}"
WORKSPACE="${WORKSPACE:-${REPO_ROOT}}"
SHM_SIZE="${SHM_SIZE:-512G}"

if [[ -z "${IMAGE}" ]]; then
  echo "Usage: IMAGE=<hygon-pytorch-dtk-image> [WORKSPACE=/path/to/repo] [CONTAINER_NAME=torchtitan-v040-dcu] bash $0" >&2
  exit 2
fi

mkdir -p "$WORKSPACE"

if docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
  STATUS=$(docker inspect -f '{{.State.Status}}' "$CONTAINER_NAME")
  echo "Container $CONTAINER_NAME already exists (status: $STATUS)."
  if [ "$STATUS" != "running" ]; then
    docker start "$CONTAINER_NAME"
  fi
else
  PROXY_ARGS=()
  for var in HTTP_PROXY HTTPS_PROXY http_proxy https_proxy NO_PROXY no_proxy; do
    if [[ -n "${!var:-}" ]]; then
      PROXY_ARGS+=(-e "${var}=${!var}")
    fi
  done

  docker run -dit \
    --network=host \
    --name="$CONTAINER_NAME" \
    --privileged \
    --device=/dev/kfd \
    --device=/dev/dri \
    --ipc=host \
    --shm-size="$SHM_SIZE" \
    --group-add video \
    --cap-add=SYS_PTRACE \
    --security-opt seccomp=unconfined \
    -u root \
    --ulimit stack=-1:-1 \
    --ulimit memlock=-1:-1 \
    --workdir=/workspace \
    "${PROXY_ARGS[@]}" \
    -v /opt/hyhal:/opt/hyhal:ro \
    -v "$WORKSPACE":/workspace \
    "$IMAGE" \
    /bin/bash
  echo "Started persistent container: $CONTAINER_NAME (workspace -> /workspace)"
fi
