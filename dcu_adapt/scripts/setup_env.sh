#!/usr/bin/env bash
# Run inside the Hygon DCU container from the workspace root (e.g. /workspace).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TITAN_REPO_URL="${TITAN_REPO_URL:-https://github.com/pytorch/torchtitan.git}"
TITAN_TAG="${TITAN_TAG:-v0.4.0}"
TITAN_DIR="${TITAN_DIR:-${REPO_ROOT}/torchtitan-v0.4.0}"
VENV_DIR="${VENV_DIR:-${REPO_ROOT}/.venv-v040}"
CONSTRAINTS="${REPO_ROOT}/dcu_adapt/constraints.txt"
REQ_FILE="${REPO_ROOT}/dcu_adapt/requirements-dcu.txt"
PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"

SNAPSHOT_JSON="$(mktemp /tmp/hcu_pkg_snapshot.XXXXXX.json)"
DYN_CONSTRAINTS="$(mktemp /tmp/hcu_dyn_constraints.XXXXXX.txt)"
trap 'rm -f "$SNAPSHOT_JSON" "$DYN_CONSTRAINTS"' EXIT

echo "=== [0/6] Ensuring upstream TorchTitan ${TITAN_TAG} is cloned at ${TITAN_DIR} ==="
if [ ! -d "${TITAN_DIR}/.git" ]; then
  git clone --depth 1 --branch "${TITAN_TAG}" "${TITAN_REPO_URL}" "${TITAN_DIR}"
else
  echo "Found existing TorchTitan checkout at ${TITAN_DIR} ($(git -C "${TITAN_DIR}" describe --tags --always 2>/dev/null || true))"
fi

echo "=== [1/6] Recording preinstalled HCU/DTK package versions ==="
/usr/local/bin/python - "$SNAPSHOT_JSON" "$DYN_CONSTRAINTS" <<'PY'
import importlib.metadata as md, json, sys
pkgs = ["torch", "triton", "flash_attn", "torchvision", "torchaudio", "apex"]
snap = {}
for p in pkgs:
    try:
        snap[p] = md.version(p)
    except md.PackageNotFoundError:
        pass
with open(sys.argv[1], "w", encoding="utf-8") as f:
    json.dump(snap, f, indent=2)
with open(sys.argv[2], "w", encoding="utf-8") as cf:
    for k, v in snap.items():
        cf.write(f"{k}=={v}\n")
print("Preinstalled snapshot:", snap)
PY

echo "=== [2/6] Creating isolated venv with --system-site-packages (${VENV_DIR}) ==="
if [ ! -d "$VENV_DIR" ]; then
  /usr/local/bin/python -m venv --system-site-packages "$VENV_DIR"
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
which python
python --version

echo "=== [3/6] Installing missing dependencies with strict constraints ==="
pip install --prefer-binary --retries 10 --timeout 60 \
  -i "$PIP_INDEX_URL" \
  --extra-index-url https://pypi.org/simple \
  -c "$CONSTRAINTS" -c "$DYN_CONSTRAINTS" -r "$REQ_FILE"

echo "=== [4/6] Installing pure-Python torchao (USE_CPP=0, --no-deps to protect HCU torch) ==="
USE_CPP=0 pip install --pre --no-deps --retries 10 --timeout 60 \
  torchao --index-url https://download.pytorch.org/whl/nightly/cpu

echo "=== [5/6] Installing TorchTitan ${TITAN_TAG} in editable mode (--no-deps) ==="
pip install -e "$TITAN_DIR" --no-deps

cat > "$VENV_DIR/bin/torchrun" <<EOF
#!$VENV_DIR/bin/python
import sys
from torch.distributed.run import main
if __name__ == "__main__":
    sys.exit(main())
EOF
chmod +x "$VENV_DIR/bin/torchrun"

SITE_PKGS=$("$VENV_DIR/bin/python" -c "import sysconfig; print(sysconfig.get_path('purelib'))")
rm -f "$SITE_PKGS/dcu_compat_hook.pth"
cat > "$SITE_PKGS/sitecustomize.py" <<EOF
import os
import sys

if os.environ.get("TORCHTITAN_DCU_COMPAT") == "1":
    _repo_root = "${REPO_ROOT}"
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    from dcu_adapt.dcu_compat import apply_dcu_compat
    apply_dcu_compat()
EOF

echo "=== [6/6] Verifying preinstalled HCU/DTK packages were NOT overwritten ==="
python - "$SNAPSHOT_JSON" <<'PY'
import importlib.metadata as md, json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    expected = json.load(f)
for pkg, exp_ver in expected.items():
    actual = md.version(pkg)
    assert actual == exp_ver, f"MISMATCH for {pkg}: expected {exp_ver}, got {actual}"
    print(f"OK {pkg} == {actual}")
PY
echo "=== Setup complete (TITAN_DIR=${TITAN_DIR}, VENV_DIR=${VENV_DIR}) ==="
