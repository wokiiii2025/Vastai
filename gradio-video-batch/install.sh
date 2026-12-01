#!/usr/bin/env bash
# One-command bootstrap for the Gradio-Video-Batch ComfyUI installer.
set -euo pipefail
BASE_URL="https://raw.githubusercontent.com/wokiiii2025/Vastai/main/gradio-video-batch"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$SCRIPT_DIR/install.py" && -f "$SCRIPT_DIR/manifest.json" ]]; then
  SOURCE_DIR="$SCRIPT_DIR"
else
  SOURCE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/gradio-video-batch-install.XXXXXXXX")"
  trap 'rm -rf -- "$SOURCE_DIR"' EXIT
  curl --fail --location --retry 3 --output "$SOURCE_DIR/install.py" "$BASE_URL/install.py"
  curl --fail --location --retry 3 --output "$SOURCE_DIR/manifest.json" "$BASE_URL/manifest.json"
fi
SKIP_HF=0
for arg in "$@"; do
  [[ "$arg" == --dry-run || "$arg" == --nodes-only || "$arg" == --help || "$arg" == -h ]] && SKIP_HF=1
done
if [[ "$SKIP_HF" == 1 ]] || python3 -c 'import huggingface_hub' >/dev/null 2>&1; then
  PYTHON=python3
else
  VENV="${GRADIO_INSTALL_VENV:-${HOME}/.cache/gradio-video-batch-installer/venv}"
  if [[ ! -x "$VENV/bin/python" ]]; then
    echo '正在创建独立 Python 环境（需要 python3-venv）...'
    python3 -m venv "$VENV"
  fi
  PYTHON="$VENV/bin/python"
  if ! "$PYTHON" -c 'import huggingface_hub' >/dev/null 2>&1; then
    "$PYTHON" -m pip install 'huggingface_hub>=0.27,<2'
  fi
fi
"$PYTHON" "$SOURCE_DIR/install.py" "$@"
