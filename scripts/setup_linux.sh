#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

venv="${PROPELLEG_VENV:-$repo_root/.venv}"

if [[ ! -x "$venv/bin/python" ]]; then
    if [[ -n "${PROPELLEG_BASE_PYTHON:-}" ]]; then
        "$PROPELLEG_BASE_PYTHON" -c 'import sys; assert sys.version_info[:2] == (3, 11), "Python 3.11 required"'
        "$PROPELLEG_BASE_PYTHON" -m venv "$venv"
    elif command -v uv >/dev/null 2>&1; then
        uv venv --seed --python 3.11 "$venv"
    elif command -v python3.11 >/dev/null 2>&1; then
        python3.11 -m venv "$venv"
    else
        echo "请先安装 uv 或 Python 3.11，或设置 PROPELLEG_BASE_PYTHON=/path/to/python3.11" >&2
        exit 1
    fi
fi

if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$venv/bin/python" -r "$repo_root/requirements-linux-cuda.txt"
    uv pip install --python "$venv/bin/python" --no-deps -e "$repo_root"
else
    "$venv/bin/python" -m pip install --upgrade pip
    "$venv/bin/python" -m pip install -r "$repo_root/requirements-linux-cuda.txt"
    "$venv/bin/python" -m pip install --no-deps -e "$repo_root"
fi

"$venv/bin/python" - <<'PY'
import torch
import warp as wp
from mjlab.sim import Simulation

if not torch.cuda.is_available() or not wp.get_cuda_device_count():
    raise SystemExit("mjlab 需要 PyTorch 和 Warp 同时可见的 CUDA GPU。")
idx = torch.cuda.current_device()
probe = torch.ones(1, device=f"cuda:{idx}")
assert wp.to_torch(wp.from_torch(probe)).item() == 1.0
print(f"PropelLeg mjlab CUDA ready: {torch.cuda.get_device_name(idx)}")
PY

echo "环境配置完成。激活虚拟环境：source $venv/bin/activate"
