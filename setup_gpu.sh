#!/usr/bin/env bash
# 一键搭建 Linux GPU（NVIDIA / CUDA）推理与训练环境：GPT-SoVITS 官方源码 + .venv-gpu
# 用法（仓库根目录）：bash setup_gpu.sh
#   TORCH_INDEX_URL 默认 https://download.pytorch.org/whl/cu128；TORCH_VERSION 默认 2.8.0
#   PYTHON_BIN 默认 python3.11（没有则 python3）
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$ROOT/GPT-SoVITS"
UPSTREAM="https://github.com/RVC-Boss/GPT-SoVITS.git"
UPSTREAM_COMMIT="6d51ffceafbf240145619af4c92408a6e54b7924"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
TORCH_VERSION="${TORCH_VERSION:-2.8.0}"
PYTHON_BIN="${PYTHON_BIN:-}"

echo "== 1) 获取官方源码 GPT-SoVITS/（第三方依赖，不入 git） =="
if [ ! -d "$REPO" ]; then
  git clone "$UPSTREAM" "$REPO"
  git -C "$REPO" checkout "$UPSTREAM_COMMIT"
elif [ ! -f "$REPO/webui.py" ]; then
  echo "ERROR: $REPO 已存在但不是完整的 GPT-SoVITS（缺 webui.py），请手动处理" >&2
  exit 1
else
  echo "skip clone: $REPO 已存在"
fi

PY="$REPO/.venv-gpu/bin/python"
if [ ! -x "$PY" ]; then
  if [ -z "$PYTHON_BIN" ]; then
    if command -v python3.11 >/dev/null 2>&1; then PYTHON_BIN="python3.11"; else PYTHON_BIN="python3"; fi
  fi
  echo "== 2) 创建 venv（$PYTHON_BIN） =="
  "$PYTHON_BIN" -m venv "$REPO/.venv-gpu"
fi
PIP="$REPO/.venv-gpu/bin/pip"
export PIP_DISABLE_PIP_VERSION_CHECK=1

echo "== 3) 安装 CUDA torch ${TORCH_VERSION}（${TORCH_INDEX_URL}） =="
"$PIP" install --no-input --timeout 60 --retries 5 "torch==${TORCH_VERSION}" "torchaudio==${TORCH_VERSION}" --index-url "$TORCH_INDEX_URL"

echo "== 4) 安装 requirements-gpu.txt =="
"$PIP" install --no-input --timeout 60 --retries 5 -r "$ROOT/requirements-gpu.txt"

echo "== 5) 补装依赖并回钉 CUDA torch =="
"$PIP" install --no-input --timeout 60 --retries 5 pyopenjtalk-plus opencc jieba resampy onnxruntime
"$PIP" install --no-input --timeout 60 --retries 5 "torch==${TORCH_VERSION}" "torchaudio==${TORCH_VERSION}" --index-url "$TORCH_INDEX_URL"

echo "== 6) jieba_fast 垫片 + nltk_data（如有） =="
SP="$("$PY" -c 'import site; print(site.getsitepackages()[0])')"
cat > "$SP/jieba_fast.py" <<'PYEOF'
import sys
import jieba as _jieba
sys.modules[__name__] = _jieba
PYEOF
if [ -f "$ROOT/nltk_data.zip" ] && [ ! -d "$REPO/.venv-gpu/nltk_data" ]; then
  (cd "$REPO/.venv-gpu" && unzip -q -o "$ROOT/nltk_data.zip")
fi

echo "== 7) 验证 =="
"$PY" -c "import torch, torchaudio; print('torch', torch.__version__, 'torchaudio', torchaudio.__version__, 'cuda_build', torch.version.cuda, 'cuda_available', torch.cuda.is_available()); print('device', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
echo "CUDA 环境就绪。下一步：python main.py download --training（微调需要；只推理可去掉 --training）"