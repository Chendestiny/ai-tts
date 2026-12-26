# 重建 DirectML 推理环境（.venv-dml，AMD 显卡，无需 CUDA）—— 按 2026-12-26 实际执行过程整理，详见 docs/03 与 docs/04
# 用法：先删掉 GPT-SoVITS\.venv-dml（如需重建），再执行本脚本。日志写到 setup-dml.log
# 注意：第 3 步「回钉版本」不能省——requirements 会把 torch 顶到最新、transformers 顶到 4.57（要求 torch>=2.6），DirectML 就废了
$ErrorActionPreference = 'Continue'
$root = if ($PSScriptRoot) { $PSScriptRoot } else { 'E:\study_project\ai-tts' }
$repo = Join-Path $root 'GPT-SoVITS'
$py = Join-Path $repo '.venv-dml\Scripts\python.exe'
$uvCmd = Get-Command uv -ErrorAction SilentlyContinue; $uv = if ($uvCmd) { $uvCmd.Source } else { Join-Path $env:USERPROFILE '.local\bin\uv.exe' }
$log = Join-Path $root 'setup-dml.log'
function Log($m) { Add-Content -Path $log -Value ("[" + (Get-Date -Format 'HH:mm:ss') + "] " + $m) -Encoding UTF8 }

Set-Location $repo
Log "== create venv (Python 3.11) =="
& $uv venv --python 3.11 .venv-dml 2>&1 | Add-Content $log -Encoding UTF8

Log "== install torch 2.4.1 + torchvision 0.19.1 + torchaudio 2.4.1 + torch-directml 0.2.5.dev240914 =="
& $uv pip install --python $py "torch==2.4.1" "torchvision==0.19.1" "torchaudio==2.4.1" "torch-directml==0.2.5.dev240914" 2>&1 | Add-Content $log -Encoding UTF8
Log "torch/dml exit=$LASTEXITCODE"

Log "== install patch packages & requirements =="
& $uv pip install --python $py pyopenjtalk-plus opencc jieba resampy 2>&1 | Add-Content $log -Encoding UTF8
& $uv pip install --python $py -r (Join-Path $root 'requirements-cpu2.txt') 2>&1 | Add-Content $log -Encoding UTF8
Log "requirements exit=$LASTEXITCODE"

Log "== ★ 回钉版本（必须，否则 DLL 加载失败 / transformers 报 torch>=2.6） =="
& $uv pip install --python $py --no-deps "torch==2.4.1" "torchaudio==2.4.1" "torchvision==0.19.1" "torch-directml==0.2.5.dev240914" 2>&1 | Add-Content $log -Encoding UTF8
& $uv pip install --python $py --no-deps "x-transformers==2.18.2" "transformers==4.51.3" "tokenizers==0.21.4" 2>&1 | Add-Content $log -Encoding UTF8

Log "== shims & data =="
$sp = Join-Path $repo '.venv-dml\Lib\site-packages'
Set-Content -Path (Join-Path $sp 'jieba_fast.py') -Value "import sys`nimport jieba as _jieba`nsys.modules[__name__] = _jieba`n" -Encoding ASCII
if (Test-Path (Join-Path $root 'nltk_data.zip')) { Expand-Archive -Path (Join-Path $root 'nltk_data.zip') -DestinationPath (Join-Path $repo '.venv-dml') -Force }

Log "== verify =="
& $py -c "import torch, torch_directml, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__, 'dml', torch_directml.__version__, 'devices', torch_directml.device_count(), torch_directml.device_name(0))" 2>&1 | Add-Content $log -Encoding UTF8
Log "DONE"