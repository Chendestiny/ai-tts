# 一键搭建 CPU 推理环境（GPT-SoVITS 官方源码 + .venv）——详见 docs/03-环境搭建与复现.md 与 README「📦 依赖与模型下载」
# 用法（在仓库根目录）：.\setup_cpu.ps1
#   1) 缺 GPT-SoVITS\ 时：git clone 官方仓库并 checkout 到本机验证过的 commit（第三方源码不入库）
#   2) 缺 GPT-SoVITS\.venv 时：建 Python 3.11 venv，装 torch 2.8.0+cpu（钉死）与依赖
#   3) 已存在 .venv 则直接跳过（要重建先手动删掉 GPT-SoVITS\.venv）
# 前置：git、Python 3.11、uv（https://docs.astral.sh/uv/）。日志写到 setup-cpu.log
$ErrorActionPreference = 'Continue'
$root = if ($PSScriptRoot) { $PSScriptRoot } else { 'E:\study_project\ai-tts' }
$repo = Join-Path $root 'GPT-SoVITS'
$log = Join-Path $root 'setup-cpu.log'
$upstream = 'https://github.com/RVC-Boss/GPT-SoVITS.git'
$upstreamCommit = '6d51ffceafbf240145619af4c92408a6e54b7924'   # 本机验证过的上游版本（2026-12-26）
function Log($m) { Add-Content -Path $log -Value ("[" + (Get-Date -Format 'HH:mm:ss') + "] " + $m) -Encoding UTF8 }

$uvCmd = Get-Command uv -ErrorAction SilentlyContinue
$uv = if ($uvCmd) { $uvCmd.Source } else { Join-Path $env:USERPROFILE '.local\bin\uv.exe' }
if (-not (Test-Path $uv)) {
    Write-Host "ERROR: 找不到 uv（$uv）。先安装 uv：https://docs.astral.sh/uv/ （或 pip install uv）"
    exit 1
}

Log "== 1) 获取官方源码 GPT-SoVITS\（第三方依赖，不入 git） =="
if (-not (Test-Path $repo)) {
    Log "clone $upstream"
    & git clone $upstream $repo 2>&1 | Add-Content $log -Encoding UTF8
    Log "clone exit=$LASTEXITCODE"
    & git -C $repo checkout $upstreamCommit 2>&1 | Add-Content $log -Encoding UTF8
    Log "checkout $upstreamCommit exit=$LASTEXITCODE"
} elseif (-not (Test-Path (Join-Path $repo 'webui.py'))) {
    Log "ERROR: $repo 已存在但不是完整的 GPT-SoVITS（缺 webui.py），请手动处理后重试"
    Write-Host "ERROR: $repo 已存在但不完整，请手动处理"
    exit 1
} else {
    Log "skip clone: $repo 已存在"
}

$py = Join-Path $repo '.venv\Scripts\python.exe'
if (Test-Path $py) {
    Log "skip venv: $py 已存在（要重建请先删掉 GPT-SoVITS\.venv）"
    Write-Host "已存在 $py，CPU 环境无需重建。下一步：.\download_models.ps1 下载模型（已下过会跳过）"
    exit 0
}

Set-Location $repo
Log "== create venv (Python 3.11) =="
& $uv venv --python 3.11 .venv 2>&1 | Add-Content $log -Encoding UTF8

Log "== install pinned CPU torch (2.8.0，不要升到最新版：2.16 已移除 torch.jit.script) =="
& $uv pip install --python $py "torch==2.8.0" "torchaudio==2.8.0" --index-url https://download.pytorch.org/whl/cpu 2>&1 | Add-Content $log -Encoding UTF8
Log "torch exit=$LASTEXITCODE"

Log "== install requirements (过滤掉 opencc 的 --no-binary / opencc / jieba_fast) =="
$req = Get-Content (Join-Path $repo 'requirements.txt') -Encoding UTF8 | Where-Object { $_ -notmatch 'no-binary=opencc' -and $_ -notmatch '^\s*$' -and $_ -notmatch '^opencc\s*$' -and $_ -notmatch 'jieba_fast' }
$reqFile = Join-Path $root 'requirements-cpu.txt'
$req | Set-Content -Path $reqFile -Encoding UTF8
& $uv pip install --python $py -r $reqFile 2>&1 | Add-Content $log -Encoding UTF8
Log "requirements exit=$LASTEXITCODE"

Log "== patch packages: pyopenjtalk-plus(替代无 Win 轮子的 pyopenjtalk)、opencc wheel、jieba、resampy、onnxruntime =="
& $uv pip install --python $py pyopenjtalk-plus opencc jieba resampy onnxruntime 2>&1 | Add-Content $log -Encoding UTF8

Log "== 再次钉死 torch（上一步的 torchaudio 会把 torch 顶到最新版） =="
& $uv pip install --python $py "torch==2.8.0" "torchaudio==2.8.0" --index-url https://download.pytorch.org/whl/cpu 2>&1 | Add-Content $log -Encoding UTF8

Log "== jieba_fast 垫片（无 py3.11 轮子） =="
$sp = Join-Path $repo '.venv\Lib\site-packages'
Set-Content -Path (Join-Path $sp 'jieba_fast.py') -Value "import sys`nimport jieba as _jieba`nsys.modules[__name__] = _jieba`n" -Encoding ASCII

Log "== nltk_data（解压到 venv 根目录） =="
if (Test-Path (Join-Path $root 'nltk_data.zip')) { Expand-Archive -Path (Join-Path $root 'nltk_data.zip') -DestinationPath (Join-Path $repo '.venv') -Force }
else { Log "NOTE: 还没有 nltk_data.zip —— 现在不下也行，跑 .\download_models.ps1 会下并解压到 .venv" }

Log "== verify =="
& $py -c "import torch, torchaudio; print('torch', torch.__version__, 'torchaudio', torchaudio.__version__, 'cuda', torch.cuda.is_available())" 2>&1 | Add-Content $log -Encoding UTF8
Log "DONE"