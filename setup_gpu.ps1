# 一键搭建 Windows + NVIDIA 显卡的 CUDA 推理/训练环境（GPT-SoVITS 官方源码 + .venv-gpu）
# 用法（仓库根目录）：.\setup_gpu.ps1
#   可调参数：-TorchIndexUrl https://download.pytorch.org/whl/cu128  -TorchVersion 2.8.0  -Python 3.11
#   1) 缺 GPT-SoVITS\ 时：git clone 官方仓库并 checkout 到验证过的 commit（第三方源码不入库）
#   2) 缺 GPT-SoVITS\.venv-gpu 时：建 venv，装 CUDA 版 torch/torchaudio + 依赖；已存在则跳过
# 前置：NVIDIA 显卡驱动、git、Python 3.11、uv（https://docs.astral.sh/uv/）。日志写到 setup-gpu.log
param(
    [string]$TorchIndexUrl = 'https://download.pytorch.org/whl/cu128',
    [string]$TorchVersion = '2.8.0',
    [string]$PythonVersion = '3.11'
)
$ErrorActionPreference = 'Continue'
$root = if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }
$repo = Join-Path $root 'GPT-SoVITS'
$log = Join-Path $root 'setup-gpu.log'
$upstream = 'https://github.com/RVC-Boss/GPT-SoVITS.git'
$upstreamCommit = '6d51ffceafbf240145619af4c92408a6e54b7924'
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
    Log "ERROR: $repo 已存在但不是完整的 GPT-SoVITS（缺 webui.py）"
    Write-Host "ERROR: $repo 已存在但不完整，请手动处理"
    exit 1
} else {
    Log "skip clone: $repo 已存在"
}

$py = Join-Path $repo '.venv-gpu\Scripts\python.exe'
if (Test-Path $py) {
    Log "skip venv: $py 已存在（要重建请先删掉 GPT-SoVITS\.venv-gpu）"
    Write-Host "已存在 $py，CUDA 环境无需重建。下一步：.\download_models.ps1 下载模型"
    exit 0
}

Set-Location $repo
Log "== create venv (Python $PythonVersion) =="
& $uv venv --python $PythonVersion .venv-gpu 2>&1 | Add-Content $log -Encoding UTF8
if (-not (Test-Path $py)) { Write-Host "ERROR: 创建 venv 失败，见 $log"; exit 1 }

Log "== install CUDA torch $TorchVersion from $TorchIndexUrl =="
& $uv pip install --python $py "torch==$TorchVersion" "torchaudio==$TorchVersion" --index-url $TorchIndexUrl 2>&1 | Add-Content $log -Encoding UTF8
Log "torch exit=$LASTEXITCODE"

Log "== install requirements-gpu.txt =="
$reqFile = Join-Path $root 'requirements-gpu.txt'
if (-not (Test-Path $reqFile)) {
    Write-Host "ERROR: 找不到 $reqFile"
    exit 1
}
& $uv pip install --python $py -r $reqFile 2>&1 | Add-Content $log -Encoding UTF8
Log "requirements exit=$LASTEXITCODE"

Log "== patch packages: pyopenjtalk-plus / opencc wheel / jieba / resampy / onnxruntime =="
& $uv pip install --python $py pyopenjtalk-plus opencc jieba resampy onnxruntime 2>&1 | Add-Content $log -Encoding UTF8

Log "== re-pin CUDA torch（防止 requirements 把 torch 换成 CPU 版或升级版） =="
& $uv pip install --python $py "torch==$TorchVersion" "torchaudio==$TorchVersion" --index-url $TorchIndexUrl 2>&1 | Add-Content $log -Encoding UTF8

Log "== jieba_fast 垫片 =="
$sp = Join-Path $repo '.venv-gpu\Lib\site-packages'
Set-Content -Path (Join-Path $sp 'jieba_fast.py') -Value "import sys`nimport jieba as _jieba`nsys.modules[__name__] = _jieba`n" -Encoding ASCII

Log "== nltk_data（如果已下载 zip） =="
if (Test-Path (Join-Path $root 'nltk_data.zip')) {
    if (-not (Test-Path (Join-Path $repo '.venv-gpu\nltk_data'))) {
        Expand-Archive -Path (Join-Path $root 'nltk_data.zip') -DestinationPath (Join-Path $repo '.venv-gpu') -Force
    }
} else {
    Log "NOTE: 还没有 nltk_data.zip —— 跑 .\download_models.ps1 会下载并解压"
}

Log "== verify =="
& $py -c "import torch, torchaudio; print('torch', torch.__version__, 'torchaudio', torchaudio.__version__, 'cuda_build', torch.version.cuda, 'cuda_available', torch.cuda.is_available()); print('device', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')" 2>&1 | Tee-Object -FilePath $log -Append
Log "DONE"
Write-Host "CUDA 环境就绪。下一步：.\download_models.ps1 -Training（微调需要；只推理可去掉 -Training）"