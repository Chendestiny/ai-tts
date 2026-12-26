# 下载 v2ProPlus 最小集模型 + 前端资源（ModelScope 源）——详见 README「📦 依赖与模型下载」与 docs/03
# 用法（在仓库根目录）：.\download_models.ps1
# 前置：先跑过 .\setup_cpu.ps1（负责 clone GPT-SoVITS\ 与建 .venv）。已下载的（>100KB）会自动跳过，可重复执行。
# 下载清单：s1v3.ckpt、v2Pro/s2Gv2ProPlus.pth、chinese-hubert-base、chinese-roberta-wwm-ext-large、
#           sv/pretrained_eres2netv2w24s4ep4.ckpt（v2ProPlus 必须）、fast_langdetect/lid.176.ftz、
#           G2PWModel.zip（解压到 GPT_SoVITS\text\）、nltk_data.zip（解压到 .venv\）
$ErrorActionPreference = 'Continue'
$root = if ($PSScriptRoot) { $PSScriptRoot } else { 'E:\study_project\ai-tts' }
$repo = Join-Path $root 'GPT-SoVITS'
$base = 'https://www.modelscope.cn/models/XXXXRT/GPT-SoVITS-Pretrained/resolve/master/'
$log = Join-Path $root 'download-models.log'
function Log($m) { Add-Content -Path $log -Value ("[" + (Get-Date -Format 'HH:mm:ss') + "] " + $m) -Encoding UTF8 }

function Get-File($rel, $dest) {
    $dir = Split-Path $dest -Parent
    if (-not (Test-Path $dir)) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }
    if ((Test-Path $dest) -and ((Get-Item $dest).Length -gt 100000)) { Log "skip $rel"; return }
    Log "start $rel"
    & curl.exe -sSL --retry 3 --retry-delay 2 -o $dest ($base + $rel) 2>$null
    Log "done $rel exit=$LASTEXITCODE size=$((Get-Item $dest -ErrorAction SilentlyContinue).Length)"
}

$pm = Join-Path $repo 'GPT_SoVITS\pretrained_models'
Get-File 'pretrained_models/s1v3.ckpt' (Join-Path $pm 's1v3.ckpt')
Get-File 'pretrained_models/v2Pro/s2Gv2ProPlus.pth' (Join-Path $pm 'v2Pro\s2Gv2ProPlus.pth')
Get-File 'pretrained_models/sv/pretrained_eres2netv2w24s4ep4.ckpt' (Join-Path $pm 'sv\pretrained_eres2netv2w24s4ep4.ckpt')
foreach ($f in 'config.json','preprocessor_config.json','pytorch_model.bin') {
    Get-File "pretrained_models/chinese-hubert-base/$f" (Join-Path $pm "chinese-hubert-base\$f")
}
foreach ($f in 'config.json','pytorch_model.bin','tokenizer.json') {
    Get-File "pretrained_models/chinese-roberta-wwm-ext-large/$f" (Join-Path $pm "chinese-roberta-wwm-ext-large\$f")
}
Get-File 'pretrained_models/fast_langdetect/lid.176.ftz' (Join-Path $pm 'fast_langdetect\lid.176.ftz')

# 前端资源（zips，下载到仓库根目录后解压）
$gz = Join-Path $root 'G2PWModel.zip'
Get-File 'G2PWModel.zip' $gz
if (-not (Test-Path (Join-Path $repo 'GPT_SoVITS\text\G2PWModel\g2pW.onnx'))) {
    Log "extract G2PWModel"
    Expand-Archive -Path $gz -DestinationPath (Join-Path $repo 'GPT_SoVITS\text') -Force
    Log "G2PW extracted: " + ((Get-ChildItem (Join-Path $repo 'GPT_SoVITS\text\G2PWModel') -ErrorAction SilentlyContinue | Select-Object -First 3 | ForEach-Object Name) -join ',')
} else { Log "skip extract G2PWModel（已解压）" }
$nz = Join-Path $root 'nltk_data.zip'
Get-File 'nltk_data.zip' $nz
if ((Test-Path $nz) -and ((Get-Item $nz).Length -gt 100000)) {
    $venvDir = Join-Path $repo '.venv'
    if ((Test-Path $venvDir) -and -not (Test-Path (Join-Path $venvDir 'nltk_data'))) {
        Log "extract nltk_data -> .venv"
        Expand-Archive -Path $nz -DestinationPath $venvDir -Force
    } elseif (Test-Path (Join-Path $venvDir 'nltk_data')) { Log "skip extract nltk_data（已解压）" }
    else { Log "NOTE: 没有 .venv，先跑 .\setup_cpu.ps1 再重跑本脚本解压 nltk_data" }
}
Log "ALL DONE"