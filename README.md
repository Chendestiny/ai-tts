<div align="center">

# ai-tts

*GPT-SoVITS v2ProPlus TTS 工具链：**GPU / CUDA 优先**（NVIDIA 显卡实测 RTF≈1），没有 N 卡也能跑（CPU 推理，AMD 显卡可用）；零样本克隆任意角色，一条命令出语音*

[English](README.en.md) · [docs/](docs/README.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)
[![GPU / CUDA](https://img.shields.io/badge/GPU-CUDA-76B900.svg)](docs/07-GPU部署与TTS推理.md)
[![CPU 可用](https://img.shields.io/badge/CPU-%E5%8F%AF%E7%94%A8-brightgreen.svg)](docs/02-实测报告.md)
[![python ≥3.11](https://img.shields.io/badge/python-%E2%89%A53.11-blue.svg)](requirements-cpu.txt)

![ai-tts：say.cmd 生成角色语音的终端输出与布布 5 秒样例波形](docs/images/banner.png)

[快速开始](#快速开始) · [依赖与模型下载](#依赖与模型下载) · [实测结论](#实测结论) · [目录结构](#目录结构) · [许可](#许可)

</div>

---

## 快速开始

**先选路线**（实测见[实测结论](#实测结论)）：

| 路线 | 需要 | 实测 RTF | 怎么跑 |
|---|---|---|---|
| **GPU / CUDA** ✅ 优先 | 任意 NVIDIA 显卡（本机，或租一台 GPU 实例） | **≈1**（RTX 3080 Ti） | `bench_tts.py --device cuda`，部署与命令见 [docs/07](docs/07-GPU部署与TTS推理.md) |
| **CPU** ✅ 没有 N 卡时 | 任意 CPU（含 AMD 显卡无 CUDA） | 4.5–6.5 | `say.cmd 一二 "……"`（本机默认，见下） |
| DirectML ⚠️ 备用 | AMD 显卡 | 8.8 | 有高频伪影，不作成品，见 [docs/02](docs/02-实测报告.md) 第六节 |

### GPU / CUDA（优先）

有 NVIDIA 卡（本机或 GPU 实例）就走 CUDA：同一套模型、同一个 `bench_tts.py`，只差 `--device cuda`；`say.cmd` 写死 CPU，GPU 上要直接调 `bench_tts.py --device cuda --ref … --ref_text … --text … --outdir …`（`--runs 1`）。环境要求、部署步骤与实测见 [docs/07](docs/07-GPU部署与TTS推理.md)。

### CPU（没有 N 卡时）

**一条命令，不用背路径** —— 根目录 `say.cmd`（内部是 `test\say.py`）：读 `voices\voices.json` 里的参考音 + 参考文本，CPU 零样本推理、自动归一化 −1 dBFS，成品自动写 `output\<角色>\`：

```powershell
.\say.cmd 一二 "你好，我是一二，下面……"
.\say.cmd "用一二的语音说：你好，我是一二，下面……"   # 整句自然语言
.\say.cmd --list                                      # 看有哪些角色
```

- **角色**：中文名或 id 都行 —— `一二`/`yier`、`布布`/`bubu`。
- **长稿 / 选项**：`say.cmd 一二 稿子.txt`（第二个参数是 .txt/.md 文件就读整篇）；`--name xxx` 指定文件名（默认 `<角色>-cpu-<YYYYmmdd-HHMMSS>.wav`）；`--dry-run` 只解析不推理；旧写法 `--voice yier --text "…"` 也兼容。
- **新角色自动发现**：参考音放进 `voices\<名字>\`（建议同目录放 `ref.txt` 写参考音里那句话）→ `say.cmd <名字> "文本"` 直接可用，不用改代码；没给参考文本时自动 Whisper 转写（个别字可能不准）。
- **耗时**（CPU）：2.7 s 短句 ≈ 17 s；4 s ≈ 30 s；7–9 s ≈ 45–100 s；15 s ≈ 90–330 s（随负载波动）——命令要等它跑完，别中途杀进程。
- ⚠️ **不要拿 `bench_tts.py` 默认值合成角色语音**：默认 `--ref` 是晓伊、默认 `--outdir` 是 `test\out`。约定详见 [voices/README.md](voices/README.md)。

| 角色 | 音源（只读） | 成品输出 |
|---|---|---|
| 一二（`yier`） | `voices\yier\yier_self_introduction.wav` | `output\yier\yier-cpu-<时间>.wav` |
| 布布（`bubu`） | `voices\bubu\bubu_self_introduction.wav` | `output\bubu\bubu-cpu-<时间>.wav` |

通用 `bench_tts.py`（冒烟 / 换参考音 / 调参数用）：

```powershell
$root = (Get-Location).Path
$repo = "$root\GPT-SoVITS"
$env:PYTHONIOENCODING = "utf-8"

# 只加载模型冒烟（约 10–20 秒，不合成）
& "$repo\.venv\Scripts\python.exe" "$root\test\bench_tts.py" --device cpu --tag smoke --runs 0 --outdir "$root\tmp\tts_smoke"

# CPU 推理（默认 --device cpu；用 --ref / --ref_text / --text 换参考音和文本）
& "$repo\.venv\Scripts\python.exe" "$root\test\bench_tts.py" --device cpu --tag cpu --runs 1
```

> ⚠️ 若本机 `%TEMP%` 禁止写入（Permission denied），临时输出统一给 `$root\tmp\...`（已 gitignore，`say.py` 会自动用它）。
> ⚠️ 路线优先级：有 NVIDIA 卡 / GPU 实例 → CUDA（[docs/07](docs/07-GPU部署与TTS推理.md)）；没有 N 卡 → CPU（`.venv`，本机默认）；DirectML（`.venv-dml`）在真实人声参考音下有高频伪影且更慢 → 仅备用，不作成品，详见 [docs/02](docs/02-实测报告.md) 第六节。

## 依赖与模型下载

**GPT-SoVITS 源码、模型权重、Python 环境都不入库**（约 2 GB，没必要进 git）。git 只放项目自己的东西：脚本、文档、音源 `voices\` 参考音；合成成品 `output\` 在本地生成、不入库。新 clone / 换机器照下面重建：

| 依赖 | 大小 | 怎么装 | 装到哪 |
|---|---|---|---|
| GPT-SoVITS 官方源码（`RVC-Boss/GPT-SoVITS` @ `6d51ffc`） | 约 40 MB | `setup_cpu.ps1` 自动 `git clone` + `checkout`；或手动 clone | `GPT-SoVITS\` |
| CPU 推理环境 `.venv`（Python 3.11 + torch 2.8.0+cpu） | ≈ 2.5 GB | `setup_cpu.ps1`（需 git、Python 3.11、uv） | `GPT-SoVITS\.venv\` |
| v2ProPlus 模型最小集（`s1v3.ckpt`、`s2Gv2ProPlus.pth`、hubert、roberta、SV、`fast_langdetect`） | ≈ 1.35 GB | `download_models.ps1`（ModelScope，已存在自动跳过） | `GPT-SoVITS\GPT_SoVITS\pretrained_models\` |
| 中文前端 G2PWModel + nltk 数据 | ≈ 0.57 GB | `download_models.ps1` 顺带下载并解压 | `GPT_SoVITS\text\G2PWModel\`、`.venv\nltk_data` |
| Whisper 回听模型（可选，`test\asr.py`） | ≈ 0.46 GB | 首次跑 `test\asr.py` 自动下（hf-mirror） | `test\whisper_models\` |
| DirectML 备用环境 `.venv-dml`（可选） | ≈ 2.4 GB | `setup_dml.ps1` | `GPT-SoVITS\.venv-dml\` |

> 🚀 **GPU / CUDA 路线**（有 NVIDIA 卡时优先）：另建一份 CUDA 版 torch 的环境，或把这套 GPT-SoVITS 部署到 GPU 实例上（同一批模型与依赖，只是 torch 用 cu12x 版）——步骤见 [docs/07](docs/07-GPU部署与TTS推理.md)。

**从零重建 3 步**（仓库根目录；前置：git、Python 3.11、uv）：

```powershell
.\setup_cpu.ps1         # ① clone 官方源码（固定 6d51ffc）→ 建 .venv → 装 torch 2.8.0+cpu 与依赖
.\download_models.ps1   # ② 下模型 + G2PWModel + nltk_data（ModelScope，约 2 GB）并解压
.\say.cmd --list        # ③ 验证：列出角色；say.cmd 一二 "你好呀" --dry-run 检查解析（去掉 --dry-run 正式合成）
```

- 被 [.gitignore](.gitignore) 忽略的：`GPT-SoVITS\`、`test\out\`、`test\whisper_models\`、`output\*`（仅保留空目录占位 `output\.gitkeep`）、`tmp\`、`voiceforge-ai\`、`*.pth *.ckpt *.onnx *.zip *.tar.gz`、`*.log`；**`voices\` 参考音入库**。
- 模型清单、版本钉死原因、FAQ 见 [docs/03-环境搭建与复现.md](docs/03-环境搭建与复现.md)。

## 文档导航

| 文档 | 内容 |
|---|---|
| [docs/07-GPU部署与TTS推理.md](docs/07-GPU部署与TTS推理.md) | **GPU / CUDA 路线（优先）**：`bench_tts.py --device cuda`、本机 N 卡 / GPU 实例的部署步骤、实测 RTF≈1、踩坑 |
| [docs/01-交接说明.md](docs/01-交接说明.md) | **给下一个会话的交接**：现状、决策、环境、文件地图、待办、避坑 |
| [docs/02-实测报告.md](docs/02-实测报告.md) | CPU vs DirectML 实测数据；**§六：DML 伪影 → CPU 兜底的结论** |
| [docs/03-环境搭建与复现.md](docs/03-环境搭建与复现.md) | 两套 venv、模型清单、从零重建、FAQ |
| [docs/04-DirectML补丁与排错.md](docs/04-DirectML补丁与排错.md) | 【备用 · 排错参考】A 卡 5 处 monkeypatch 原理、报错对照 |
| [docs/05-选型与硬件建议.md](docs/05-选型与硬件建议.md) | 云 API 对比、三选一调研、二手显卡建议 |
| [docs/06-干音制作指南.md](docs/06-干音制作指南.md) | 干音规格、本机转码、录音/提取流程、授权红线 |
| [voices/](voices/README.md) | **音源（入库）**：`voices/` 只放参考音；`output/` 是本地合成成品目录（仓库保留空目录占位 `.gitkeep`，生成内容不入库） |

## 实测结论

| 输入 | 路线 | 总耗时 | 输出 | RTF | 备注 |
|---|---|---|---|---|---|
| 真实人声参考音 | **GPU CUDA**（RTX 3080 Ti 12GB） ✅ 优先 | 15.6 s（加载 4.7 s + 合成 10.9 s） | 9.98 s | **1.09** | `bench_tts.py --device cuda`；比 CPU 快约 6×，见 [docs/07](docs/07-GPU部署与TTS推理.md) |
| 同上 | **CPU（`.venv`）** ✅ 没有 N 卡时 | **79.8 s** | 17.66 s | **4.5** | Whisper 一字不差 → CPU 路线（`say.cmd`） |
| 同上 | DirectML（`.venv-dml`） ⚠️ | 144.1 s | 16.30 s | 8.8 | **高频伪影 → 备用，不作成品** |

- 瓶颈在 GPT 语义 Token 自回归解码；没有可用的 DirectML 社区分支，DML 靠官方代码 + `torch-directml` + 5 处 monkeypatch（`test/bench_tts.py`）；有 NVIDIA 显卡时 CUDA 是首选路线。
- 上述路线都只适合离线批量，不能实时。CPU / DirectML 数据见 [docs/02](docs/02-实测报告.md)；GPU（CUDA）数据见 [docs/07](docs/07-GPU部署与TTS推理.md)。

## 目录结构

```
ai-tts/
├── docs/                         # 01–07 文档（先看 docs/README.md）
├── voices/                       # 音源（只读）：yier / bubu + voices.json 角色登记表
├── output/                       # 本地合成成品目录（仓库保留空目录占位 .gitkeep，生成内容不入库；say.cmd 自动写入 bubu/、yier/ …）
├── say.cmd                       # 【入口】say.cmd 一二 "……" → test\say.py
├── test/                         # say.py（入口）/ bench_tts.py（推理）/ asr.py / speaker_sim.py / ref（默认晓伊参考音）
├── tmp/                          # 临时文件（不入库，%TEMP% 不可写时的替代）
├── GPT-SoVITS/                   # ❌ 不入库：官方仓库 @ 6d51ffc + .venv（CPU）/ .venv-dml（备用）+ 模型
├── setup_cpu.ps1 / download_models.ps1 / setup_dml.ps1
├── requirements-cpu*.txt
└── voiceforge-ai/                # ❌ 不入库：调研留档，可删
```

## 许可

[LICENSE](LICENSE) 为 MIT（仅覆盖本仓库脚本与文档）。GPT-SoVITS 代码为 MIT 许可；克隆真人声音需取得声音所有者授权，发布 AI 合成语音需按规定标注。一二 / 布布为第三方 IP 角色（原作者 黄小B），参考音与成品仅个人学习，不要商用或公开分发。