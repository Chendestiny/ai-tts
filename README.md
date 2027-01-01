<div align="center">

# ai-tts

*GPT-SoVITS v2ProPlus 语音工具链：CPU / CUDA 推理、零样本角色音色、CPU/GPU 微调，统一入口一条命令出语音*

[English](README.en.md) · [docs/](docs/README.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)
[![GPU / CUDA](https://img.shields.io/badge/GPU-CUDA-76B900.svg)](docs/02-GPU推理.md)
[![CPU 可用](https://img.shields.io/badge/CPU-%E5%8F%AF%E7%94%A8-brightgreen.svg)](docs/01-CPU推理.md)
[![python ≥3.11](https://img.shields.io/badge/python-%E2%89%A53.11-blue.svg)](requirements-cpu.txt)

![ai-tts：say.cmd 生成角色语音的终端输出与布布 5 秒样例波形](docs/images/banner.png)

[快速开始](#快速开始) · [统一入口](#统一入口) · [依赖与模型下载](#依赖与模型下载) · [微调训练](#微调训练) · [实测结论](#实测结论) · [文档](#文档) · [目录结构](#目录结构) · [许可](#许可)

</div>

---

## 快速开始

| 路线 | 需要 | 怎么跑 | 说明 |
|---|---|---|---|
| **云 API（本人声音优先）** | MiniMax API Key + 实名 | 按 [docs/08](docs/08-MiniMax音色复刻与T2A.md) 上传干音 → 复刻 → T2A | 2027-01-01 起**小D本人声音/知识口播统一用 MiniMax 复刻**（`speech-2.8-hd`，3–4 s/30s 稿，SV 0.90，英文/情绪可用）；GPT-SoVITS 保留给萌系角色与离线 |
| **GPU / CUDA**（萌系/离线优先） | NVIDIA 显卡，或租用的 GPU 实例 | `.\setup_gpu.ps1` → `.\download_models.ps1` → `.\say.cmd --device cuda 一二 "你好"` | 实测 RTF≈1.1，见 [docs/02](docs/02-GPU推理.md) |
| **CPU**（兜底） | 任意 CPU（含 AMD 显卡无 CUDA） | `.\setup_cpu.ps1` → `.\download_models.ps1` → `.\say.cmd 一二 "你好"` | 干净无伪影；RTF≈4.5–6.5，见 [docs/01](docs/01-CPU推理.md) |
| DirectML（备用） | AMD 显卡 | `.\setup_dml.ps1`，然后 `bench_tts.py --device dml` | 真实干音有高频伪影，不作成品，见 [docs/06](docs/06-DirectML备用与排错.md) |

### CPU 快速开始

```powershell
# 仓库根目录；前置：git、Python 3.11、uv（Windows）
.\setup_cpu.ps1          # clone 官方源码到 GPT-SoVITS/，建 .venv（torch 2.8.0+cpu）
.\download_models.ps1    # 下载 v2ProPlus 模型与前端资源（约 2 GB）
.\say.cmd 一二 "你好，我是一二，下面……"
.\say.cmd --list         # 看有哪些角色
```

### GPU 快速开始

```powershell
# Windows（NVIDIA 显卡）
.\setup_gpu.ps1          # 建 .venv-gpu（torch 2.8.0+cu128）
.\download_models.ps1    # 只推理可去掉 -Training；要微调加 -Training
.\say.cmd --device cuda 一二 "你好，我是一二"
```

```bash
# Linux / GPU 实例
bash setup_gpu.sh
python main.py download --training
python main.py say --device cuda 一二 "你好，我是一二"
```

- 角色名写中文或 id 都行：`一二`/`yier`、`布布`/`bubu`；音源在 `voices/<角色>/`，成品写 `output/<角色>/<角色>-<cpu|gpu>-<时间>.wav`（32 kHz 单声道 16bit，峰值归一化到 −1 dBFS）。
- 新角色不用改代码：参考音放进 `voices/<名字>/`，建议同目录放 `ref.txt`（参考音逐字文本）；`say.cmd 名字 "文本"` 即可。
- 长稿：`say.cmd 一二 稿子.txt`；只检查解析：`say.cmd 一二 "测试" --dry-run`；指定文件名：`--name`。

## 统一入口

`main.py` 是跨平台的统一入口；Windows 下另有 `say.cmd`（合成）与 `train.cmd`（训练）两个短包装。它会自动选择 `GPT-SoVITS/.venv`（CPU）或 `.venv-gpu`（CUDA）。

| 命令 | 作用 |
|---|---|
| `python main.py say 一二 "你好"` | 零样本合成（默认 CPU；加 `--device cuda` 走 GPU） |
| `python main.py list` | 列出可用角色 |
| `python main.py doctor` | 检查环境 / 模型 / 设备 / 角色 |
| `python main.py audio --input raw --outdir data/voice --slice` | 干音转 32 kHz 单声道 + 按静音切片 |
| `python main.py transcribe --data-dir data/voice` | 批量语音转写，生成逐句 `.txt` |
| `python main.py prepare --data-dir data/voice --exp-name myvoice` | 生成 GPT-SoVITS 训练数据集 |
| `python main.py train --exp-name myvoice --device gpu` | 微调（CPU / GPU 共用一套参数） |
| `python main.py download --training` | 下载模型（`--training` 含训练判别器 `s2Dv2ProPlus.pth`） |

## 依赖与模型下载

**`GPT-SoVITS/` 官方源码、venv、预训练模型、训练权重都不入 git**；仓库里该目录只保留 `.gitkeep` 与 `PLACEHOLDER.md` 占位说明。克隆后运行一次 setup 脚本即可自动下载重建：

| 依赖 | 大小（约） | 怎么装 | 位置 |
|---|---|---|---|
| GPT-SoVITS 官方源码（`RVC-Boss/GPT-SoVITS` @ `6d51ffc`） | 40 MB | `setup_cpu.ps1` / `setup_gpu.ps1` / `setup_gpu.sh` 自动 clone | `GPT-SoVITS/` |
| CPU 环境 `.venv`（Python 3.11 + torch 2.8.0+cpu） | 2.5 GB | `setup_cpu.ps1` / `setup_cpu.sh` | `GPT-SoVITS/.venv/` |
| CUDA 环境 `.venv-gpu`（Python 3.11 + torch 2.8.0+cu128） | 4–6 GB | `setup_gpu.ps1` / `setup_gpu.sh` | `GPT-SoVITS/.venv-gpu/` |
| v2ProPlus 最小模型集 + G2PWModel + nltk_data | 2 GB | `download_models.py` / `download_models.ps1`（已存在自动跳过） | `GPT-SoVITS/GPT_SoVITS/pretrained_models/` 等 |
| 训练判别器 `s2Dv2ProPlus.pth`（仅微调需要） | 120 MB | `python main.py download --training`（Windows：`download_models.ps1 -Training`） | `GPT-SoVITS/GPT_SoVITS/pretrained_models/v2Pro/` |
| Whisper 转写模型（可选） | 约 0.5 GB | 首次运行 `main.py transcribe` 自动下载 | `test/whisper_models/`（已忽略） |

- 需要忽略的生成物：`GPT-SoVITS/` 内容、venv、模型权重、`data/`、`tmp/`、`test/out/`、`test/whisper_models/`、`output/*`（仅保留 `output/.gitkeep`）等，规则见 [.gitignore](.gitignore)。
- 版本钉死原因、依赖替换（`pyopenjtalk-plus`、`jieba_fast` 垫片等）与 FAQ 见 [docs/01](docs/01-CPU推理.md) 与 [docs/02](docs/02-GPU推理.md)。

## 微调训练

CPU 与 GPU 使用同一套脚本和数据集格式；**正式微调建议 NVIDIA GPU（显存 6–8 GB 起）**，CPU 只建议小数据冒烟验证。

```bash
# ① 音频规范化 + 切片（可选）  →  ② 转写初稿并人工校对（每个 wav 配同名 .txt）
python main.py audio --input raw --outdir data/voice --slice
python main.py transcribe --data-dir data/voice --language zh --model small
# ③ 一键训练（数据集不存在会自动 prepare；也可拆开：prepare → train）
python main.py train --data-dir data/voice --exp-name myvoice --device gpu
```

- 预处理产物在 `GPT-SoVITS/logs/<exp-name>/`（`2-name2text.txt`、`3-bert/`、`4-cnhubert/`、`5-wav32k/`、`6-name2semantic.tsv`、`7-sv_cn/`）。
- 权重输出到 `GPT-SoVITS/SoVITS_weights_v2ProPlus/*.pth` 与 `GPT-SoVITS/GPT_weights_v2ProPlus/*.ckpt`，最新路径记录在 `logs/<exp-name>/train_result.json`。
- 推理时可指定权重：`python main.py say --device cuda --t2s-weights <ckpt> --vits-weights <pth> 一二 "测试"`。
- 详细步骤与参数：[docs/03-CPU训练.md](docs/03-CPU训练.md) · [docs/04-GPU训练.md](docs/04-GPU训练.md) · 干音规范 [docs/05-干音制作指南.md](docs/05-干音制作指南.md)。

## 实测结论

| 输入 | 路线 | 耗时 | 输出 | RTF | 备注 |
|---|---|---|---|---|---|
| 真实人声参考音 | **GPU CUDA**（RTX 3080 Ti 12GB） | 加载 4.7 s + 合成 10.9 s | 9.98 s | **≈1.09** | 首选；比 CPU 快约 6× |
| 同上 | **CPU**（6C12T） | 约 30–80 s（短句） | 17.66 s（另一轮） | **≈4.5** | 干净无伪影，无 N 卡时用 |
| 同上 | DirectML（RX 6750 GRE 10GB） | 更长 | — | ≈8.8 | **高频伪影，仅备用** |

更多数据与选型/二手显卡建议见 [docs/07-选型与实测.md](docs/07-选型与实测.md)。

## 文档

| 文档 | 内容 |
|---|---|
| [docs/01-CPU推理.md](docs/01-CPU推理.md) | CPU 环境、模型下载、`say.cmd` / `main.py say`、`bench_tts.py`、排错 |
| [docs/02-GPU推理.md](docs/02-GPU推理.md) | CUDA 环境、Windows/Linux/云端 GPU 推理、OOM 与常见问题 |
| [docs/03-CPU训练.md](docs/03-CPU训练.md) | CPU 小数据训练验证、数据准备 5 步、权重使用 |
| [docs/04-GPU训练.md](docs/04-GPU训练.md) | GPU 正式微调：参数、显存、云端流程、产物与推理 |
| [docs/05-干音制作指南.md](docs/05-干音制作指南.md) | 干音标准、转码切片、转写、参考音选择、合规红线 |
| [docs/06-DirectML备用与排错.md](docs/06-DirectML备用与排错.md) | AMD 显卡 DirectML 备用方案、5 处补丁、已知限制 |
| [docs/07-选型与实测.md](docs/07-选型与实测.md) | 实测数据、方案对比、云 API 成本、二手显卡避坑 |
| [voices/README.md](voices/README.md) | 音源目录约定、角色登记、`say.cmd` 用法 |

## 目录结构

```text
ai-tts/
├── main.py                       # 统一入口：say / audio / transcribe / prepare / train / download / doctor / list
├── say.cmd / train.cmd           # Windows 短包装
├── setup_cpu.ps1 / setup_cpu.sh  # CPU 环境（.venv）
├── setup_gpu.ps1 / setup_gpu.sh  # NVIDIA CUDA 环境（.venv-gpu）
├── setup_dml.ps1                 # DirectML 备用环境（.venv-dml，可选）
├── download_models.py / download_models.ps1
├── requirements-cpu.txt / requirements-cpu2.txt / requirements-gpu.txt
├── scripts/                      # prepare_audio / transcribe / prepare_dataset / train / doctor
├── test/                         # say.py / bench_tts.py / asr.py / speaker_sim.py / check_dml.py / ref
├── voices/                       # 音源（入库）：yier / bubu + voices.json + README.md
├── output/                       # 合成成品目录（仅保留 .gitkeep；生成内容不入库）
├── docs/                         # 01–07 文档与图片
├── GPT-SoVITS/                   # 仅占位（PLACEHOLDER.md + .gitkeep）；源码/模型/venv/权重不入库
└── LICENSE / README.md / README.en.md / CONTRIBUTING.md
```

## 许可

[LICENSE](LICENSE) 为 MIT（仅覆盖本仓库脚本与文档）。GPT-SoVITS 代码为 MIT 许可；克隆真人声音需取得声音所有者授权，发布 AI 合成语音需按规定标注。一二 / 布布为第三方 IP 角色（原作者 黄小B），参考音与成品仅个人学习，不要商用或公开分发。