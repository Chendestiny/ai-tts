# 07 · GPU（CUDA）部署与 TTS 推理（GPT-SoVITS，`--device cuda`）

> 2026-12-27 ｜ 配套 skill：`C:\Users\Administrator\.agents\skills\cloud-tts\SKILL.md`（GPU 推理）、`gpuyun`（租 GPU 实例时用）
> 路线顺序：**GPU / CUDA 优先**（任意 NVIDIA 显卡，实测 RTF≈1）；没有 N 卡再走 CPU（见 [01-交接说明](./01-交接说明.md) / [02-实测报告](./02-实测报告.md)）。
> 本文记「在 NVIDIA GPU 上跑 ai-tts」的通用做法与实测：本机 N 卡按 §3 建 CUDA 环境即可；没有 N 卡就租一台 GPU 实例，§2–§3 以 AutoDL 实例为例（其他 GPU 云同理，只是实例连接方式不同）。

## 1. 什么时候用

- 用户说「用 GPU / CUDA 跑 TTS」「要快点」「用云上的卡生成语音」→ **不要跑本机 `say.cmd`**（它写死 `--device cpu` 且走本机 Windows `.venv`）。
- 本机 CPU 慢（RTF ≈ 6.5）；NVIDIA GPU（RTX 3080 Ti 实测）RTF ≈ 1 → 10 s 语音 ~10 s 出。
- 前提：一台有 NVIDIA 显卡的机器 —— 本机 N 卡，或租一台 GPU 实例（租用时的连接 / 开关机 / 计费见 skill `gpuyun`）。租来的实例镜像里若没有 GPT-SoVITS（下面的示例镜像 `RVC-WebUI-20260723-v2:v2` 就没有），要在数据盘上部署一份（§3）。

## 2. 示例：已部署好的 GPU 实例（AutoDL，2026-12-27 起）

| 项 | 值 |
|---|---|
| 实例 | AutoDL 按量实例，RTX 3080 Ti 12GB，¥1.08/时（连接信息 / 实例 uuid / SSH 端口见 skill `gpuyun`，不写进公开文档）。**端口与实例会变，以控制台为准** |
| 部署目录 | `/root/autodl-tmp/tts/ai-tts/`（`GPT-SoVITS/` + `voices/` + `test/bench_tts.py`） |
| Python 环境 | `/root/autodl-tmp/tts_venv`（`venv --system-site-packages` 继承镜像 conda `rvc` 的 torch 2.7.1+cu128） |
| 输出目录 | `/root/autodl-tmp/tts/out/` |
| 缓存 | `NUMBA_CACHE_DIR=/root/autodl-tmp/tts/.numba` |
| 生存期 | 在数据盘（50GB）上；**实例连续关机 15 天会被释放、盘清空** → 丢了照 §3 重部署 |

一句话运行（已部署好的 GPU 实例，每次直接跑；本机 N 卡把 ssh 部分去掉、路径换成本机 CUDA 环境即可）：

```powershell
ssh -p <port> -o BatchMode=yes root@connect.<区>.seetacloud.com "cd /root/autodl-tmp/tts/ai-tts/GPT-SoVITS && NUMBA_CACHE_DIR=/root/autodl-tmp/tts/.numba /root/autodl-tmp/tts_venv/bin/python /root/autodl-tmp/tts/ai-tts/test/bench_tts.py --device cuda --ref /root/autodl-tmp/tts/ai-tts/voices/bubu/bubu_self_introduction.wav --ref_text '大家好，我叫布布，上个视频，第二宝做了自我介绍，我也给大家做个自我介绍吧。' --text '<文本>' --outdir /root/autodl-tmp/tts/out --runs 1 --tag bubu10s"
```

- 文本带引号/中文时用 base64 heredoc 包远程脚本（gpuyun §3.3），别硬拼命令行。
- 产出 `<outdir>/<tag>_run0.wav` → scp 回本机 → 峰值归一 −1 dBFS → 存 `E:\study_project\ai-tts\output\<角色>\<角色>-gpu-<时长>s-<YYYYmmdd>.wav`（草稿可加 `-draft`）。
- `--ref_text` 必须与参考音内容一致：bubu / yier 的原文见 `voices\voices.json`。

## 3. 从零部署（换新实例 / 数据盘丢了 / 本机新装 N 卡；约 15 分钟，其中上传 ~10 分钟）

通用前提：**CUDA 版 torch**（≥2.7，`torch.cuda.is_available()` 为 True）。
- 本机 N 卡：建一份 CUDA 环境（照 [03](03-环境搭建与复现.md) 的 `.venv` 装法，把 torch 换成 `--index-url https://download.pytorch.org/whl/cu128` 的 2.8.0+cu128，其余依赖/模型同 CPU 路线）→ 直接 `bench_tts.py --device cuda`。
- 租的 GPU 实例：若镜像自带 conda 环境（如 AutoDL 的 `rvc`），可直接 `--system-site-packages` 复用它的 torch（下面的步骤就是这种）。

### 3.1 本机打包（排除 venv 与用不到的 uvr5）

```powershell
$D = "<临时目录>"
tar.exe -cf "$D\tts_repo.tar" -C "E:\study_project\ai-tts\GPT-SoVITS" --exclude ".venv" --exclude ".venv-dml" --exclude ".git" --exclude "tools/uvr5" --exclude "__pycache__" --exclude "docs" --exclude ".github" --exclude "Docker" --exclude "*.log" --exclude "*.pyc" .
tar.exe -cf "$D\tts_ai.tar" -C "E:\study_project\ai-tts" voices test\bench_tts.py
```

- `tts_repo.tar` ≈ **2.02 GB**：roberta 621MB、text/G2PW 641MB、s2G 191MB、hubert 180MB、s1v3 148MB、fast_langdetect 126MB、sv 102MB …；`tts_ai.tar` ≈ 1 MB。
- 打包 16 s；scp 约 3–4 MB/s → **~10 分钟**。可 `run_in_background` 传，同时做 3.3 装依赖。

### 3.2 上传 + 解压

```powershell
scp -P <port> -o BatchMode=yes "$D\tts_*.tar" root@connect.<区>.seetacloud.com:/root/autodl-tmp/tts/
ssh ... "cd /root/autodl-tmp/tts && mkdir -p ai-tts/GPT-SoVITS ai-tts/out && tar -xf tts_repo.tar -C ai-tts/GPT-SoVITS && tar -xf tts_ai.tar -C ai-tts"
```

### 3.3 建 venv + 装依赖（关键：别装 funasr；装完必须验 torch）

```bash
/root/miniconda3/envs/rvc/bin/python -m venv --system-site-packages /root/autodl-tmp/tts_venv
/root/autodl-tmp/tts_venv/bin/pip install --no-input --timeout 60 --retries 5 \
  "numpy<2" "librosa==0.10.2" tqdm resampy "pytorch-lightning>=2.4" "torchmetrics<=1.5" \
  cn2an pypinyin "pyopenjtalk>=0.4.1" g2p_en "transformers>=4.51,<5" "peft<0.18.0" \
  chardet psutil jieba jieba_fast split-lang "fast_langdetect>=0.3.1" wordsegment \
  ToJyutping g2pk2 ko_pron opencc-python-reimplemented x_transformers "torch-einops-utils>=0.2.6" rich
```

**装完立即验证 torch 来源**（必须是已有的 CUDA 版 torch，而不是 pip 又装进来的新版本）：

```bash
/root/autodl-tmp/tts_venv/bin/python -c "import torch, torchaudio; print(torch.__file__, torch.__version__, torchaudio.__version__, torch.cuda.is_available())"
```

若 `torch.__file__` 指向 `/root/autodl-tmp/tts_venv/...` → 按 §5 坑 1 卸掉重验。

### 3.4 冒烟 / 生成

同 §2 命令；`--runs 1` 只跑一次（`bench_tts.py` 默认 `--runs 2`）。本机 N 卡去掉 ssh 外层，直接用本机 CUDA 环境的 python 调 `bench_tts.py --device cuda …`。

## 4. 实测（RTX 3080 Ti 12GB，2026-12-27）

| 项 | 实测 |
|---|---|
| 模型加载 | 4.7–4.9 s |
| 文本 58 字（含标点）→ 音频 12.94 s | synth 8.3 s，RTF 0.643（未装 rich，走普通解码） |
| 文本 48 字 → 音频 9.98 s | synth 10.9 s，RTF 1.088 |
| 本机 CPU（参考） | 6.98 s 音频 → synth 45.1 s，RTF 6.46 |
| 结论 | GPU 约快 6 倍；整条 14 s 里 5 s 是加载 |

- 时长估算：**≈ 0.22 s/字**（含标点）→ 要 10 s 给 ~45–50 字；出结果后量 `len(audio)/sr`，偏差大就改文本重跑（一次约 10 s）。
- 产出由 `sf.write` 写成 32 kHz 单声道 PCM_16、峰值约 −0.79 dBFS → 按惯例归一到 −1 dBFS 再归档（`x * 10**(-1/20)/|x|.max()`）。
- 未装 rich 时日志有 `WARNING ... AR acceleration is unavailable; using ordinary inference: No module named 'rich'`，不影响结果。

## 5. 踩过的坑

| 症状 | 原因 / 解法 |
|---|---|
| `OSError: Could not load this library: .../torchaudio/lib/libtorchaudio.so` | venv 里被 pip 装了 torch 2.16.0+cu132，和系统已有的 torchaudio 2.7.1+cu128 不匹配 → 卸 venv 的 torch：`tts_venv/bin/pip uninstall -y torch`，删 `tts_venv/lib/python3.12/site-packages/{nvidia,triton}`，再验 `torch.__file__` 指回原有 CUDA 环境 |
| pip 开始下 `torch-2.16.0 ... (547 MB)` 并回溯 | 装了 funasr（它拖 umap 等，回溯时重解析 torch）→ **别装 funasr**；见到回溯立刻 kill 改精简清单 |
| `ModuleNotFoundError: No module named 'x_transformers'` | `module/models.py → f5_tts → x_transformers...RotaryEmbedding` 是必需依赖：`pip install x_transformers "torch-einops-utils>=0.2.6"`（装完再验 torch 来源） |
| `fast_langdetect` 找不到模型 | 模型在仓库 `GPT_SoVITS/pretrained_models/fast_langdetect/`（`lid.176.bin` 126MB）→ 必须随 tar 一起上传 |
| pip `ReadTimeoutError`（aliyun 镜像） | 加 `--timeout 60 --retries 5` 重试 |
| 想用 `say.cmd` / `say.py` | 写死 `--device cpu` + 本机 `.venv` 路径 → GPU 上直接调 `bench_tts.py --device cuda` |
| ssh 命令行里中文/引号被 PowerShell 吞 | 远程脚本用 base64 heredoc（gpuyun §3.3） |

## 6. 复盘与后续

- 首次总耗时 ~25 分钟：上传 2 GB ≈ 10 min（硬成本）+ 装依赖与两次 torch 返工 ≈ 8 min + 看代码/量体积 ≈ 4 min + 合成 16 s + 下载归一化 ≈ 1 min。
- 环境就绪后：**加载 5 s + 合成 ~10 s，1 分钟内出结果**（含 ssh + 下载 + 归一化）。
- 环境随实例走：数据盘清空就照 §3 重来；想长期保留可把 `tts_venv` 打包回本地，或直接用自带 GPT-SoVITS 的镜像。