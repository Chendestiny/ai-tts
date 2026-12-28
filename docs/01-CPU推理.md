# 01 · CPU 推理（零样本合成）

适合：没有 NVIDIA 显卡（或只是偶尔合成、看重零成本）的机器。CPU 路线干净、无高频伪影，但速度较慢（RTF≈4.5–6.5）。

## 1. 装环境

Windows（PowerShell，仓库根目录；前置：git、Python 3.11、[uv](https://docs.astral.sh/uv/)）：

```powershell
.\setup_cpu.ps1        # clone 官方源码 @ 6d51ffc → GPT-SoVITS/，建 .venv（torch 2.8.0+cpu）
.\download_models.ps1  # 下载 v2ProPlus 推理模型 + 前端资源（约 2 GB，已存在自动跳过）
.\say.cmd --list       # 验证：列出角色
```

Linux：

```bash
bash setup_cpu.sh
python main.py download
python main.py list
```

脚本做了什么：

- `GPT-SoVITS/`：clone 官方仓库并 checkout 到固定 commit（第三方源码不入 git，仓库里只留占位说明）。
- `.venv`：Python 3.11 + `torch==2.8.0` / `torchaudio==2.8.0`（CPU 源）+ `requirements-cpu.txt`；补装 `pyopenjtalk-plus`、`opencc`、`jieba`、`resampy`、`onnxruntime`；用 `jieba` 给 `jieba_fast` 做垫片。
- 模型：`s1v3.ckpt`、`v2Pro/s2Gv2ProPlus.pth`、`sv/pretrained_eres2netv2w24s4ep4.ckpt`、`chinese-hubert-base`、`chinese-roberta-wwm-ext-large`、`fast_langdetect/lid.176.ftz`、`G2PWModel.zip`、`nltk_data.zip`（解压到 `.venv/nltk_data`）。

检查当前状态：`python main.py doctor`。

## 2. 合成语音

```powershell
.\say.cmd 一二 "你好，我是一二，下面……"
.\say.cmd "用一二的语音说：你好，我是一二，下面……"   # 整句自然语言
.\say.cmd 一二 稿子.txt                              # 第二个参数是 .txt/.md 文件就读整篇
.\say.cmd --list                                     # 看有哪些角色
.\say.cmd 一二 "测试一下" --dry-run                   # 只解析角色/音源/输出路径
```

也可以直接走统一入口（Windows / Linux 通用）：

```bash
python main.py say 一二 "你好，我是一二"
python main.py say --voice yier --text "你好，我是一二"
python main.py say 一二 "测试" --name my-demo --seed 42
```

输出：

- 角色音源只读 `voices/<角色>/`；成品写 `output/<角色>/<角色>-cpu-<YYYYmmdd-HHMMSS>.wav`（`--name` 可指定文件名）。
- 格式：32 kHz / 单声道 / 16 bit，峰值归一化到 −1 dBFS。
- 生成内容不入 git；`output/` 只保留空目录占位 `.gitkeep`。

### 常用选项

| 参数 | 说明 |
|---|---|
| `--device cpu` | 默认 CPU；加 `cuda` / `gpu` 可切 GPU（见 [02-GPU推理.md](./02-GPU推理.md)） |
| `--alt A2` | 使用 `voices.json` 里登记的备选参考音（如 `ref_alts`） |
| `--ref-file xxx.wav` | 目录里有多个参考音时指定用哪个 |
| `--text-file xxx.txt` | 从 UTF-8 文本文件读整篇 |
| `--t2s-weights` / `--vits-weights` | 使用微调后的 GPT `.ckpt` / SoVITS `.pth` 权重；也可在 `voices.json` 角色条目里登记 `t2s_weights` / `vits_weights` |
| `--keep-raw` | 保留未归一化的原始输出 `<name>.raw.wav` |
| `--seed` | 随机种子（默认 42） |

### 角色来源

1. `voices/voices.json` 登记的条目（自带 `yier` 一二、`bubu` 布布）；
2. `voices/<名字>/` 下放参考音即可自动发现（未登记也生效）：推荐一个目录一个参考音，并放一个 `ref.txt`（逐字一致的参考文本）；没给参考文本时会自动用 Whisper 转写，可能有个别错字。

> 扩展音源目录（可选）：设置环境变量 `AI_TTS_VOICES_DIRS`（多个用系统路径分隔符隔开），结构同 `voices/`。

## 3. 直接调用 bench_tts.py（换参考音 / 调参数 / 复现基准）

```powershell
$root = (Get-Location).Path
$repo = "$root\GPT-SoVITS"
$env:PYTHONIOENCODING = "utf-8"

# 只加载模型冒烟（约 10–20 秒，不合成）
& "$repo\.venv\Scripts\python.exe" "$root\test\bench_tts.py" --device cpu --tag smoke --runs 0 --outdir "$root\tmp\tts_smoke"

# CPU 合成（--runs 1 只看单次）
& "$repo\.venv\Scripts\python.exe" "$root\test\bench_tts.py" --device cpu --tag cpu --runs 1 `
  --ref "$root\voices\yier\yier_self_introduction.wav" `
  --ref_text "大家好，我叫一二。听说大家都在问我，为什么叫一二？下面我来介绍一下我的来历吧。" `
  --text "你好呀，今天也要元气满满的哦！" `
  --outdir "$root\output\yier"
```

Linux 把解释器换成 `$repo/.venv/bin/python` 即可；也可以直接 `python main.py say ...`，由 `main.py` 自动选择 `.venv`。

- `bench_tts.py` 默认 `--ref` 是 `test/ref/ref_xiaoyi.wav`、默认 `--outdir` 是 `test/out`，**不要依赖默认值合成角色语音**。
- 支持 `--temperature` / `--top_k` / `--top_p` / `--seed` / `--version` / `--t2s-weights` / `--vits-weights` / `--is-half`（CUDA）。
- 耗时参考（CPU）：2.7 s 短句 ≈ 17 s；4 s ≈ 30 s；7–9 s ≈ 45–100 s；15 s ≈ 90–330 s，随机器负载波动。命令需等它跑完。

## 4. 排错速查

| 现象 | 处理 |
|---|---|
| `No module named text` / `feature_extractor` | 不要手动单独跑官方 `prepare_datasets` 脚本；用 `python main.py prepare ...`（会设置 `PYTHONPATH`） |
| `Missing ffmpeg` / 预处理找不到 ffmpeg | Windows 需要 PATH 里能直接找到 `ffmpeg.exe`（不是只有 `.cmd` 包装器）；Linux 安装 `ffmpeg` |
| `torch.jit.script` 相关报错 / 版本不匹配 | torch 被升级了：重装 `torch==2.8.0 torchaudio==2.8.0`（CPU 源），不要用最新版 |
| `%TEMP%` 不可写 / Permission denied | `say.py` 会自动退到仓库 `tmp/`；`bench_tts.py` 可手动把 `--outdir` 指到 `tmp/` |
| 想换更轻/更快的模型 | 先用零样本；效果不够再走 [04-GPU训练.md](./04-GPU训练.md) 微调 |
| AMD 显卡想用 DirectML | 见 [06-DirectML备用与排错.md](./06-DirectML备用与排错.md)（备用，有高频伪影风险） |