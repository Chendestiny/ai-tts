# yier · 一二（第三方 IP 角色参考音）

> 来源：[Boxjod/box2audio-0](https://github.com/Boxjod/box2audio-0) 的 `assets/audio/yier_self_introduction.wav`（上游仓库代码 MIT；**角色 IP 与配音归原作者 黄小B，音频仅作个人学习/试听，不要商用或公开分发**）｜建立：2026-12-26
>
> 本目录只放**音源（参考音）**；成品在同级 `output\yier\`。

| 文件 | 说明 |
|---|---|
| `yier_self_introduction.wav` | 参考音（上游原文件）：7.30 s，24 kHz 单声道 16bit，峰值 −0.4 dBFS，RMS −11.1 dBFS |
| `output\yier\yier-demo-cpu.wav` | CPU 零样本 demo 成品（7.78 s，32 kHz 单声道 16bit，峰值归一化到 −1 dBFS；原始峰值 −0.8 dBFS） |
| `output\yier\yier-demo-cpu-15s.wav` | CPU 零样本 15 秒成品（14.52 s，32 kHz 单声道 16bit，峰值归一化到 −1 dBFS；原始峰值 −0.5 dBFS），文本见下 |
| `meta.json` | 元数据 |

- **参考文本**（上游 `app.py` PRESET_VOICES）：大家好，我叫一二。听说大家都在问我，为什么叫一二？下面我来介绍一下我的来历吧。
- **合成文本**：你好呀，今天也要元气满满的哦！不管遇到什么困难，我都会一直陪着你的。
- **模型 / 设备**：GPT-SoVITS v2ProPlus · `.venv`（CPU）· `--device cpu` · seed 42 · 加载 3.99 s · 合成 44.59 s（RTF 5.73）· Whisper 回听与目标文本一致

## 复现命令

```powershell
$root = 'E:\study_project\ai-tts'; $repo = "$root\GPT-SoVITS"; $env:PYTHONIOENCODING = 'utf-8'
& "$repo\.venv\Scripts\python.exe" "$root\test\bench_tts.py" --device cpu --tag yier --runs 1 `
  --outdir "$root\output\yier" `
  --ref "$root\voices\yier\yier_self_introduction.wav" `
  --ref_text "大家好，我叫一二。听说大家都在问我，为什么叫一二？下面我来介绍一下我的来历吧。" `
  --text "你好呀，今天也要元气满满的哦！不管遇到什么困难，我都会一直陪着你的。"
```

（脚本先写 `output\yier\yier_run0.wav`；交付的 `output\yier\yier-demo-cpu.wav` 由它峰值归一化到 −1 dBFS 另存。）

## 15 秒版（`output\yier\yier-demo-cpu-15s.wav`）

- **文本（63 字）**：你好呀，我是一二！今天也要元气满满的哦！布布那个大笨蛋又睡懒觉啦，我们不理他，偷偷出去玩好不好呀？拉钩，不许告诉布布哦！嘿嘿！
- **参数**：同参考音同参考文本，CPU（`.venv`）· `--device cpu` · seed 42 · 输出 **14.52 s** · 加载 16.3 s · 合成 90.9 s（RTF 6.26）
- **Whisper 回听**：「你好呀，我是一二，今天也要人气满满的哦。伯伯那个大笨蛋又睡蓝觉了。我们不理他，偷偷出去玩好不好呀。拉钩，不许告诉伯伯哦。嘿嘿嘿。」（三处近音误听：「元气满满」→「人气满满」、「布布」→「伯伯」、「睡懒觉」→「睡蓝觉」；建议人工听一遍确认「布布」的发音）

```powershell
$root = 'E:\study_project\ai-tts'; $repo = "$root\GPT-SoVITS"; $env:PYTHONIOENCODING = 'utf-8'
& "$repo\.venv\Scripts\python.exe" "$root\test\bench_tts.py" --device cpu --tag yier15 --runs 1 `
  --outdir "$root\output\yier" `
  --ref "$root\voices\yier\yier_self_introduction.wav" `
  --ref_text "大家好，我叫一二。听说大家都在问我，为什么叫一二？下面我来介绍一下我的来历吧。" `
  --text "你好呀，我是一二！今天也要元气满满的哦！布布那个大笨蛋又睡懒觉啦，我们不理他，偷偷出去玩好不好呀？拉钩，不许告诉布布哦！嘿嘿！"
```