# bubu · 布布（第三方 IP 角色参考音）

> 来源：[Boxjod/box2audio-0](https://github.com/Boxjod/box2audio-0) 的 `assets/audio/bubu_self_introduction.wav`（上游仓库代码 MIT；**角色 IP 与配音归原作者 黄小B，音频仅作个人学习/试听，不要商用或公开分发**）｜建立：2026-12-26
>
> 本目录只放**音源（参考音）**；成品在同级 `output\bubu\`。

| 文件 | 说明 |
|---|---|
| `bubu_self_introduction.wav` | 参考音（上游原文件）：7.00 s，24 kHz 单声道 16bit，峰值 −0.4 dBFS，RMS −12.5 dBFS |
| `output\bubu\bubu-demo-cpu.wav` | CPU 零样本 demo 成品（6.98 s，32 kHz 单声道 16bit，峰值归一化到 −1 dBFS；原始峰值 −1.1 dBFS） |
| `output\bubu\bubu-demo-cpu-15s.wav` | CPU 零样本 15 秒成品（15.20 s，32 kHz 单声道 16bit，峰值归一化到 −1 dBFS；原始峰值 −0.8 dBFS），文本见下 |
| `output\bubu\bubu-sample-cpu-5s.wav` | CPU 零样本 5 秒试听样（5.66 s，`say.cmd` 生成）：文本「你好呀，我是布布！今天也要开开心心的哦！要乖乖的哦！」 |
| `meta.json` | 元数据 |

- **参考文本**（上游 `app.py` PRESET_VOICES）：大家好，我叫布布，上个视频，第二宝做了自我介绍，我也给大家做个自我介绍吧。
- **合成文本**：你好呀，今天也要元气满满的哦！不管遇到什么困难，我都会一直陪着你的。
- **模型 / 设备**：GPT-SoVITS v2ProPlus · `.venv`（CPU）· `--device cpu` · seed 42 · 加载 3.81 s · 合成 45.09 s（RTF 6.46）· Whisper 回听：「也好呀，今天也要人气满满的哦，不管遇到什么困难，我都会一直陪着你的。」（两处近音误听，需人工听一遍确认）

## 复现命令

```powershell
$root = 'E:\study_project\ai-tts'; $repo = "$root\GPT-SoVITS"; $env:PYTHONIOENCODING = 'utf-8'
& "$repo\.venv\Scripts\python.exe" "$root\test\bench_tts.py" --device cpu --tag bubu --runs 1 `
  --outdir "$root\output\bubu" `
  --ref "$root\voices\bubu\bubu_self_introduction.wav" `
  --ref_text "大家好，我叫布布，上个视频，第二宝做了自我介绍，我也给大家做个自我介绍吧。" `
  --text "你好呀，今天也要元气满满的哦！不管遇到什么困难，我都会一直陪着你的。"
```

（脚本先写 `output\bubu\bubu_run0.wav`；交付的 `output\bubu\bubu-demo-cpu.wav` 由它峰值归一化到 −1 dBFS 另存。）

## 15 秒版（`output\bubu\bubu-demo-cpu-15s.wav`）

- **文本（71 字）**：你好呀，我是布布！今天有没有好好吃饭呀？不管发生什么事，你都要记得，布布会一直陪在你身边的哦！来，拉钩钩，不许不开心啦！每天都要开开心心的哦！
- **参数**：同参考音同参考文本，CPU（`.venv`）· `--device cpu` · seed 42 · 输出 **15.20 s** · 合成耗时随机器负载波动较大（本次 332 s，当时有其它 CPU 任务并行）
- **Whisper 回听**：「也好呀，我是布布。今天有没有好好吃饭呀？不管发生什么事，你都要记得，布布会一直陪在你身边的哦。来，拉勾勾，不许不开心啊，每天都要开开心心的哦。」（首字「你好呀」被听成「也好呀」是此参考音/口音下 Whisper 的固定误听，上一版 7 s demo 同样如此；其余基本一致）

```powershell
$root = 'E:\study_project\ai-tts'; $repo = "$root\GPT-SoVITS"; $env:PYTHONIOENCODING = 'utf-8'
& "$repo\.venv\Scripts\python.exe" "$root\test\bench_tts.py" --device cpu --tag bubu15 --runs 1 `
  --outdir "$root\output\bubu" `
  --ref "$root\voices\bubu\bubu_self_introduction.wav" `
  --ref_text "大家好，我叫布布，上个视频，第二宝做了自我介绍，我也给大家做个自我介绍吧。" `
  --text "你好呀，我是布布！今天有没有好好吃饭呀？不管发生什么事，你都要记得，布布会一直陪在你身边的哦！来，拉钩钩，不许不开心啦！每天都要开开心心的哦！"
```