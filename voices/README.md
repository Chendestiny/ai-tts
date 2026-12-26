# voices · 声音档案索引（只放音源）

> 位置：`E:\study_project\ai-tts\voices\`（音源 / 输入）｜成品在 `E:\study_project\ai-tts\output\` ｜ 更新：2026-12-27

## ⚡ 一句话生成（推荐；新会话 / 新 Agent 直接用）

```powershell
E:\study_project\ai-tts\say.cmd 一二 "你好，我是一二，下面……"
E:\study_project\ai-tts\say.cmd "用一二的语音说：你好，我是一二，下面……"   # 整句也行
E:\study_project\ai-tts\say.cmd --list                                      # 看有哪些角色
```

- 角色写中文名或 id：`一二`/`yier`、`布布`/`bubu` → 自动读 [voices.json](./voices.json)（参考音 + 参考文本）→ 写 `output\<角色>\<角色>-cpu-<时间>.wav`（自动归一化 −1 dBFS）。长稿 `say.cmd 一二 稿子.txt`，`--name` 指定文件名。
- **加新角色不用改代码**：参考音放进 `voices\<名字>\`（单个 wav，或文件名带 `ref`；多个 wav 用 `--ref-file` 选），再放一个 `ref.txt` 写参考音里那句话（不放会自动 Whisper 转写，可能有个别错字）→ `say.cmd <名字> "文本"` 直接可用。
- 耗时（CPU）：2.7 s 短句 ≈ 17 s；4 s 短句 ≈ 30 s；7–9 s ≈ 45–100 s；15 s ≈ 90–330 s（随机器负载波动）。

| 目录 | 角色 | 参考音（输入） | 成品（输出，在 `output/`） | 来源 / 备注 |
|---|---|---|---|---|
| [yier/](./yier/README.md) | 一二（第三方 IP 角色） | `yier_self_introduction.wav`（7.30 s，24 kHz） | `output/yier/yier-demo-cpu.wav`（7.78 s）、`output/yier/yier-demo-cpu-15s.wav`（14.52 s） | 上游 [Boxjod/box2audio-0](https://github.com/Boxjod/box2audio-0) `assets/audio/`；仅个人学习 |
| [bubu/](./bubu/README.md) | 布布（第三方 IP 角色） | `bubu_self_introduction.wav`（7.00 s，24 kHz） | `output/bubu/bubu-demo-cpu.wav`（6.98 s）、`output/bubu/bubu-demo-cpu-15s.wav`（15.20 s）、`output/bubu/bubu-sample-cpu-5s.wav`（5.66 s） | 同上；仅个人学习 |

> 一二 / 布布：仓库代码是 MIT，但角色 IP 与配音版权归原作者 黄小B 所有，音频**仅作个人学习 / 试听**，不要商用、不要公开分发；要用于对外内容请先取得授权。

- 需要更稳、更像本人的音色 → 改用 5–10 s 干净干音做参考音，或走微调（见 [docs/06-干音制作指南.md](../docs/06-干音制作指南.md)）。

## 目录约定：音源 / 成品分开

```
E:\study_project\ai-tts\
├── voices\<角色>\      # 音源（输入，只读）：参考音 + README.md + meta.json，不放成品
└── output\<角色>\      # 成品（输出）：<角色>-demo-cpu-<说明>.wav（连同 bench_<tag>.json 等记录）
```

- **音源（输入）**：`voices\<角色>\`
  - 布布：`voices\bubu\bubu_self_introduction.wav`
  - 一二：`voices\yier\yier_self_introduction.wav`
- **成品（输出）**：`output\<角色>\`，命名 `<角色>-cpu-<YYYYmmdd-HHMMSS>.wav`（`say.cmd` 默认）或 `<角色>-demo-cpu-<说明>.wav`；文本与参数记在对应 `voices\<角色>\README.md`。
- **临时试验**：仓库 `tmp\<任务名>\`（已 gitignore；本机 `%TEMP%` 不可写，`say.py` 会自动用它）。
- **最省事**：用根目录 `say.cmd <角色> "文本"`（读本目录 `voices.json`，或自动发现 `voices\<名字>\`，自动写 `output\<角色>\` 并归一化）。
- ⚠️ `test\bench_tts.py` 的默认值**不是**上面的目录：`--ref` 默认 `test\ref\ref_xiaoyi.wav`、`--outdir` 默认 `test\out`。合成时必须显式传 `--ref`（音源）、`--ref_text`（对应文本）、`--outdir "$root\output\<角色>"`，否则会写错目录 / 用错音色。

```powershell
# 示例：生成布布 —— 音源读 voices\bubu，成品写 output\bubu
$root = 'E:\study_project\ai-tts'; $repo = "$root\GPT-SoVITS"; $env:PYTHONIOENCODING = 'utf-8'
& "$repo\.venv\Scripts\python.exe" "$root\test\bench_tts.py" --device cpu --tag bubu --runs 1 `
  --outdir "$root\output\bubu" `
  --ref "$root\voices\bubu\bubu_self_introduction.wav" `
  --ref_text "大家好，我叫布布，上个视频，第二宝做了自我介绍，我也给大家做个自我介绍吧。" `
  --text "<要说的文本>"
```