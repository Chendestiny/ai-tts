# voices · 音源与角色登记（只放参考音）

> 音源（输入）在 `voices/`；成品在 `output/`（生成内容不入库，仓库只保留 `output/.gitkeep`）。

## 快速生成

```powershell
.\say.cmd 一二 "你好，我是一二，下面……"
.\say.cmd "用一二的语音说：你好，我是一二，下面……"   # 整句自然语言
.\say.cmd --list                                      # 看有哪些角色
```

- 角色可写中文名或 id：`一二`/`yier`、`布布`/`bubu`。
- 成品写 `output/<角色>/<角色>-cpu-<时间>.wav`（GPU 为 `-gpu-`），32 kHz 单声道 16bit，峰值归一化到 −1 dBFS。
- 长稿：`say.cmd 一二 稿子.txt`；指定文件名：`--name`。

## 加新角色（不用改代码）

1. 新建 `voices/<名字>/`，放入参考音 wav（推荐 5–10 秒、干净单声道），可配 `meta.json` 指定 `reference.file`；有多个 wav 时可用 `--ref-file` 指定。
2. 放一个 `ref.txt`，内容为参考音里逐字一致的那句话（没有时脚本会自动 Whisper 转写，可能有个别错字）。
3. 运行 `say.cmd <名字> "文本"` 即可。

也可以在 `voices/voices.json` 里显式登记（参考音、参考文本、备选参考音 `ref_alts`、微调权重 `t2s_weights` / `vits_weights`）。

## 目录约定

```text
voices/
├── voices.json          # 角色登记表
├── README.md            # 本说明
├── yier/                # 一二：参考音 + meta.json + README.md
└── bubu/                # 布布：同上
```

- **音源（输入）**：`voices/<角色>/`，只读不改。
- **成品（输出）**：`output/<角色>/`，默认命名 `<角色>-<cpu|gpu>-<YYYYmmdd-HHMMSS>.wav`（`say.cmd`/`main.py say` 生成；`bench_tts.py` 默认写 `test/out`，自行指定 `--outdir`）。
- **临时试验**：仓库 `tmp/`（已 gitignore）。
- ⚠️ 直接调用 `test/bench_tts.py` 时默认 `--ref` 是 `test/ref/ref_xiaoyi.wav`、`--outdir` 是 `test/out`，合成角色语音请显式传 `--ref` / `--ref_text` / `--outdir`（或直接用 `main.py say`）。

```powershell
# 示例：用布布参考音生成一句（显式指定音源和输出目录）
python main.py say 布布 "大家好，我是布布。"
```

## 版权提示

- `yier` / `bubu` 为第三方 IP 角色，参考音来自公开上游仓库，**仅作个人学习 / 试听**，不要商用或公开分发；对外使用需取得原作者授权。
- 新增真人声音前，请确认是本人声音或已获得书面授权；详见 [docs/05-干音制作指南.md](../docs/05-干音制作指南.md)。