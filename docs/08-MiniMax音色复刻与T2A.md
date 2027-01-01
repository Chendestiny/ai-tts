# 08 · MiniMax 音色复刻与 T2A（云 API）

> 适用：**本人声音讲解 / 知识口播 / 需要英文或情绪表演 / 不想开 GPU**。
> 本项目口径（2027-01-01）：**小迪本人声音统一用 MiniMax 复刻**；GPT-SoVITS 保留给一二/布布等萌系角色与离线场景。

## 1. 为什么本人音色改用 MiniMax

同一份 100 字讲解稿（30s 样音）实测：

| 路线 | 生成耗时 | 原始时长 | 后处理时长 | 与本干音 SV 余弦 | 英文/中英混播 | 情绪 |
|---|---|---:|---:|---:|---|---|
| 本地 GPT-SoVITS v2 微调（云 GPU） | 约半分钟（含加载） | 30.52 s | 27.15 s | 0.748 | ❌ 英文音素缺失，容易读坏 | 中 |
| MiniMax 复刻 `speech-2.8-hd` | **3–4 s**（30 s 稿） | 29.07 s(speed 1.1) | 29.07 s（需 loudnorm） | **0.898–0.907** | ✅ 中英混播/纯英文正常（0.85–0.86） | ✅ `emotion` + 语气词标签 |

结论：自部署 GPT-SoVITS 中文可用、离线 0 成本，但音色相似度、英文、情绪、出稿速度都被 MiniMax 拉开；**本人声音不再走自部署，统一 MiniMax**。GPT-SoVITS 仍是萌系角色（一二/布布/噜噜/奶龙）和离线备选的主力。

## 2. 费用与关键规则

- 复刻/上传/试听接口本身**不收 9.9 元**；**首次用该 `voice_id` 调 T2A 时一次性扣 9.9 元**（音色解锁费），之后同音色只按字符计费。
- 合成单价：`speech-2.8-hd` **3.5 元/万字符**，`speech-2.8-turbo` **2 元/万字符**；10 分钟口播约 2000–2500 字 → 约 0.7–0.9 元/条（hd）。30 s 稿约 180 字符 → 约 0.06 元。
- 复刻出的音色初始为**临时音色**；**7 天（168h）内**没有在正式 T2A 中用过会被系统删除。正式调用一次即激活并保留。
- 调 `/v1/voice_clone` 前，MiniMax 账号需完成个人/企业实名认证。
- API Key 只放环境变量 / 本地 `.env.local`（gitignore），**不入库、不回显**。

## 3. 三个接口（国内站 `https://api.minimax.cn`）

> 新 platform.minimax.cn 文档的 URL **不带 `?GroupId=`**；旧 minimaxi 文档才带。

| 步骤 | 方法与路径 | 说明 |
|---|---|---|
| 上传复刻音频 | `POST /v1/files/upload`（multipart） | Header `Authorization: Bearer <key>`；表单 `purpose=voice_clone` + `file`；支持 m4a/mp3/wav，**10 s–5 min，≤20 MB**；返回 `file.file_id` |
| 快速复刻 | `POST /v1/voice_clone`（JSON） | `file_id`（int）、`voice_id`（8–256 位、首字母英文、字母数字 `-_`、结尾非 `-_`）、`model`（如 `speech-2.8-hd`）；可选 `clone_prompt:{prompt_audio:<file_id>,prompt_text:"<对应文本>"}`（音频 <8 s，可增强相似度）、`text`（试听文本，≤1000 字符，只按字符计费，不激活音色）、`need_noise_reduction`/`need_volume_normalization`/`aigc_watermark` |
| 正式合成 | `POST /v1/t2a_v2`（JSON） | `model`、`text`（<10000 字符）、`stream:false`、`voice_setting:{voice_id,speed,vol,pitch,emotion}`、`audio_setting:{sample_rate:32000,bitrate:128000,format:"wav",channel:1}`、`output_format:"hex"`（默认）或 `"url"`（24h） |
| 查账号音色 | `POST /v1/get_voice`（JSON） | body `{"voice_type":"voice_cloning"}`；快速复刻音色**正式 T2A 一次后**才会出现在列表里 |

文本特性：
- 停顿：`<#0.3#>`（文本里直接写，`speed` 可选 1.0–1.2；30 s 稿实测 1.1 左右最顺）。
- 情绪：`voice_setting.emotion`，如 `happy`；`speech-2.8-hd/turbo` 还支持语气词标签 `(laughs)` `(sighs)` `(breath)` `(emm)` `(coughs)` 等。
- 英文/多语种：`language_boost` 可填 `auto` / `Chinese` / `English`（不传通常也会自动处理中英混播）。
- 返回检查：`base_resp.status_code == 0` 才算成功；`data.audio` 是 hex，按字节解码就是 wav。

## 4. 完整调用示例（Python）

```python
import os, binascii, requests

HOST = os.environ.get("MINIMAX_API_HOST", "https://api.minimax.cn").rstrip("/")
KEY = os.environ["MINIMAX_API_KEY"]          # 不要写死在代码里
H = {"Authorization": f"Bearer {KEY}"}

# 1) 上传干音（本次 xiaodi 用 63 s 的 成长建议-B.m4a 直接克隆）
with open("sample.m4a", "rb") as f:
    up = requests.post(
        f"{HOST}/v1/files/upload",
        headers=H,
        data={"purpose": "voice_clone"},
        files={"file": ("sample.m4a", f, "application/octet-stream")},
        timeout=180,
    ).json()
assert up["base_resp"]["status_code"] == 0, up
file_id = up["file"]["file_id"]

# 2) 创建复刻音色（voice_id 自己起，8–256 位、首字母英文）
clone = requests.post(
    f"{HOST}/v1/voice_clone",
    headers={**H, "Content-Type": "application/json"},
    json={
        "file_id": int(file_id),
        "voice_id": "myvoice20270101",
        "model": "speech-2.8-hd",
        "need_noise_reduction": False,
        "need_volume_normalization": False,
        "aigc_watermark": False,
    },
    timeout=240,
).json()
assert clone["base_resp"]["status_code"] == 0, clone

# 3) 正式合成（首次调用会扣 9.9 元音色解锁费）
resp = requests.post(
    f"{HOST}/v1/t2a_v2",
    headers={**H, "Content-Type": "application/json"},
    json={
        "model": "speech-2.8-hd",
        "text": "大家好，我是小迪。今天聊聊 AI 的三个新变化。",
        "stream": False,
        "voice_setting": {"voice_id": "myvoice20270101", "speed": 1.1, "vol": 1.0, "pitch": 0},
        "audio_setting": {"sample_rate": 32000, "bitrate": 128000, "format": "wav", "channel": 1},
        "output_format": "hex",
    },
    timeout=300,
).json()
assert resp["base_resp"]["status_code"] == 0, resp
wav = binascii.unhexlify(resp["data"]["audio"])
open("out.wav", "wb").write(wav)

# 4) 确认音色已入库
voices = requests.post(
    f"{HOST}/v1/get_voice",
    headers={**H, "Content-Type": "application/json"},
    json={"voice_type": "voice_cloning"},
    timeout=60,
).json()
print(voices.get("voice_cloning"))
```

## 5. 后处理（必做）

MiniMax 原始 wav 的音量明显偏小（实测 30 s 稿 RMS −22～−23 dB、约 −20 LUFS），直接进剪辑会比其他素材小声。必须做响度后处理，与 GPT-SoVITS 版同链：

```powershell
ffmpeg -y -i out.wav -af "highpass=f=90,equalizer=f=260:t=q:w=1.0:g=-3,equalizer=f=1200:t=q:w=1.2:g=1.5,equalizer=f=2800:t=q:w=1.2:g=4.5,equalizer=f=5200:t=q:w=1.4:g=3.5,acompressor=threshold=0.08:ratio=2.0:attack=8:release=150,loudnorm=I=-16:TP=-1.5:LRA=11" -ar 32000 -ac 1 -c:a pcm_s16le out_final.wav
```

- 结果目标：峰值约 −1.4 dBFS、RMS 约 −17.7 dB、重心约 2.1 kHz（中文讲解）。
- 情绪/英文稿只想拉音量时，可简化为 `highpass=f=90,loudnorm=I=-16:TP=-1.5:LRA=11`。
- 实测 29 s 稿后处理后约 25 处句间停顿、中位 0.28 s；要更紧凑可在文本加 `<#0#>`、把 speed 提到 1.15–1.2，或再做静音裁剪。

## 6. 常见坑

| 症状 | 处理 |
|---|---|
| 刚复刻完 `/v1/get_voice` 查不到 | 正常：快速复刻音色要先正式 T2A 一次才入库；`voice_clone` 里的试听不激活 |
| 花了 9.9 元但控制台“资产”看不到音色 | 9.9 是**消费**不是余额；音色是 API 资源，用 `/v1/get_voice?voice_type=voice_cloning` 查，voice_id 留在账号名下即可直接调用 |
| `base_resp.status_code != 0` | 把完整 JSON 打出来看 `status_msg`；先核对 key/host（`MINIMAX_API_HOST`、`MINIMAX_API_KEY`）、是否实名、`file_id` 是否有效 |
| 音色过 7 天消失 | 复刻后 168 h 内没有正式 T2A 调用；重新上传克隆并在 7 天内调用一次 |
| 输出太小/听感虚 | 未做后处理，按 §5 跑 ffmpeg loudnorm −16 LUFS |
| 英文/缩写读错 | 用 `speech-2.8-hd`，必要时设 `language_boost:"auto"`；专有名词可用括号内拼音/音标兜底 |
| 句间停顿偏碎/偏长 | 用 `<#0.3#>` 精确控制停顿；整体语速用 `speed` 调 |

## 7. 本项目落地位置

- 复刻样本：私有仓 `ai-voice-private\tts\assets\raw\成长建议-B.m4a`（63.38 s）
- 个人音色：`voice_id` 与全部实测记录见私有仓 `ai-voice-private\tts\docs\voice-test-notes.md` §五（公开仓不写具体 voice_id）
- 复用脚本：`ai-voice-private\tts\tools\minimax\{minimax_api.py, run_t2a.ps1, analyze_wav.py}`
- 账号分工：小D玩转AI（本人）= MiniMax；小D的二创日常（萌系角色）= c③ GPT-SoVITS / 本地 `say.cmd`
