# yier · 一二（第三方 IP 角色参考音）

> 来源：[Boxjod/box2audio-0](https://github.com/Boxjod/box2audio-0) 的 `assets/audio/yier_self_introduction.wav`。
> 上游仓库代码为 MIT；**角色 IP 与配音归原作者 黄小B，音频仅作个人学习/试听，不要商用或公开分发**。
>
> 本目录只放音源（参考音）与元数据；成品写到 `output/yier/`（不入 git）。

| 文件 | 说明 |
|---|---|
| `yier_self_introduction.wav` | 参考音：7.30 s，24 kHz 单声道 16bit，峰值 −0.4 dBFS，RMS −11.1 dBFS |
| `meta.json` | 元数据（来源、参考文本、示例参数） |

- **参考文本**：大家好，我叫一二。听说大家都在问我，为什么叫一二？下面我来介绍一下我的来历吧。
- **使用方式**：

```powershell
.\say.cmd 一二 "你好呀，今天也要元气满满的哦！"
```

或直接用参数指定角色：

```powershell
python main.py say --device cpu --voice yier --text "你好呀，今天也要元气满满的哦！"
```

- **许可**：角色 IP 归原作者黄小B 所有；本目录音频仅用于个人学习/试听，不商用、不公开分发。