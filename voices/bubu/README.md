# bubu · 布布（第三方 IP 角色参考音）

> 来源：[Boxjod/box2audio-0](https://github.com/Boxjod/box2audio-0) 的 `assets/audio/bubu_self_introduction.wav`。
> 上游仓库代码为 MIT；**角色 IP 与配音归原作者 黄小B，音频仅作个人学习/试听，不要商用或公开分发**。
>
> 本目录只放音源（参考音）与元数据；成品写到 `output/bubu/`（不入 git）。

| 文件 | 说明 |
|---|---|
| `bubu_self_introduction.wav` | 参考音：7.00 s，24 kHz 单声道 16bit，峰值 −0.4 dBFS，RMS −12.5 dBFS |
| `meta.json` | 元数据（来源、参考文本、示例参数） |

- **参考文本**：大家好，我叫布布，上个视频，第二宝做了自我介绍，我也给大家做个自我介绍吧。
- **使用方式**：

```powershell
.\say.cmd 布布 "你好呀，我是布布！今天也要开开心心的哦！"
```

或直接用参数指定角色：

```powershell
python main.py say --device cpu --voice bubu --text "你好呀，我是布布！今天也要开开心心的哦！"
```

- **许可**：角色 IP 归原作者黄小B 所有；本目录音频仅用于个人学习/试听，不商用、不公开分发。