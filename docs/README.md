# 文档索引

> GPT-SoVITS v2ProPlus TTS 工具链：**GPU / CUDA 优先，CPU 兜底**；零样本合成 + v2ProPlus 微调。
> 2027-01-01 起：**本人声音讲解/英文/情绪口播统一改用 MiniMax 云 API 复刻**（见 `08`）；本仓库 GPT-SoVITS 保留给萌系角色（一二/布布等）与离线/私有化备选。

## 按任务找文档

| 我想…… | 看这篇 |
|---|---|
| **用云 API 复刻本人音色 / 不搭环境直接出讲解稿（当前推荐）** | [08-MiniMax音色复刻与T2A.md](./08-MiniMax音色复刻与T2A.md) |
| 没有 NVIDIA 卡，跑通 CPU 推理 / 合成语音 | [01-CPU推理.md](./01-CPU推理.md) |
| 有 NVIDIA 卡或 GPU 实例，跑 CUDA 推理（更快） | [02-GPU推理.md](./02-GPU推理.md) |
| 用 CPU 做小数据训练验证 / 排错 | [03-CPU训练.md](./03-CPU训练.md) |
| 用 GPU 正式微调专属音色（推荐） | [04-GPU训练.md](./04-GPU训练.md) |
| 准备参考音 / 训练干音、转写、切片、授权 | [05-干音制作指南.md](./05-干音制作指南.md) |
| 只有 AMD 显卡、想了解 DirectML 备用方案与排错 | [06-DirectML备用与排错.md](./06-DirectML备用与排错.md) |
| 看实测数据、方案与硬件选型建议 | [07-选型与实测.md](./07-选型与实测.md) |

## 入口速查（仓库根目录）

| 命令 | 作用 |
|---|---|
| `python main.py say 一二 "你好"` / `.\say.cmd 一二 "你好"` | 零样本合成（默认 CPU） |
| `python main.py say --device cuda 一二 "你好"` | GPU 零样本合成（需先建 CUDA 环境） |
| `python main.py list` | 列出可用角色 |
| `python main.py doctor` | 检查环境 / 模型 / 设备 / 角色 |
| `python main.py audio --input raw --outdir data/voice --slice` | 干音转 32k 单声道 + 切片 |
| `python main.py transcribe --data-dir data/voice` | 批量语音转写，生成逐句 `.txt` |
| `python main.py prepare --data-dir data/voice --exp-name myvoice` | 生成微调数据集 |
| `python main.py train --exp-name myvoice --device gpu` | 微调（CPU / GPU） |
| `python main.py download --training` | 下载模型（加 `--training` 含训练判别器） |

其他入口：[README.md](../README.md)（项目首页）· [voices/README.md](../voices/README.md)（音源与角色）· [GPT-SoVITS/PLACEHOLDER.md](../GPT-SoVITS/PLACEHOLDER.md)（第三方源码占位说明）。