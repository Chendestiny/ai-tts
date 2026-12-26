# 文档索引

> GPT-SoVITS 可爱风 TTS · 本机（AMD RX 6750 GRE，无 CUDA）实测与私有化部署环境
> 位置：`E:\study_project\ai-tts` ｜ 最后更新：2026-12-27

## ⚡ 任务入口速查

| 用户说（原话大意） | 直接做什么 |
|---|---|
| 「用**一二 / 布布**（或任意 `voices\<名字>\` 新角色）的语音生成：『……』」 | 一条命令：`E:\study_project\ai-tts\say.cmd 一二 "……"`（或整句 `say.cmd "用一二的语音说：……"`；`say.cmd --list` 看角色）→ 成品自动写 `output\<角色>\<角色>-cpu-<时间>.wav` |
| 换参考音 / 调参数 / 新角色试听 | `test\bench_tts.py --device cpu --ref … --ref_text … --text … --outdir "$root\tmp\…"`（**别用默认 ref，那是晓伊**） |
| 「用**算力云 / GPU** 生成语音」（已开机 AutoDL 实例） | **别跑本机 `say.cmd`**（写死 CPU）→ 照 [07](07-算力云GPU部署与TTS推理.md) §2 在实例上跑 `bench_tts.py --device cuda`，skill `cloud-tts` |
| 重装环境 / 换机器 / 排错 | `setup_cpu.ps1`（自动 clone 官方源码 @ `6d51ffc` + 建 `.venv`）→ `download_models.ps1`（下模型）→ `say.cmd --list` |

## 文档

| 文档 | 内容 | 什么时候看 |
|---|---|---|
| [01-交接说明.md](./01-交接说明.md) | **给下一个会话的交接**：现状、决策、环境、文件地图、待办、避坑 | 接手第一份看这个 |
| [02-实测报告.md](./02-实测报告.md) | CPU vs DirectML 实测数据；§六：真实人声下 DML 有伪影 → 改用 CPU | 想知道性能 / 为什么 DML 只做备用 |
| [03-环境搭建与复现.md](./03-环境搭建与复现.md) | 两套 venv、依赖锁定、模型清单、从零重建、FAQ | 要重装 / 重建 / 换机器 |
| [04-DirectML补丁与排错.md](./04-DirectML补丁与排错.md) | 【备用 · 排错参考】A 卡 5 处 monkeypatch 原理、报错对照 | 排查 DirectML 报错 |
| [05-选型与硬件建议.md](./05-选型与硬件建议.md) | 云 API 对比、三选一、二手显卡建议 | 重新评估方案或买卡 |
| [06-干音制作指南.md](./06-干音制作指南.md) | 干音规格、本机转码、录音/提取、零样本与微调用法、授权红线 | 准备参考音 / 数据集前必看 |
| [07-算力云GPU部署与TTS推理.md](./07-算力云GPU部署与TTS推理.md) | **算力云 GPU 跑同一套 ai-tts**：实例上的部署结构、从零部署（tar→scp→venv→pip）、`bench_tts.py --device cuda` 命令、实测（RTF≈1，快 6 倍）、torch 2.16 顶包等踩坑 | 用户说「利用算力云生成」 / 换实例 / 环境坏了 |

其他入口：[README.md](../README.md)（项目首页）· [voices/README.md](../voices/README.md)（音源）· `output/`（成品目录，仓库仅保留空目录占位 `.gitkeep`，生成内容不入库）· [say.cmd](../say.cmd) → [test/say.py](../test/say.py) · [test/bench_tts.py](../test/bench_tts.py)

> 翻唱 / 人声分离 / 伴奏等音乐内容在 [`E:\study_project\ai-cover`](../../ai-cover/README.md)（[文档索引](../../ai-cover/docs/README.md)）。