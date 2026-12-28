# 03 · CPU 训练（小数据验证 / 排错）

> **一句话建议**：正式微调请走 [04-GPU训练.md](./04-GPU训练.md)（NVIDIA 卡，快很多）；CPU 训练只适合**冒烟验证流程、极小数据集试跑**，7 秒音频跑多轮可能需要几十分钟到数小时，且不适合作为成品生产方案。

本文流程与 GPU 训练完全一致（同一套 `main.py prepare` / `main.py train`），只是 `--device cpu` 会禁用 fp16 / CUDA 并使用更小的默认 batch。

## 1. 准备环境与模型

```powershell
.\setup_cpu.ps1
.\download_models.ps1 -Training   # 必须 -Training：训练多了 s2Dv2ProPlus.pth 判别器
python main.py doctor              # 确认 s2Dv2ProPlus.pth 为 OK
```

Linux：

```bash
bash setup_cpu.sh
python main.py download --training
python main.py doctor
```

## 2. 准备训练数据（5 步）

1. **录音/转成 wav**：每条一句、5–10 秒，安静环境、无 BGM、无不必要混响。用 `main.py audio` 统一重采样成 32 kHz 单声道 PCM16（可选按静音切片）：

   ```powershell
   python main.py audio --input raw --outdir data/voice --slice --min-length-ms 4000
   ```

2. **生成逐句文本**：每个 wav 需要同名 `.txt`（UTF-8）。可先用 `transcribe` 转写初稿：

   ```powershell
   python main.py transcribe --data-dir data/voice --language zh --model small
   ```

   也可以手写 `.txt`（更准）。转写结果**必须人工逐条校对**。

3. **生成数据集**（文本 → 音素/BERT，音频 → HuBERT/SV/语义 Token，全走 CPU）：

   ```powershell
   python main.py prepare --data-dir data/voice --exp-name myvoice --device cpu --speaker speaker --language zh
   ```

   生成的中间产物在 `GPT-SoVITS/logs/<exp-name>/`：`2-name2text.txt`、`3-bert/`、`4-cnhubert/`、`5-wav32k/`、`6-name2semantic.tsv`、`7-sv_cn/`。
   重新准备用 `--force`（不会删 `logs_s1*` / `logs_s2*` 训练日志）。
   > 官方预处理脚本会吞掉单条异常并照常退出 0；本脚本执行完会核对各项数量，数量不足会直接报错，并提示看上面的 traceback。

4. **启动 CPU 微调**：

   ```powershell
   python main.py train --exp-name myvoice --device cpu --stage all `
     --epochs-s2 2 --epochs-s1 2 --batch-size-s2 1 --batch-size-s1 1
   ```

   - 也支持 `--data-dir data/voice` 一步完成「数据集不存在则自动 prepare」：`python main.py train --data-dir data/voice --exp-name myvoice --device cpu`。
   - 首次建议 `--dry-run` 检查配置生成：`python main.py train --exp-name myvoice --device cpu --dry-run`。

5. **用微调权重合成**：

   ```powershell
   python main.py say --device cpu --t2s-weights "<GPT 权重 .ckpt>" --vits-weights "<SoVITS 权重 .pth>" 一二 "你好，这是微调后的音色。"
   ```

   权重路径会打印在训练结束处，也记录在 `GPT-SoVITS/logs/<exp-name>/train_result.json`。

## 3. 训练说明

- 训练分两阶段：**SoVITS (s2)** 和 **GPT (s1)**，各自独立。`--stage s2` / `--stage s1` 可只跑其中一个；`all` 先 s2 再 s1。
- CPU 默认 `fp16_run=False` / `precision=32`，默认 `batch_size=1`；数据量很小（比如 10 分钟以内）也可以先跑 1–2 轮确认流程，再考虑迁到 GPU 正式训练。
- 权重输出目录：`GPT-SoVITS/SoVITS_weights_v2ProPlus/`（`.pth`）与 `GPT-SoVITS/GPT_weights_v2ProPlus/`（`.ckpt`），文件名包含实验名与 epoch/step。
- `GPT-SoVITS/` 整体在 `.gitignore` 中，**权重、日志、数据集特征都不入库**；重要权重请自行备份。
- 训练数据集与日志默认在 `GPT-SoVITS/logs/<exp-name>/`；中途查看进度看该目录下 `logs_s2_v2ProPlus/` 与 `logs_s1_v2ProPlus/`。

## 4. CPU 训练踩坑

| 现象 | 处理 |
|---|---|
| 卡在 `s1_train` / `s2_train` 不动 | 看 `GPT-SoVITS/logs/<exp>/logs_s*` 日志；CPU 训练每步很慢是正常的，先确认进程仍在占 CPU |
| 内存/时间爆炸 | 减少 epoch、确认 batch=1、只跑 `--stage s2` 或 `--stage s1`；正式训练换 GPU |
| `CUDA out of memory` 不会出现但报 CUDA 相关错误 | 确认 `--device cpu`；脚本会设置 `CUDA_VISIBLE_DEVICES=""` 隐藏显卡 |
| 少样本/1 条数据训练报错 | 先确认预处理各产物数量与输入条目一致（prepare 会校验）；s1 至少需要可用的语义 Token 序列 |
| 想跳过已有数据集 | 直接 `--exp-name` 训练；要重建加 `--rebuild-data`（配合 `--data-dir`）或 prepare 加 `--force` |