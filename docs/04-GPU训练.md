# 04 · GPU 训练（推荐）

适合：想给某个声音做专属微调（通常 1 分钟以上干净干音起），在 NVIDIA 显卡（6–8 GB 显存起）或按量 GPU 实例上跑。流程与 CPU 一致，只是 `--device cuda` 使用 CUDA 环境（`.venv-gpu`）与混合精度。

## 1. 准备 CUDA 环境与训练底模

Windows：

```powershell
.\setup_gpu.ps1
.\download_models.ps1 -Training    # 训练必须 -Training（多下 s2Dv2ProPlus.pth）
python main.py doctor               # torch CUDA=True、s2Dv2ProPlus.pth=OK
```

Linux / 云端 GPU：

```bash
bash setup_gpu.sh
python main.py download --training
python main.py doctor
```

> 训练权重需要：`s1v3.ckpt`、`v2Pro/s2Gv2ProPlus.pth`、`v2Pro/s2Dv2ProPlus.pth`、BERT、HuBERT、SV、G2PWModel、nltk_data。缺哪个 `doctor` 会标 `MISS`。

## 2. 准备数据

完整录音规范见 [05-干音制作指南.md](./05-干音制作指南.md)。最短流程：

```powershell
# ① 原始录音 → 32k 单声道 wav（可自动按静音切片）
python main.py audio --input raw --outdir data/voice --slice --min-length-ms 4000
# ② 可选：Whisper 转写初稿 → data/voice/<stem>.txt（必须人工校对）
python main.py transcribe --data-dir data/voice --language zh --model small
# ③ 准备 GPT-SoVITS 数据集（CPU 也能跑，GPU 可选 --device cuda 加速 BERT/语义编码）
python main.py prepare --data-dir data/voice --exp-name myvoice --device cuda
```

- 也可以不用 `transcribe`，自己给每个 wav 写同名 `.txt`（UTF-8）；或用 `--list-file` 传 `wav路径|说话人|语言|文本` 格式的 `.list`。
- 建议数据量：**至少 1 分钟干净语音**，5–20 分钟效果更稳；单条 3–10 秒，文本与录音逐字一致。
- 数据太少（如 1 条）只适合跑通流程，不要期待音色效果。
- 重新准备数据集加 `--force`（保留 `logs_s1*` / `logs_s2*` 训练日志）。

## 3. 开始 GPU 微调

最简单的做法（数据集不存在会自动先 prepare）：

```powershell
python main.py train --data-dir data/voice --exp-name myvoice --device gpu
```

或分两步（推荐先看 dry-run 配置）：

```powershell
python main.py prepare --data-dir data/voice --exp-name myvoice --device cuda
python main.py train --exp-name myvoice --device gpu --dry-run   # 只写配置，不训练
python main.py train --exp-name myvoice --device gpu             # 正式训练
```

> **实测（2026-12-31，RTX 3080 Ti 12GB，32 条切片 / 166.26 s 真实人声）**：`prepare` 4 步共 ≈50 s；SoVITS 8 轮 ≈1 分钟（25 step/轮，权重 `myvoice_e1_s25.pth … e8_s200.pth`）；GPT 12 轮 69 s（24 batch）。整套 `prepare → train` ≈ 3 分钟（不含模型下载/转写）。微调后同一 100 字稿：原始 29.5–30.9 s（零样本 38.4 s），原始峰值 −5.5～−6.1 dBFS；**偶发整句漏字（同一 seed 可复现，换 seed 即可）**，每句都要 ASR 回听核对。

> **云端准备（本机仓库只传了部分文件时）**：云端 `ai-tts` 目录需要 `main.py`、`scripts/`、`test/bench_tts.py`，以及 `transcribe` 用到的 `faster-whisper`（`pip install faster-whisper`，ModelScope 下不到 `s2Dv2ProPlus.pth` 时单独下到 `GPT-SoVITS/GPT_SoVITS/pretrained_models/v2Pro/`）。转写初稿错字/漏字多，32 段切片 ≠ 24 句原稿时按原稿拼音对齐回写同名 `.txt` 再 `prepare --force`。

常用参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--device` | `auto`（有 CUDA 用 GPU） | 也可写 `gpu` / `cuda` / `cpu` |
| `--gpu` | `0` | 多卡机器选择卡号；等价于设置 `CUDA_VISIBLE_DEVICES` |
| `--stage` | `all` | `s2` 只训练 SoVITS；`s1` 只训练 GPT；`all` 两个都跑 |
| `--epochs-s2` / `--epochs-s1` | `8` / `12` | 数据少可减到 2–4；数据多可增加 |
| `--batch-size-s2` / `--batch-size-s1` | GPU `4` / CPU `1` | 显存不足（OOM）就减到 2 或 1 |
| `--save-every-s2` / `--save-every-s1` | `1` | 每几轮保存一次带 epoch 的推理权重 |
| `--grad-ckpt` | 关 | SoVITS 开梯度检查点，省显存、略慢 |
| `--rebuild-data` | 关 | 配合 `--data-dir` 强制重建数据集 |
| `--dry-run` | 关 | 只校验并生成 `train_s2.json` / `train_s1.yaml` |

- GPU 默认 `fp16_run=True` / `precision=16-mixed`；CPU 自动切 32 位并降默认 batch。
- 训练轮数默认偏保守；先用默认跑一遍，听效果后再决定加轮数或调 `--text-low-lr-rate`（默认 0.4）。
- 若显存 8 GB：建议 `--batch-size-s2 2 --batch-size-s1 2`，仍 OOM 就加 `--grad-ckpt` 并减到 1。

## 4. 训练产物与推理

训练完成后：

- `GPT-SoVITS/SoVITS_weights_v2ProPlus/<exp>_e*_s*.pth`（SoVITS 权重）
- `GPT-SoVITS/GPT_weights_v2ProPlus/<exp>-e*.ckpt`（GPT 权重）
- `GPT-SoVITS/logs/<exp>/train_result.json`（记录最新权重相对路径与超参）
- 训练日志：`GPT-SoVITS/logs/<exp>/logs_s2_v2ProPlus/`、`logs_s1_v2ProPlus/`

用微调权重合成：

```powershell
# 把权重路径换成 train_result.json 里记录的 vits_weights / t2s_weights
python main.py say --device cuda `
  --t2s-weights "GPT-SoVITS/GPT_weights_v2ProPlus/myvoice-e12.ckpt" `
  --vits-weights "GPT-SoVITS/SoVITS_weights_v2ProPlus/myvoice_e8_s500.pth" `
  一二 "你好，这是我的微调音色。"
```

或在 `voices/<角色>/` 的 `voices.json` 条目里登记 `t2s_weights` / `vits_weights`（相对仓库根或所属仓库根），之后可直接 `say.cmd <角色> "文本"`。

> `GPT-SoVITS/` 及其中的权重、日志都不入 git。训练完请把 `SoVITS_weights_v2ProPlus/`、`GPT_weights_v2ProPlus/` 里需要的权重备份到自己的私有位置（不要提交到公开仓库）。

## 5. 云端 GPU 实例

1. 按平台说明连接实例，克隆本仓库，安装 git / Python 3.11（或使用平台已有环境）；进入仓库根目录运行 `bash setup_gpu.sh`。
2. 上传或克隆自己的数据到 `data/voice/`（或录制/生成后运行 `audio` + `transcribe`）。
3. 运行 `python main.py download --training`（若与旧实例共用磁盘可跳过已有模型）。
4. 用 `tmux` / `nohup` 跑训练，避免 SSH 断开中断：

   ```bash
   nohup python main.py train --data-dir data/voice --exp-name myvoice --device gpu > train.log 2>&1 &
   tail -f train.log
   ```

5. 训练完用 `scp` / 平台下载把权重与 `train_result.json` 拉回本机（只需 `SoVITS_weights_v2ProPlus/` 与 `GPT_weights_v2ProPlus/` 里对应文件；如果本机要直接推理，也放到本机 `GPT-SoVITS/` 同名目录）。
6. **及时关机/释放实例**：按量计费的 GPU 空转也计费；确认权重下载完成、日志保存后再关。

## 6. 常见问题

| 现象 | 处理 |
|---|---|
| 启动即报缺 `s2Dv2ProPlus.pth` | 运行 `python main.py download --training`（Windows 可 `.\download_models.ps1 -Training`） |
| OOM | 减小 batch、`--grad-ckpt`；确认没有其他进程占显存；`nvidia-smi` 查看 |
| 训练 loss 异常 / 效果不像 | 先检查文本是否逐字对应、音频是否干净；数据太少；可先只训练 s2 或 s1 对比；reference 微调不等于零样本参考音 |
| 声音有杂音/机械感 | 检查干音质量与采样率；看是否用了 `--is-half`（训练默认混合精度一般可接受）；换干净数据重训 |
| 只想先跑通流程 | 先 `--dry-run`；再用 1–2 条数据 + `--epochs-s2 1 --epochs-s1 1 --stage s2` 做冒烟 |
| `ModuleNotFoundError: No module named 'tools'` | `scripts/train.py` 启动子进程时没把 GPT-SoVITS 根目录加进 `PYTHONPATH`（2026-12-31 已修）；旧版可手动 `PYTHONPATH=<仓库>/GPT-SoVITS` 或直接 `cd GPT-SoVITS && python -s GPT_SoVITS/s2_train.py --config …` |
| 训练到第一个 checkpoint 报 `FileNotFoundError: logs/<exp>/logs_s2_v2ProPlus/G_25.pth` | 上游 `s2_train/s1_train` 不会自建日志/权重输出目录（只有 webui 会建）。新版 `train.py` 已自动预建 4 个目录（`logs/<exp>/logs_s2_v2ProPlus`、`logs/<exp>/logs_s1_v2ProPlus`、`SoVITS_weights_v2ProPlus`、`GPT_weights_v2ProPlus`）；旧版手动 `mkdir -p` 这 4 个（相对 `GPT-SoVITS/`） |
| 微调音色听起来和零样本/底模一模一样 | 权重路径没生效被静默回退成默认底模：`TTS_Config` 对不存在的 `t2s_weights_path`/`vits_weights_path` 只打印 `fall back to default …` 然后继续跑。`bench_tts.py` 里 `os.chdir(GPT-SoVITS)` 后用**相对 GPT-SoVITS 目录**的路径（`GPT_weights_v2ProPlus/xxx.ckpt`、`SoVITS_weights_v2ProPlus/xxx.pth`），不要带 `GPT-SoVITS/` 前缀；日志里要看到 `Loading Text2Semantic weights from …` |