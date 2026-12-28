# 02 · GPU（CUDA）推理

适合：有 NVIDIA 显卡的本机，或租用的 GPU 实例。与 CPU 路线共用同一套代码、模型和 `bench_tts.py`，只差 torch 环境与 `--device cuda`。实测 GPU 比 CPU 快约 6 倍（RTF≈1）。

> 微调训练请看 [04-GPU训练.md](./04-GPU训练.md)；本文只讲推理环境与合成。

## 1. 装 CUDA 环境

前提：NVIDIA 驱动可用（`nvidia-smi` 能看到卡）、git、Python 3.11（Linux 可无 uv，Windows 需要 [uv](https://docs.astral.sh/uv/)）。

Windows：

```powershell
.\setup_gpu.ps1        # 建 .venv-gpu：torch 2.8.0+cu128 / torchaudio 2.8.0+cu128 + requirements-gpu.txt
.\download_models.ps1  # 推理模型；要微调加 -Training
python main.py doctor  # 应看到 cuda_available=True 和显卡名
```

Linux / 云端 GPU：

```bash
bash setup_gpu.sh                     # 建 .venv-gpu（torch 2.8.0+cu128，使用 cu128 源）
python main.py download --training    # 推理只需去掉 --training
python main.py doctor
```

可调参数：`setup_gpu.ps1 -TorchIndexUrl ... -TorchVersion 2.8.0 -PythonVersion 3.11`；Linux 用环境变量 `TORCH_INDEX_URL` / `TORCH_VERSION` / `PYTHON_BIN`。显卡驱动较旧时（不支持 CUDA 12.8）把索引换成平台可用的 cu12x 源；脚本会把 torch/torchaudio 回钉到指定版本。

> 租用 GPU 实例时按平台说明连接，克隆本仓库后直接运行 `setup_gpu.sh` + `python main.py download` 即可；不需要把本地的 `GPT-SoVITS/`、`.venv*`、模型上传。

## 2. GPU 合成

Windows 下 `say.cmd` 和 `main.py` 会自动选用 CUDA 环境（如果存在 `.venv-gpu`）：

```powershell
.\say.cmd --device cuda 一二 "你好，我是一二，下面……"
python main.py say --device cuda 一二 "测试一下" --dry-run
```

Linux：

```bash
python main.py say --device cuda 一二 "你好，我是一二"
```

直接调用 `bench_tts.py`：

```bash
# Linux 示例（Windows 把 python 换成 GPT-SoVITS/.venv-gpu/Scripts/python.exe）
GPT-SoVITS/.venv-gpu/bin/python test/bench_tts.py --device cuda --tag gpu --runs 1 \
  --ref voices/yier/yier_self_introduction.wav \
  --ref_text "大家好，我叫一二。听说大家都在问我，为什么叫一二？下面我来介绍一下我的来历吧。" \
  --text "你好呀，今天也要元气满满的哦！" \
  --outdir output/yier
```

- `--device cuda` 默认 FP32（`is_half=False`，实测稳定）；想省显存可加 `--is-half`。
- 输出：`output/<角色>/<角色>-gpu-<YYYYmmdd-HHMMSS>.wav`（`say.py` 规则；`bench_tts.py` 由 `--tag` 决定文件名 `gpu_run0.wav`）。
- 多卡机器用 `CUDA_VISIBLE_DEVICES=1`（或 `--gpu 1`，训练脚本支持 `--gpu`）指定卡。
- 微调后的权重：`python main.py say --device cuda --t2s-weights <ckpt> --vits-weights <pth> ...`（见 [04-GPU训练.md](./04-GPU训练.md)）。

## 3. 实测参考

| 输入 | 设备 | 加载 | 合成 | 输出音频 | RTF |
|---|---|---|---|---|---|
| 约 10 s 文本 | RTX 3080 Ti 12GB，`--device cuda` | 4.7 s | 10.9 s | 9.98 s | **≈1.09** |
| 同上文本 | CPU（对照） | — | — | 17.66 s | ≈4.5 |

> 具体数值随显卡型号、驱动、torch 版本与文本长度波动；完整对比见 [07-选型与实测.md](./07-选型与实测.md)。

## 4. 常见问题

| 现象 | 处理 |
|---|---|
| `torch.cuda.is_available() == False` | 先看 `nvidia-smi` 是否正常；确认用的是 `.venv-gpu` 环境（`python main.py doctor` 会显示解释器路径与 torch CUDA 版本） |
| 装完依赖后 CUDA 失效 | 依赖把 CPU 版 torch 装回来了：重跑 `setup_gpu.ps1` / `setup_gpu.sh` 的「回钉 torch」步骤，或手动 `pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128` |
| 显存不足（OOM） | 推理加 `--is-half`、缩短单次文本；训练减小 `--batch-size-s2/--batch-size-s1`，或开 `--grad-ckpt` |
| 找不到 `setup_gpu.sh` 的 zip/unzip 命令 | Linux 安装 `unzip`，或跳过 `nltk_data` 解压，手动解压 `nltk_data.zip` 到 `GPT-SoVITS/.venv-gpu/nltk_data` |
| 云端实例重启后环境没了 | 系统盘/环境未持久化：重新运行 `setup_gpu.sh`（或用平台快照）；训练权重与数据集保存在 `GPT-SoVITS/` 内，记得打包备份 |