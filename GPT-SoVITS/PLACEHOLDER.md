# GPT-SoVITS/ 占位说明

这个目录在仓库里**只保留占位文件（`.gitkeep` + 本说明）**；官方源码、预训练模型、venv、训练产物都不进 git。

克隆仓库后，运行一次环境脚本就会自动填充这里：

```powershell
# Windows
.\setup_cpu.ps1        # CPU 环境（推理 / 小数据训练验证）
.\setup_gpu.ps1        # NVIDIA CUDA 环境（推理 / 正式微调）
.\download_models.ps1  # 下载模型（微调加 -Training）
```

```bash
# Linux / 云端 GPU
bash setup_cpu.sh
bash setup_gpu.sh
python main.py download --training
```

填充后的典型内容：

```text
GPT-SoVITS/
├── webui.py / GPT_SoVITS/ / tools/ ...   # 官方源码（固定 commit）
├── .venv/ 或 .venv-gpu/                  # 本项目的 CPU / CUDA 环境
├── GPT_SoVITS/pretrained_models/         # 底模、BERT、HuBERT、SV
├── SoVITS_weights_v2ProPlus/             # 微调后的 SoVITS 权重（生成）
├── GPT_weights_v2ProPlus/                # 微调后的 GPT 权重（生成）
└── logs/<exp-name>/                      # 数据集特征与训练日志（生成）
```

> 不要手动把 `GPT-SoVITS/` 里的源码 / 模型 / 权重提交到 git；`.gitignore` 已忽略该目录除占位文件外的全部内容。
> 想换上游版本：删除 `GPT-SoVITS/` 后重新跑 setup 脚本即可。