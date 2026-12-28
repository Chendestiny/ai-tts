# 06 · DirectML 备用与排错（AMD 显卡）

> **定位：仅备用，不作成品路线。** 在真实人声干音上复测时，DirectML 输出出现高频伪影（电音/滋滋）且比 CPU 更慢；日常请优先 GPU / CUDA（有 N 卡）或 CPU（无 N 卡）。本文保留给「CPU 不可用时的应急 / 复现历史实验 / A 卡排错」参考。

## 1. 结论

- 不存在现成可用的 DirectML 社区分支；可行做法是**官方 GPT-SoVITS 代码 + `torch-directml` + 少量 monkeypatch**（全部封装在 `test/bench_tts.py`，零改动官方源码）。
- 依赖版本必须钉死：`torch 2.4.1` + `torchvision 0.19.1` + `torchaudio 2.4.1` + `torch-directml 0.2.5.dev240914` + 对应的 `requirements-cpu2.txt`；否则 requirements 会把 torch 顶到新版，`torch-directml` 失效。
- 历史基准（晓伊参考音）：CPU 约 243 s、DirectML 约 127 s（RTF≈13）；但换真实人声后 DirectML 出现高频伪影且更慢。不能拿加速比当作成品可用性。

## 2. 建 DirectML 环境（可选）

```powershell
# 如需重建，先删掉 GPT-SoVITS/.venv-dml
.\setup_dml.ps1
# 依赖模型同 CPU：先跑过 setup_cpu.ps1 / setup_gpu.ps1 与 download_models.ps1
```

- 环境目录：`GPT-SoVITS/.venv-dml/`（已 gitignore）。
- 安装摘要：`torch==2.4.1`、`torchvision==0.19.1`、`torchaudio==2.4.1`、`torch-directml==0.2.5.dev240914`，`requirements-cpu2.txt`（不含 `pyopenjtalk`、使用 `onnxruntime` 而非 GPU 版），再回钉 torch 系列，装 `jieba` 垫片与 `nltk_data`。

## 3. 运行与验证

```powershell
$root = (Get-Location).Path
$repo = "$root\GPT-SoVITS"
$env:PYTHONIOENCODING = "utf-8"

# 只加载模型冒烟
& "$repo\.venv-dml\Scripts\python.exe" "$root\test\bench_tts.py" --device dml --tag smoke --runs 0 --outdir "$root\tmp\smoke"

# DirectML 推理（备用，不作成品）
& "$repo\.venv-dml\Scripts\python.exe" "$root\test\bench_tts.py" --device dml --tag dml --runs 1
```

## 4. 五处 monkeypatch（`test/bench_tts.py` 内）

| # | 问题 | 处理 |
|---|---|---|
| 1 | `torch_directml.PrivateUse1Module.device()` 不认 `torch.device` 参数 | 包装 `_dml_device`，把 `torch.device` 转成 `index` |
| 2 | `torch.load(map_location=privateuseone)` 直接崩溃 | 统一先把 `map_location` 改 `"cpu"` |
| 3 | `F.one_hot` 在 DirectML 上 scatter 报错 | `one_hot` 放 CPU 算再搬回设备 |
| 4 | `torch.stft` 产生 complex 张量 → DirectML abort | `spectrogram_torch` 与重采样放 CPU 算，结果搬回设备 |
| 5 | SV 模型的 `Kaldi.fbank` 也走 STFT/complex | `SV.compute_embedding3` 的 fbank 在 CPU 计算 |

这些补丁只在 `--device dml` 时启用，不影响 CPU / CUDA 路线。

## 5. 已知限制与排错

- **高频伪影**：部分真实干音下输出带滋滋/电音；若必须用 A 卡，先对比 CPU 输出，确认可接受再使用。
- **速度慢**：GPT 自回归逐 token 小算子循环，DirectML 每次 dispatch 开销大，吃不满显卡；纯推理约 13 倍慢于实时。
- **只支持推理**：不要把 DirectML 环境用于训练（训练用 [04-GPU训练.md](./04-GPU训练.md) 的 CUDA 或 CPU 冒烟）。
- **torch 被升级**：重跑 `setup_dml.ps1`，确认 `torch==2.4.1`、`transformers` 版本匹配（不能升到要求 torch≥2.6 的版本）。
- **不要提交 `.venv-dml/` 与模型**：均在 `.gitignore` 中。