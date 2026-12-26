# 04 · DirectML 补丁与排错手册（备用 · 排错参考）

> ⚠️ **2026-12-26 晚更新：路线定位为 CPU 首选、DirectML 备用（不推荐日常/成品使用）。** 真实人声参考音实测中 DML 输出有高频伪影（电音/滋滋）且比 CPU 更慢 → **日常推理一律用 CPU（`.venv` + `--device cpu`）**，见 [02-实测报告.md](./02-实测报告.md) 第六节。本文作备用方案 / 排错参考。

> 目标：在 **没有 CUDA 的 AMD 显卡（RX 6750 GRE 10GB）** 上，用 `torch-directml` 跑**零改动**的 GPT-SoVITS 官方代码。
> 所有补丁都集中在 [`test/bench_tts.py`](../test/bench_tts.py) 的 L31–L92（`if args.device == "dml":` 分支内），官方仓库一行没改。

## 1. 先说结论：不存在「现成可用的 DirectML 社区分支」

调研过（2026-12-26）：

| 项目 | 结论 |
|---|---|
| `Hina-Studio/voiceforge-ai`（GitHub，唯一同时提到 GPT-SoVITS 与 DirectML 的仓库） | 已克隆留档在 `voiceforge-ai/`（未入库）。`engine/src/backend/directml_backend.cpp` 是**未实现的 TODO 桩**（直接 `return false`），GPT-SoVITS 管线也是骨架 → **不可用** |
| `BanbanWei/gpt-sovits-zluda-amd`（ZLUDA 方案，RX 6600 gfx1032 同架构） | 需要 ROCm HIP SDK 6.2.4 + gfx1032 补丁 + ZLUDA 3.9.5，文档列了 8 个兼容问题，属于折腾路线，**未验证** |
| `akiame0726-star/gpt-sovits-amd-9070xt` | 针对 RX 9070 XT（gfx1201）的 ROCm 方案，不适用本卡 |
| 官方仓库 | 只有 CUDA / CPU / Apple MPS / Linux ROCm 路径，**没有 DirectML** |
| 实际采用 | 官方代码 + `torch-directml 0.2.5.dev240914` + 下面 5 处 monkeypatch ✅ |

## 2. 为什么是 torch-directml 0.2.5.dev240914

- PyPI 最新版仍是 `0.2.5.dev240914`（已停更），依赖硬锁定 `torch==2.4.1`、`torchvision==0.19.1`（`torchaudio==2.4.1` 配套）。
- 于是整条依赖链都要迁就它：`transformers==4.51.3`、`tokenizers==0.21.4`、`x-transformers==2.18.2`（安装细节见 [03-环境搭建与复现.md](./03-环境搭建与复现.md) 第 4 节）。
- 设备对象：`torch_directml.device()` → `torch.device('privateuseone:0')`，在 TTS 配置里写 `"device": "privateuseone:0"`、`"is_half": false` 即可（`TTS_Config` 只对 `"cuda"` 字符串做特殊判断，所以不会再回退 CPU）。
- 硬件要求：支持 DirectX 12 的显卡；本机 `torch_directml.device_count()==1`，`device_name(0)=='AMD Radeon RX 6750 GRE 10GB'`。

## 3. 五处补丁（按踩坑顺序）

> 特征：第 1、2 条是 `TypeError` / 进程崩溃；第 3 条是 Python `RuntimeError`；第 4、5 条是 **C++ 层 FATAL abort，进程直接退出（exit code `-1073740791` = `0xC0000409`），try/except 接不住** —— 只能事前改路径。

### 补丁 1：`PrivateUse1Module.device()` 不认 `torch.device`

- **现象**：`TypeError: '>=' not supported between instances of 'torch.device' and 'int'`
- **触发**：`TTS.init_t2s_weights` 里 `torch.load(weights_path, map_location=self.configs.device)` → `torch._utils._to` 调 `device_module.device(torch.device('privateuseone:0'))`，而 torch-directml 的实现只接受 int 下标。
- **处理**：包装 `torch_directml.PrivateUse1Module.device`（它才是注册给 PyTorch 的 device module 类），把 `torch.device` 转成 `index`：

```python
_cls = torch_directml.PrivateUse1Module
_orig_dml_device = _cls.device
def _dml_device(device_id=None):
    if isinstance(device_id, torch.device):
        device_id = device_id.index if device_id.index is not None else 0
    return _orig_dml_device(device_id)
_cls.device = staticmethod(_dml_device)
torch_directml.device = _dml_device
```

### 补丁 2：`torch.load(map_location=privateuseone)` 直接崩溃

- **现象**：加载 `s1v3.ckpt` 时进程退出 `0xC0000005`（Access Violation），无 Python 异常。
- **处理**：包装 `torch.load`，把指向 privateuseone 的 `map_location` 改成 `"cpu"`；后续代码本来就有 `model.to(device)`，不受影响：

```python
_orig_torch_load = torch.load
def _torch_load(*a, **kw):
    ml = kw.get("map_location")
    if ml is not None and "privateuseone" in str(ml):
        kw["map_location"] = "cpu"
    return _orig_torch_load(*a, **kw)
torch.load = _torch_load
```

### 补丁 3：`F.one_hot` 在 DirectML 上 scatter 报错

- **现象**：`RuntimeError: DirectML scatter doesn't allow partially modified dimensions...`
- **调用栈**：`TTS.run → set_ref_audio → _set_prompt_semantic → vits_model.extract_latent → ResidualVectorQuantizer.forward → VectorQuantize.forward (core_vq.py:242) → F.one_hot`
- **原因**：one_hot 内部用 scatter 实现，DirectML 不支持该维度模式。
- **处理**：CPU 上算 one_hot 再搬回设备（推理期该 one-hot 只是占位，不进 EMA 分支）：

```python
import torch.nn.functional as _F
_orig_one_hot = _F.one_hot
def _one_hot(t, num_classes=-1):
    if getattr(t, "device", None) is not None and t.device.type == "privateuseone":
        return _orig_one_hot(t.cpu(), num_classes).to(t.device)
    return _orig_one_hot(t, num_classes)
_F.one_hot = _one_hot
```

### 补丁 4：`torch.stft` 产生 complex 张量 → DirectML FATAL abort

- **现象**：日志最后一行 `F... dml_util.cc:118] Invalid or unsupported data type ComplexFloat`，进程退出 `0xC0000409`。
- **触发点**（`TTS.py` `_get_ref_spec`）：① `spectrogram_torch(...)`（内部 `torch.stft`）；② `resample(...)`（`match_librosa` 路径里的 resampy 索引算子 / torchaudio Resample 在 DML 上不稳）。
- **处理**：把 `TTS` 模块命名空间里的 `spectrogram_torch` 和 `resample` 换成「CPU 计算 → 搬回设备」的包装。补丁必须在 `from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config` **之后**打（要改的是该模块的全局引用）：

```python
import GPT_SoVITS.TTS_infer_pack.TTS as ttsmod
_is_dml = lambda dev: "privateuseone" in str(dev)

_orig_spec = ttsmod.spectrogram_torch
def _spec_cpu(audio, *a, **k):
    return _orig_spec(audio.cpu().float(), *a, **k) if _is_dml(audio.device) else _orig_spec(audio, *a, **k)
ttsmod.spectrogram_torch = _spec_cpu

_orig_resample = ttsmod.resample
def _resample_cpu(audio_tensor, sr0, sr1, device, match_librosa=False):
    if _is_dml(device):
        return _orig_resample(audio_tensor.cpu(), sr0, sr1, torch.device("cpu"), match_librosa=match_librosa).to(device)
    return _orig_resample(audio_tensor, sr0, sr1, device, match_librosa=match_librosa)
ttsmod.resample = _resample_cpu
```

### 补丁 5：SV 模型的 `Kaldi.fbank` 也走 STFT/complex

- **现象**：过了补丁 4 后，在 `TTS.run` 的参考音 embedding 阶段（`sv_model.compute_embedding3(audio_tensor)`）再次 FATAL abort，同一条 `ComplexFloat`。
- **处理**：替换 `sv.SV.compute_embedding3`：fbank 特征在 CPU 算，再 `.to(device)` 交给 GPU 上的 ERes2Net 做 `forward3`：

```python
import sv as svmod, kaldi as _Kaldi
def _sv_embed(self, wav):
    with torch.no_grad():
        wav_cpu = wav.cpu()
        if self.is_half:
            wav_cpu = wav_cpu.half()
        feat = torch.stack([_Kaldi.fbank(w0.unsqueeze(0), num_mel_bins=80, sample_frequency=16000, dither=0) for w0 in wav_cpu])
        p = next(self.embedding_model.parameters())
        return self.embedding_model.forward3(feat.to(device=p.device, dtype=p.dtype))
svmod.SV.compute_embedding3 = _sv_embed
```

## 4. 排错方法论（下次再碰 DML 问题时照做）

1. 把输出重定向到日志文件（`*> run.log`），看最后一行和退出码：`0xC0000409` / `0xC0000005` = C++ 层崩溃，没有 Python traceback，只能靠「最后一条打印走到了哪」定位。
2. 在报错位置前后加 `print` / 缩小粒度（先把 `extract_latent`、`set_ref_audio` 单独跑），确定是哪个算子。
3. 能 CPU 算的小算子（STFT、fbank、one_hot、重采样）一律走「CPU 算 → `.to(device)`」；大块矩阵计算（GPT 解码、VITS、BERT、HuBERT、ERes2Net）留在 DML。
4. 每修一处重跑一次，直到 `[run 0]` 打印出来。本次排错完整轨迹：加载崩溃（补丁 2）→ TypeError（补丁 1，先被触发）→ one_hot（3）→ spectrogram（4）→ SV fbank（5）→ 成功。

## 5. 已知限制（接手前必须知道）

- **不能实时/流式**：RTF 13，只能离线批量（例如夜里挂机跑十几条文案）。
- `is_half` 必须 `false`（DirectML 的 fp16 只部分支持，未验证）。
- 每次换参考音有一次 ~18 s 的参考音准备（同参考音会缓存在 `prompt_cache`）。
- `torch-directml` 已停更（绑定 torch 2.4.1），不要尝试升级 torch。
- 在 CPU 上算的部分：STFT、fbank、one_hot、重采样。
- **真实人声下高频伪影且比 CPU 慢** → 仅备用，不作成品（02 §六）；训练/微调不可用 → 见 [01-交接说明.md](./01-交接说明.md) 待办 P0/P2。