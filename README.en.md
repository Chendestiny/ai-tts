<div align="center">

# ai-tts

*GPT-SoVITS v2ProPlus voice toolkit: CPU / CUDA inference, zero-shot character voices, CPU/GPU fine-tuning, one entry point for everything*

[中文](README.md) · [docs/](docs/README.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)
[![GPU / CUDA](https://img.shields.io/badge/GPU-CUDA-76B900.svg)](docs/02-GPU推理.md)
[![CPU ready](https://img.shields.io/badge/CPU-ready-brightgreen.svg)](docs/01-CPU推理.md)
[![python ≥3.11](https://img.shields.io/badge/python-%E2%89%A53.11-blue.svg)](requirements-cpu.txt)

![ai-tts: terminal output of say.cmd and a 5-second sample waveform](docs/images/banner.png)

[Quick Start](#quick-start) · [Unified Entry](#unified-entry) · [Models & Dependencies](#models--dependencies) · [Fine-tuning](#fine-tuning) · [Benchmarks](#benchmarks) · [Docs](#docs) · [Project Layout](#project-layout) · [License](#license)

</div>

---

## Quick Start

| Route | Requires | How | Notes |
|---|---|---|---|
| **GPU / CUDA** (preferred) | NVIDIA GPU or a rented GPU instance | `.\setup_gpu.ps1` → `.\download_models.ps1` → `.\say.cmd --device cuda 一二 "你好"` | RTF≈1.1 measured, see [docs/02](docs/02-GPU推理.md) |
| **CPU** (fallback) | Any CPU (AMD GPUs without CUDA included) | `.\setup_cpu.ps1` → `.\download_models.ps1` → `.\say.cmd 一二 "你好"` | Clean output; RTF≈4.5–6.5, see [docs/01](docs/01-CPU推理.md) |
| DirectML (backup) | AMD GPU | `.\setup_dml.ps1`, then `bench_tts.py --device dml` | High-frequency artifacts on real voices; not for deliverables, see [docs/06](docs/06-DirectML备用与排错.md) |

### CPU Quick Start

```powershell
# Repository root; prerequisites: git, Python 3.11, uv (Windows)
.\setup_cpu.ps1          # clone upstream into GPT-SoVITS/, create .venv (torch 2.8.0+cpu)
.\download_models.ps1    # download v2ProPlus models and frontend assets (~2 GB)
.\say.cmd 一二 "你好，我是一二，下面……"
.\say.cmd --list         # list available voices
```

### GPU Quick Start

```powershell
# Windows (NVIDIA GPU)
.\setup_gpu.ps1          # create .venv-gpu (torch 2.8.0+cu128)
.\download_models.ps1    # add -Training for fine-tuning; omit it for inference only
.\say.cmd --device cuda 一二 "你好，我是一二"
```

```bash
# Linux / GPU instance
bash setup_gpu.sh
python main.py download --training
python main.py say --device cuda 一二 "你好，我是一二"
```

- Voice names accept Chinese display names or ids: `一二`/`yier`, `布布`/`bubu`. Reference audio lives in `voices/<voice>/`; output goes to `output/<voice>/<voice>-<cpu|gpu>-<timestamp>.wav` (32 kHz mono 16-bit, peak normalized to −1 dBFS).
- Adding a voice needs no code changes: drop reference audio into `voices/<name>/` and optionally a `ref.txt` with its exact transcript; then `say.cmd <name> "text"`.
- Long scripts: `say.cmd 一二 script.txt`; parse check only: `say.cmd 一二 "test" --dry-run`; custom filename: `--name`.

## Unified Entry

`main.py` is the cross-platform entry point; on Windows, `say.cmd` and `train.cmd` are short wrappers. It automatically selects `GPT-SoVITS/.venv` (CPU) or `.venv-gpu` (CUDA).

| Command | Purpose |
|---|---|
| `python main.py say 一二 "你好"` | Zero-shot synthesis (CPU by default; `--device cuda` for GPU) |
| `python main.py list` | List available voices |
| `python main.py doctor` | Check environment / models / devices / voices |
| `python main.py audio --input raw --outdir data/voice --slice` | Convert to 32 kHz mono + silence-based slicing |
| `python main.py transcribe --data-dir data/voice` | Batch speech-to-text, one `.txt` per wav |
| `python main.py prepare --data-dir data/voice --exp-name myvoice` | Build the GPT-SoVITS training dataset |
| `python main.py train --exp-name myvoice --device gpu` | Fine-tune (CPU / GPU share the same options) |
| `python main.py download --training` | Download models (`--training` adds discriminator `s2Dv2ProPlus.pth`) |

## Models & Dependencies

**Upstream GPT-SoVITS source, virtualenvs, pretrained models and training weights are not tracked by git**; the `GPT-SoVITS/` directory only keeps `.gitkeep` and `PLACEHOLDER.md`. Run the setup scripts once after cloning:

| Dependency | Size (approx.) | How to install | Location |
|---|---|---|---|
| GPT-SoVITS upstream source (`RVC-Boss/GPT-SoVITS` @ `6d51ffc`) | 40 MB | `setup_cpu.ps1` / `setup_gpu.ps1` / `setup_gpu.sh` clones it | `GPT-SoVITS/` |
| CPU env `.venv` (Python 3.11 + torch 2.8.0+cpu) | 2.5 GB | `setup_cpu.ps1` / `setup_cpu.sh` | `GPT-SoVITS/.venv/` |
| CUDA env `.venv-gpu` (Python 3.11 + torch 2.8.0+cu128) | 4–6 GB | `setup_gpu.ps1` / `setup_gpu.sh` | `GPT-SoVITS/.venv-gpu/` |
| v2ProPlus minimal model set + G2PWModel + nltk_data | 2 GB | `download_models.py` / `download_models.ps1` (skips existing files) | `GPT-SoVITS/GPT_SoVITS/pretrained_models/` etc. |
| Training discriminator `s2Dv2ProPlus.pth` (fine-tuning only) | 120 MB | `python main.py download --training` (Windows: `download_models.ps1 -Training`) | `GPT-SoVITS/GPT_SoVITS/pretrained_models/v2Pro/` |
| Whisper model for transcription (optional) | ~0.5 GB | Downloaded on first `main.py transcribe` run | `test/whisper_models/` (ignored) |

- Ignored generated assets: contents of `GPT-SoVITS/`, virtualenvs, model weights, `data/`, `tmp/`, `test/out/`, `test/whisper_models/`, `output/*` (only `output/.gitkeep` is kept). See [.gitignore](.gitignore).
- Why versions are pinned, dependency patches (`pyopenjtalk-plus`, `jieba_fast` shim, etc.) and FAQ: [docs/01](docs/01-CPU推理.md) and [docs/02](docs/02-GPU推理.md).

## Fine-tuning

CPU and GPU share the same scripts and dataset format; **use an NVIDIA GPU (6–8 GB VRAM or more) for real fine-tuning**. CPU is only suitable for smoke tests on tiny datasets.

```bash
# 1) Normalize / slice audio -> 2) transcribe drafts and proofread (one .txt per wav)
python main.py audio --input raw --outdir data/voice --slice
python main.py transcribe --data-dir data/voice --language zh --model small
# 3) One-command training (auto-prepares the dataset if missing; or run prepare -> train separately)
python main.py train --data-dir data/voice --exp-name myvoice --device gpu
```

- Prepared features live in `GPT-SoVITS/logs/<exp-name>/` (`2-name2text.txt`, `3-bert/`, `4-cnhubert/`, `5-wav32k/`, `6-name2semantic.tsv`, `7-sv_cn/`).
- Weights are written to `GPT-SoVITS/SoVITS_weights_v2ProPlus/*.pth` and `GPT-SoVITS/GPT_weights_v2ProPlus/*.ckpt`; the latest paths are saved in `logs/<exp-name>/train_result.json`.
- Use fine-tuned weights at inference: `python main.py say --device cuda --t2s-weights <ckpt> --vits-weights <pth> 一二 "test"`.
- Details and options: [docs/03-CPU训练.md](docs/03-CPU训练.md) · [docs/04-GPU训练.md](docs/04-GPU训练.md) · recording guide [docs/05-干音制作指南.md](docs/05-干音制作指南.md).

## Benchmarks

| Input | Route | Time | Output | RTF | Notes |
|---|---|---|---|---|---|
| Real human reference audio | **GPU CUDA** (RTX 3080 Ti 12GB) | load 4.7 s + synth 10.9 s | 9.98 s | **≈1.09** | Preferred; ~6× faster than CPU |
| Same | **CPU** (6C/12T) | about 30–80 s for short lines | 17.66 s (another run) | **≈4.5** | Clean output, use when no NVIDIA GPU |
| Same | DirectML (RX 6750 GRE 10GB) | slower | — | ≈8.8 | **High-frequency artifacts; backup only** |

More numbers and hardware buying advice: [docs/07-选型与实测.md](docs/07-选型与实测.md).

## Docs

| Document | Contents |
|---|---|
| [docs/01-CPU推理.md](docs/01-CPU推理.md) | CPU setup, model download, `say.cmd` / `main.py say`, `bench_tts.py`, troubleshooting |
| [docs/02-GPU推理.md](docs/02-GPU推理.md) | CUDA setup, Windows/Linux/cloud GPU inference, OOM and FAQ |
| [docs/03-CPU训练.md](docs/03-CPU训练.md) | CPU smoke-test fine-tuning, 5-step data prep, using weights |
| [docs/04-GPU训练.md](docs/04-GPU训练.md) | GPU fine-tuning: options, VRAM, cloud workflow, outputs and inference |
| [docs/05-干音制作指南.md](docs/05-干音制作指南.md) | Recording standards, audio conversion/slicing, transcription, reference selection, compliance |
| [docs/06-DirectML备用与排错.md](docs/06-DirectML备用与排错.md) | AMD DirectML backup, five patches, known limitations |
| [docs/07-选型与实测.md](docs/07-选型与实测.md) | Benchmarks, solution comparison, cloud API cost, used GPU buying tips |
| [voices/README.md](voices/README.md) | Voice directory conventions, registry, `say.cmd` usage |

## Project Layout

```text
ai-tts/
├── main.py                       # Unified entry: say / audio / transcribe / prepare / train / download / doctor / list
├── say.cmd / train.cmd           # Windows wrappers
├── setup_cpu.ps1 / setup_cpu.sh  # CPU env (.venv)
├── setup_gpu.ps1 / setup_gpu.sh  # NVIDIA CUDA env (.venv-gpu)
├── setup_dml.ps1                 # DirectML backup env (.venv-dml, optional)
├── download_models.py / download_models.ps1
├── requirements-cpu.txt / requirements-cpu2.txt / requirements-gpu.txt
├── scripts/                      # prepare_audio / transcribe / prepare_dataset / train / doctor
├── test/                         # say.py / bench_tts.py / asr.py / speaker_sim.py / check_dml.py / ref
├── voices/                       # Reference audio (tracked): yier / bubu + voices.json + README.md
├── output/                       # Generated output dir (only .gitkeep kept; generated audio ignored)
├── docs/                         # Docs 01–07 and images
├── GPT-SoVITS/                   # Placeholder only (PLACEHOLDER.md + .gitkeep); source/models/venv/weights ignored
└── LICENSE / README.md / README.en.md / CONTRIBUTING.md
```

## License

[LICENSE](LICENSE) is MIT (covers only this repository's scripts and docs). GPT-SoVITS code is MIT-licensed. Cloning a real person's voice requires authorization; publishing AI-generated speech must follow applicable labeling rules. 一二 / 布布 are third-party IP characters (original creator 黄小B); their reference audio and outputs are for personal study only — do not use commercially or redistribute.