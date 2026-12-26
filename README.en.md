<div align="center">

# ai-tts

*A GPT-SoVITS v2ProPlus TTS toolkit: **GPU / CUDA first** (RTF≈1 on an NVIDIA card), and runs without one too (CPU inference, AMD GPUs included); zero-shot voice cloning for any character, one command to synthesize speech*

[中文](README.md) · [docs/](docs/README.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)
[![GPU / CUDA](https://img.shields.io/badge/GPU-CUDA-76B900.svg)](docs/07-GPU部署与TTS推理.md)
[![CPU capable](https://img.shields.io/badge/CPU-capable-brightgreen.svg)](docs/02-实测报告.md)
[![python ≥3.11](https://img.shields.io/badge/python-%E2%89%A53.11-blue.svg)](requirements-cpu.txt)

![ai-tts: say.cmd terminal output and the 5-second Bubu sample waveform](docs/images/banner.png)

[Quick start](#quick-start) · [Dependencies & models](#dependencies--models) · [Benchmarks](#benchmarks) · [Layout](#layout) · [License](#license)

</div>

---

## Quick start

**Pick a route first** (measurements in [Benchmarks](#benchmarks)):

| Route | Needs | Measured RTF | How |
|---|---|---|---|
| **GPU / CUDA** ✅ first choice | Any NVIDIA card (local, or a rented GPU instance) | **≈1** (RTX 3080 Ti) | `bench_tts.py --device cuda`; setup and commands in [docs/07](docs/07-GPU部署与TTS推理.md) |
| **CPU** ✅ when there is no NVIDIA card | Any CPU (AMD GPUs without CUDA included) | 4.5–6.5 | `say.cmd 一二 "……"` (default on the local machine, see below) |
| DirectML ⚠️ backup | AMD GPU | 8.8 | Artifacts, never for final output; see [docs/02](docs/02-实测报告.md) section 6 |

### GPU / CUDA (first choice)

With an NVIDIA card (local or GPU instance) go CUDA: same models, same `bench_tts.py`, only `--device cuda` differs. `say.cmd` is hard-wired to CPU, so on GPU call `bench_tts.py --device cuda --ref … --ref_text … --text … --outdir …` (`--runs 1`) directly. Requirements, deployment steps and measurements: [docs/07](docs/07-GPU部署与TTS推理.md) (Chinese).

### CPU (no NVIDIA card)

**One command, no paths to memorize** — the root `say.cmd` (wrapping `test\say.py`) reads the reference audio and its transcript from `voices\voices.json`, runs CPU zero-shot inference, normalizes to −1 dBFS, and writes the result to `output\<voice>\`:

```powershell
.\say.cmd 一二 "你好，我是一二，下面……"
.\say.cmd "用一二的语音说：你好，我是一二，下面……"   # natural-language form
.\say.cmd --list                                      # list voices
```

- **Voices**: Chinese names or ids — `一二`/`yier`, `布布`/`bubu`.
- **Long text / options**: `say.cmd 一二 script.txt` (a .txt/.md second argument is read whole); `--name xxx` to set the output filename (default `<voice>-cpu-<YYYYmmdd-HHMMSS>.wav`); `--dry-run` to resolve without inference; the older `--voice yier --text "…"` form still works.
- **Auto-discovery**: drop reference audio into `voices\<name>\` (put `ref.txt` next to it with the exact transcript) and `say.cmd <name> "text"` works without touching code; without a transcript, Whisper transcribes it automatically (minor typos possible).
- **Timing** (CPU): 2.7 s clip ≈ 17 s; 4 s ≈ 30 s; 7–9 s ≈ 45–100 s; 15 s ≈ 90–330 s (load-dependent) — let the command finish; don't kill it midway.
- ⚠️ **Don't use `bench_tts.py` defaults for voices**: the default `--ref` is Xiaoyi and the default `--outdir` is `test\out`. See [voices/README.md](voices/README.md).

| Voice | Source (read-only) | Output |
|---|---|---|
| 一二 (`yier`) | `voices\yier\yier_self_introduction.wav` | `output\yier\yier-cpu-<time>.wav` |
| 布布 (`bubu`) | `voices\bubu\bubu_self_introduction.wav` | `output\bubu\bubu-cpu-<time>.wav` |

General-purpose `bench_tts.py` (smoke test / custom reference / tuning):

```powershell
$root = (Get-Location).Path
$repo = "$root\GPT-SoVITS"
$env:PYTHONIOENCODING = "utf-8"

# Load-only smoke test (~10–20 s, no synthesis)
& "$repo\.venv\Scripts\python.exe" "$root\test\bench_tts.py" --device cpu --tag smoke --runs 0 --outdir "$root\tmp\tts_smoke"

# CPU inference (--device cpu is the default; use --ref / --ref_text / --text to change reference and text)
& "$repo\.venv\Scripts\python.exe" "$root\test\bench_tts.py" --device cpu --tag cpu --runs 1
```

> ⚠️ If `%TEMP%` is not writable on your machine (Permission denied), use `$root\tmp\...` for temporary outputs (gitignored; `say.py` falls back to it automatically).
> ⚠️ Route priority: NVIDIA card / GPU instance → CUDA ([docs/07](docs/07-GPU部署与TTS推理.md)); no NVIDIA card → CPU (`.venv`, local default); DirectML (`.venv-dml`) produces high-frequency artifacts on real human reference audio and is slower → backup only, never for final output; see [docs/02](docs/02-实测报告.md) section 6.

## Dependencies & models

**GPT-SoVITS source, model weights, and Python environments are not tracked in git** (~2 GB, no point in git). Git only holds project assets: scripts, docs, and reference audio in `voices\`; synthesized clips in `output\` stay local and untracked. To rebuild on a fresh clone or another machine:

| Dependency | Size | How to install | Where it goes |
|---|---|---|---|
| Official GPT-SoVITS source (`RVC-Boss/GPT-SoVITS` @ `6d51ffc`) | ~40 MB | `setup_cpu.ps1` clones and checks out automatically, or clone manually | `GPT-SoVITS\` |
| CPU environment `.venv` (Python 3.11 + torch 2.8.0+cpu) | ≈ 2.5 GB | `setup_cpu.ps1` (needs git, Python 3.11, uv) | `GPT-SoVITS\.venv\` |
| v2ProPlus minimal model set (`s1v3.ckpt`, `s2Gv2ProPlus.pth`, hubert, roberta, SV, `fast_langdetect`) | ≈ 1.35 GB | `download_models.ps1` (ModelScope, skips existing files) | `GPT-SoVITS\GPT_SoVITS\pretrained_models\` |
| Chinese frontend G2PWModel + nltk data | ≈ 0.57 GB | `download_models.ps1` downloads and extracts them | `GPT_SoVITS\text\G2PWModel\`, `.venv\nltk_data` |
| Whisper model (optional, for `test\asr.py`) | ≈ 0.46 GB | Downloaded on first `test\asr.py` run (hf-mirror) | `test\whisper_models\` |
| DirectML backup environment `.venv-dml` (optional) | ≈ 2.4 GB | `setup_dml.ps1` | `GPT-SoVITS\.venv-dml\` |

> 🚀 **GPU / CUDA route** (first choice when you have an NVIDIA card): build a CUDA-torch environment, or deploy this same GPT-SoVITS onto a GPU instance (same models and dependencies, only torch switches to the cu12x build) — see [docs/07](docs/07-GPU部署与TTS推理.md) (Chinese).

**Rebuild from scratch in 3 steps** (repo root; prerequisites: git, Python 3.11, uv):

```powershell
.\setup_cpu.ps1         # 1) clone official source (pinned 6d51ffc) → create .venv → install torch 2.8.0+cpu + deps
.\download_models.ps1   # 2) download models + G2PWModel + nltk_data (ModelScope, ~2 GB) and extract
.\say.cmd --list        # 3) verify: list voices; say.cmd 一二 "你好呀" --dry-run checks resolution (drop --dry-run to synthesize)
```

- Ignored by [.gitignore](.gitignore): `GPT-SoVITS\`, `test\out\`, `test\whisper_models\`, `output\*` (only the empty-directory placeholder `output\.gitkeep` is tracked), `tmp\`, `voiceforge-ai\`, `*.pth *.ckpt *.onnx *.zip *.tar.gz`, `*.log`. **Reference audio under `voices\` is tracked.**
- Full model list, pinned versions and FAQ: [docs/03-环境搭建与复现.md](docs/03-环境搭建与复现.md) (Chinese).

## Docs

| Document | Contents |
|---|---|
| [docs/07-GPU部署与TTS推理.md](docs/07-GPU部署与TTS推理.md) | **GPU / CUDA route (first choice)**: `bench_tts.py --device cuda`, setup on a local NVIDIA card / GPU instance, RTF≈1 measurements, pitfalls |
| [docs/01-交接说明.md](docs/01-交接说明.md) | **Handover for the next session**: status, decisions, environment, file map, TODOs, pitfalls |
| [docs/02-实测报告.md](docs/02-实测报告.md) | CPU vs DirectML benchmark; **section 6: DML artifacts → CPU fallback** |
| [docs/03-环境搭建与复现.md](docs/03-环境搭建与复现.md) | Both venvs, model manifest, rebuild steps, FAQ |
| [docs/04-DirectML补丁与排错.md](docs/04-DirectML补丁与排错.md) | [Backup · troubleshooting] 5 monkeypatches to run upstream code on AMD, error reference |
| [docs/05-选型与硬件建议.md](docs/05-选型与硬件建议.md) | Cloud API comparison, model selection, used-GPU advice |
| [docs/06-干音制作指南.md](docs/06-干音制作指南.md) | Recording specs, local transcoding, recording/extraction workflow, licensing red lines |
| [voices/](voices/README.md) | **Sources (tracked)**: `voices/` holds reference audio only; `output/` is the local output folder (empty-directory placeholder `.gitkeep` is tracked, generated clips are untracked) |

## Benchmarks

| Input | Route | Total time | Output | RTF | Notes |
|---|---|---|---|---|---|
| Real human reference | **GPU CUDA** (RTX 3080 Ti 12GB) ✅ first choice | 15.6 s (load 4.7 s + synth 10.9 s) | 9.98 s | **1.09** | `bench_tts.py --device cuda`; ~6× faster than CPU, see [docs/07](docs/07-GPU部署与TTS推理.md) |
| Same | **CPU (`.venv`)** ✅ when there is no NVIDIA card | **79.8 s** | 17.66 s | **4.5** | Whisper transcript exact → CPU route (`say.cmd`) |
| Same | DirectML (`.venv-dml`) ⚠️ | 144.1 s | 16.30 s | 8.8 | **High-frequency artifacts → backup only** |

- The bottleneck is autoregressive GPT semantic-token decoding; there is no usable DirectML community fork, so DML runs upstream code + `torch-directml` + 5 monkeypatches (`test/bench_tts.py`); with an NVIDIA card, CUDA is the preferred route.
- All routes above are offline batch only, not real-time. Full CPU / DirectML data in [docs/02](docs/02-实测报告.md) (Chinese); GPU (CUDA) data in [docs/07](docs/07-GPU部署与TTS推理.md).

## Layout

```
ai-tts/
├── docs/                         # Docs 01–07 (start with docs/README.md)
├── voices/                       # Sources (read-only): yier / bubu + voices.json registry
├── output/                       # Local output folder (empty-directory placeholder .gitkeep tracked; generated clips untracked; say.cmd writes bubu/, yier/ ... here)
├── say.cmd                       # Entry point: say.cmd 一二 "..." → test\say.py
├── test/                         # say.py (entry) / bench_tts.py (inference) / asr.py / speaker_sim.py / ref (default Xiaoyi reference)
├── tmp/                          # Temp files (not tracked; fallback when %TEMP% is not writable)
├── GPT-SoVITS/                   # Not tracked: upstream @ 6d51ffc + .venv (CPU) / .venv-dml (backup) + models
├── setup_cpu.ps1 / download_models.ps1 / setup_dml.ps1
├── requirements-cpu*.txt
└── voiceforge-ai/                # Not tracked: research archive, safe to delete
```

## License

[LICENSE](LICENSE) is MIT (covering this repository's scripts and docs only). GPT-SoVITS itself is MIT. Cloning a real person's voice requires their authorization, and published AI-generated speech must be labeled as required by local regulations. 一二 / 布布 are third-party IP characters (original author 黄小B); their reference audio and outputs are for personal study only — do not use commercially or redistribute.