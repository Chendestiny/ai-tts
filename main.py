#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ai-tts 统一入口（main）。

所有常用操作都从这里进入，不用背路径：

    python main.py say --list
    python main.py say 一二 "你好，我是一二"
    python main.py say --device cuda 一二 "你好，我是一二"
    python main.py audio --input raw --outdir data/voice --slice
    python main.py transcribe --data-dir data/voice
    python main.py prepare --data-dir data/voice --exp-name myvoice
    python main.py train --data-dir data/voice --exp-name myvoice --device gpu
    python main.py download --training
    python main.py doctor

本文件只做三件事：解析子命令、选择正确的 Python 环境（CPU / CUDA venv）、转发到对应脚本。
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(ROOT, "GPT-SoVITS")

USAGE = """ai-tts 统一入口

用法:
  python main.py <命令> [参数...]

命令:
  say        零样本合成语音（转发 test/say.py；默认 CPU，可加 --device cuda）
  list       列出可用角色（等同 say --list）
  audio      音频规范化 / 切分（转发 scripts/prepare_audio.py）
  transcribe 批量语音转写，生成逐句文本（转发 scripts/transcribe.py）
  prepare    生成 GPT-SoVITS 训练数据集（转发 scripts/prepare_dataset.py）
  train      CPU / GPU 微调（转发 scripts/train.py）
  download   下载模型与前端资源（转发 download_models.py）
  doctor     检查环境、模型、设备与角色

示例:
  python main.py say 一二 "你好呀"
  python main.py say --device cuda 一二 "你好呀"
  python main.py audio --input raw --outdir data/demo --slice
  python main.py transcribe --data-dir data/demo
  python main.py train --data-dir data/demo --exp-name demo --device gpu
  python main.py train --exp-name demo --device cpu --stage s2
  python main.py download --training
"""


def _venv_python(venv_dir: str) -> str:
    if os.name == "nt":
        return os.path.join(venv_dir, "Scripts", "python.exe")
    return os.path.join(venv_dir, "bin", "python")


def _candidate_pythons(device: str) -> list[str]:
    """按设备偏好返回候选解释器（只返回实际存在的）。"""
    env_py = os.environ.get("AI_TTS_PYTHON", "").strip().strip('"')
    cands = []
    if env_py:
        cands.append(env_py)
    cpu_py = _venv_python(os.path.join(REPO, ".venv"))
    gpu_py = _venv_python(os.path.join(REPO, ".venv-gpu"))
    if device in ("cuda", "gpu"):
        cands += [gpu_py, cpu_py]
    elif device == "cpu":
        cands += [cpu_py, gpu_py]
    else:
        # auto：GPU 环境优先，没有再用 CPU 环境
        cands += [gpu_py, cpu_py]
    out, seen = [], set()
    for p in cands:
        if not p:
            continue
        k = os.path.normcase(os.path.abspath(p))
        if k in seen:
            continue
        seen.add(k)
        if os.path.isfile(p):
            out.append(os.path.abspath(p))
    return out


def _extract_device(args: list[str], default: str) -> str:
    for i, a in enumerate(args):
        if a == "--device" and i + 1 < len(args):
            return args[i + 1].lower()
        if a.startswith("--device="):
            return a.split("=", 1)[1].lower()
    return default


def _reexec_if_needed(py: str, original_args: list[str]) -> None:
    """如果找到了更合适的 venv 解释器，就用它重新执行本文件。"""
    if not py:
        return
    if os.path.normcase(os.path.abspath(py)) == os.path.normcase(os.path.abspath(sys.executable)):
        return
    env = dict(os.environ)
    env.setdefault("PYTHONIOENCODING", "utf-8")
    try:
        p = subprocess.run([py, os.path.abspath(__file__)] + original_args, env=env)
    except OSError as e:
        print(f"[main] 无法启动解释器 {py}: {e}", file=sys.stderr)
        sys.exit(1)
    sys.exit(p.returncode)


def _run(cmd: list[str], cwd: str | None = None, env: dict | None = None) -> int:
    e = dict(os.environ)
    e.setdefault("PYTHONIOENCODING", "utf-8")
    e.setdefault("PYTHONUTF8", "1")
    if env:
        e.update(env)
    print("[main] $ " + " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=cwd or ROOT, env=e).returncode


def _dispatch(cmd: str, rest: list[str], original_args: list[str]) -> int:
    if cmd == "list":
        cmd, rest = "say", ["--list"] + rest

    if cmd == "say":
        device = _extract_device(rest, "cpu")
        cands = _candidate_pythons(device)
        if cands:
            _reexec_if_needed(cands[0], original_args)
        return _run([sys.executable, os.path.join(ROOT, "test", "say.py")] + rest)

    if cmd in ("audio", "prepare"):
        device = _extract_device(rest, "cpu")
        cands = _candidate_pythons(device)
        if cands:
            _reexec_if_needed(cands[0], original_args)
        script = "prepare_audio.py" if cmd == "audio" else "prepare_dataset.py"
        return _run([sys.executable, os.path.join(ROOT, "scripts", script)] + rest)

    if cmd == "train":
        device = _extract_device(rest, "auto")
        cands = _candidate_pythons(device)
        if cands:
            _reexec_if_needed(cands[0], original_args)
        return _run([sys.executable, os.path.join(ROOT, "scripts", "train.py")] + rest)

    if cmd == "doctor":
        device = _extract_device(rest, "auto")
        cands = _candidate_pythons(device)
        if cands:
            _reexec_if_needed(cands[0], original_args)
        return _run([sys.executable, os.path.join(ROOT, "scripts", "doctor.py")] + rest)

    if cmd == "transcribe":
        # 转写只依赖 faster-whisper，不强制用 TTS venv；没有就尝试 uv 临时环境。
        script = os.path.join(ROOT, "scripts", "transcribe.py")
        cands = _candidate_pythons("cpu")
        py = cands[0] if cands else sys.executable
        try:
            probe = subprocess.run([py, "-c", "import faster_whisper"], capture_output=True)
            has_fw = probe.returncode == 0
        except OSError:
            has_fw = False
        if has_fw:
            return _run([py, script] + rest)
        uv = shutil.which("uv")
        if not uv:
            default_uv = os.path.join(os.path.expanduser("~"), ".local", "bin", "uv.exe" if os.name == "nt" else "uv")
            uv = default_uv if os.path.isfile(default_uv) else None
        if uv:
            env = {"HF_ENDPOINT": os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")}
            return _run([uv, "run", "--python", "3.11", "--with", "faster-whisper", "python", script] + rest, env=env)
        print("[main] 当前环境没有 faster-whisper，也没找到 uv。请先安装：python -m pip install faster-whisper", file=sys.stderr)
        return _run([py, script] + rest)

    if cmd == "download":
        return _run([sys.executable, os.path.join(ROOT, "download_models.py")] + rest)

    print(f"[main] 未知命令: {cmd}\n\n{USAGE}", file=sys.stderr)
    return 2


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    argv = sys.argv[1:]
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(USAGE)
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd == "version":
        print("ai-tts")
        return 0
    return _dispatch(cmd, rest, argv)


if __name__ == "__main__":
    sys.exit(main())