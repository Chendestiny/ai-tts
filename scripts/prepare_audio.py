#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把原始录音整理成 GPT-SoVITS 好用的 WAV：32 kHz / 单声道 / PCM 16bit，可选按静音切片。

用法（推荐从仓库根目录通过统一入口）：

    python main.py audio --input raw --outdir data/voice
    python main.py audio --input raw --outdir data/voice --slice
    python main.py audio --input raw/a.m4a --outdir data/voice --slice --min-length-ms 3000

支持输入：wav / mp3 / m4a / flac / aac / ogg / opus（依赖 librosa + soundfile，
请通过 main.py 或 GPT-SoVITS 的 venv 运行）。
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.join(ROOT, "GPT-SoVITS")
SUPPORTED = {".wav", ".mp3", ".m4a", ".flac", ".aac", ".ogg", ".opus"}


def _die(msg: str) -> None:
    print(f"[audio] ERROR: {msg}", file=sys.stderr, flush=True)
    sys.exit(1)


def _load_audio(path: str, sr: int):
    try:
        import librosa
    except Exception as e:
        _die("缺少 librosa/soundfile。请用 `python main.py audio ...` 运行（会使用 GPT-SoVITS/.venv），"
             f"或先在 venv 里安装依赖：{e}")
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y


def _save_wav(path: str, y, sr: int) -> None:
    import soundfile as sf
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    sf.write(path, y, sr, subtype="PCM_16")


def _collect_inputs(inp: str) -> list[str]:
    if os.path.isfile(inp):
        return [inp] if os.path.splitext(inp)[1].lower() in SUPPORTED else []
    if not os.path.isdir(inp):
        _die(f"输入不存在：{inp}")
    files = []
    for name in sorted(os.listdir(inp)):
        p = os.path.join(inp, name)
        if os.path.isfile(p) and os.path.splitext(name)[1].lower() in SUPPORTED:
            files.append(p)
    return files


def _make_slicer(args):
    tools_dir = os.path.join(REPO, "tools")
    if os.path.isdir(tools_dir) and tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    try:
        from slicer2 import Slicer
    except Exception as e:
        _die(f"无法加载官方切片器 GPT-SoVITS/tools/slicer2.py：{e}。请先运行 setup 脚本准备 GPT-SoVITS/。")
    return Slicer(
        sr=args.sr,
        threshold=args.db_thresh,
        min_length=args.min_length_ms,
        min_interval=args.min_interval_ms,
        hop_size=10,
        max_sil_kept=args.max_sil_kept_ms,
    )


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="音频规范化（32 kHz 单声道 PCM16）与静音切片")
    ap.add_argument("--input", required=True, help="输入文件或目录")
    ap.add_argument("--outdir", required=True, help="输出目录")
    ap.add_argument("--slice", action="store_true", help="按静音把长音频切成小段（GPT-SoVITS 官方 slicer2）")
    ap.add_argument("--sr", type=int, default=32000, help="采样率（默认 32000）")
    ap.add_argument("--db-thresh", type=float, default=-40.0, help="静音阈值 dB（默认 -40）")
    ap.add_argument("--min-length-ms", type=int, default=4000, help="每段最短时长 ms（默认 4000）")
    ap.add_argument("--min-interval-ms", type=int, default=300, help="静音最短间隔 ms（默认 300）")
    ap.add_argument("--max-sil-kept-ms", type=int, default=500, help="段首尾最多保留的静音 ms（默认 500）")
    ap.add_argument("--trim-silence", action="store_true", help="不切片时也裁掉首尾静音")
    ap.add_argument("--overwrite", action="store_true", help="覆盖已存在的输出文件（默认跳过）")
    args = ap.parse_args()

    files = _collect_inputs(args.input)
    if not files:
        _die(f"没找到可处理的音频（支持 {', '.join(sorted(SUPPORTED))}）：{args.input}")
    os.makedirs(args.outdir, exist_ok=True)

    slicer = _make_slicer(args) if args.slice else None
    made, skipped, total_sec = 0, 0, 0.0

    for src in files:
        stem = os.path.splitext(os.path.basename(src))[0]
        y = _load_audio(src, args.sr)
        if args.trim_silence and not args.slice:
            try:
                import librosa
                y, _ = librosa.effects.trim(y, top_db=35)
            except Exception:
                pass
        if slicer is not None:
            raw_chunks = slicer.slice(y)
            # 官方 slicer2 返回 [(wav_chunk, start, end), ...]；兼容只返回 ndarray 的情况
            if raw_chunks and isinstance(raw_chunks[0], (tuple, list)):
                chunks = [c[0] for c in raw_chunks]
            else:
                chunks = list(raw_chunks or [])
            if not chunks:
                chunks = [y]
            names = [f"{stem}_{i:03d}.wav" for i in range(len(chunks))]
            data = chunks
        else:
            names = [f"{stem}.wav"]
            data = [y]
        for name, chunk in zip(names, data):
            dst = os.path.join(args.outdir, name)
            if os.path.exists(dst) and not args.overwrite:
                skipped += 1
                continue
            _save_wav(dst, chunk, args.sr)
            made += 1
            total_sec += len(chunk) / float(args.sr)
            print(f"[audio] {name}  {len(chunk) / args.sr:.2f}s", flush=True)

    print(f"[audio] 完成：生成 {made} 个，跳过 {skipped} 个，总时长 {total_sec:.1f}s → {os.path.abspath(args.outdir)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())