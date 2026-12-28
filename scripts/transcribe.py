#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""批量语音转写：给文件夹里的 wav 生成同名 .txt 文本（供训练数据集使用）。

依赖 faster-whisper（不要求装进 TTS venv；main.py 会在缺失时尝试用 uv 临时环境）：

    python main.py transcribe --data-dir data/voice
    python main.py transcribe --data-dir data/voice --language zh --model small --overwrite
    python main.py transcribe --data-dir data/voice --list-out data/voice.list --speaker speaker

生成的 `<stem>.txt` 是逐句初稿，**训练前必须人工校对**（同音字、数字、英文模型容易写错）。
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _die(msg: str) -> None:
    print(f"[transcribe] ERROR: {msg}", file=sys.stderr, flush=True)
    sys.exit(1)


def _clean_text(s: str) -> str:
    return " ".join(s.replace("\n", " ").split()).strip()


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="批量语音转写（faster-whisper），输出 wav 同名 .txt")
    ap.add_argument("--data-dir", required=True, help="wav 所在目录")
    ap.add_argument("--language", default="zh", help="语言代码（默认 zh）")
    ap.add_argument("--model", default="small", help="Whisper 模型（默认 small）")
    ap.add_argument("--device", default="cpu", help="faster-whisper 设备（默认 cpu）")
    ap.add_argument("--compute-type", default="int8", help="计算精度（默认 int8）")
    ap.add_argument("--download-root", default=os.path.join(ROOT, "test", "whisper_models"),
                    help="模型缓存目录（默认 test/whisper_models，已被 gitignore）")
    ap.add_argument("--overwrite", action="store_true", help="覆盖已有非空 .txt")
    ap.add_argument("--list-out", default="", help="可选：同时输出 GPT-SoVITS .list 文件")
    ap.add_argument("--speaker", default="speaker", help=".list 里的说话人字段（默认 speaker）")
    ap.add_argument("--lang-code", default="ZH", help=".list 里的语言字段（默认 ZH）")
    args = ap.parse_args()

    data_dir = os.path.abspath(args.data_dir)
    if not os.path.isdir(data_dir):
        _die(f"目录不存在：{data_dir}")
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    try:
        from faster_whisper import WhisperModel
    except Exception as e:
        _die(f"缺少 faster-whisper：{e}。可在仓库根目录运行 `uv run --python 3.11 --with faster-whisper "
             f"python scripts/transcribe.py --data-dir {args.data_dir}`，或 `python main.py transcribe ...`。")

    wavs = [os.path.join(data_dir, x) for x in sorted(os.listdir(data_dir)) if x.lower().endswith(".wav")]
    if not wavs:
        _die(f"目录里没有 wav：{data_dir}")

    model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type,
                         download_root=os.path.abspath(args.download_root))
    list_lines, done, skipped = [], 0, 0
    for wav in wavs:
        txt_path = os.path.splitext(wav)[0] + ".txt"
        text = ""
        if os.path.exists(txt_path) and os.path.getsize(txt_path) > 0 and not args.overwrite:
            with open(txt_path, encoding="utf-8-sig") as f:
                text = _clean_text(f.read())
            if text:
                skipped += 1
        if not text:
            segs, _info = model.transcribe(wav, language=args.language, beam_size=5, vad_filter=True)
            text = _clean_text("".join(s.text for s in segs))
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(text + "\n")
            done += 1
            print(f"[transcribe] {os.path.basename(wav)} -> {os.path.basename(txt_path)}  {text}", flush=True)
        list_lines.append(f"{wav}|{args.speaker}|{args.lang_code}|{text}")

    if args.list_out:
        out = os.path.abspath(args.list_out)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            f.write("\n".join(list_lines) + "\n")
        print(f"[transcribe] .list 已写出：{out}（训练前请逐条校对文本）", flush=True)
    print(f"[transcribe] 完成：新转写 {done} 条，跳过已有 {skipped} 条，共 {len(wavs)} 条。")
    return 0


if __name__ == "__main__":
    sys.exit(main())