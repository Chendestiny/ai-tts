#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 GPT-SoVITS 微调数据集（1A 格式化：2-name2text / 3-bert / 4-cnhubert / 5-wav32k / 6-name2semantic / 7-sv_cn）。

输入二选一：
  1) --data-dir <目录>：目录里放 wav 和同名 .txt（逐句文本；也可放 .lab），自动生成 .list；
  2) --list-file <xxx.list>：GPT-SoVITS 标准格式，每行 `wav路径|说话人|语言|文本`
     （也兼容两段式 `wav路径|文本`，其余用 --speaker / --language 补）。

输出目录：GPT-SoVITS/logs/<exp-name>/（训练脚本也从这里读）。
默认会把音频统一重采样成 32 kHz / 单声道 / PCM16 并改成 ASCII 文件名，避免中文路径踩坑。

用法（在仓库根目录，通过 main.py 自动选对 venv）：
    python main.py prepare --data-dir data/voice --exp-name myvoice
    python main.py prepare --data-dir data/voice --exp-name myvoice --device cuda
    python main.py prepare --list-file data/voice.list --exp-name myvoice --force
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.join(ROOT, "GPT-SoVITS")
AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".aac", ".ogg", ".opus"}
LANG_MAP = {
    "zh": "zh", "cn": "zh", "chinese": "zh", "中文": "zh",
    "ja": "ja", "jp": "ja", "japanese": "ja", "日语": "ja",
    "en": "en", "english": "en", "英语": "en",
    "ko": "ko", "kr": "ko", "korean": "ko", "韩语": "ko",
    "yue": "yue", "粤语": "yue", "cantonese": "yue",
}


def _die(msg: str) -> None:
    print(f"[prepare] ERROR: {msg}", file=sys.stderr, flush=True)
    sys.exit(1)


def _norm_lang(s: str) -> str:
    k = (s or "zh").strip().lower()
    if k in LANG_MAP:
        return LANG_MAP[k]
    _die(f"不支持的语言：{s!r}（可用：zh / ja / en / ko / yue）")


def _clean_text(s: str) -> str:
    return " ".join((s or "").replace("|", "，").replace("\r", " ").replace("\n", " ").split()).strip()


def _read_sidecar(wav_path: str) -> str:
    stem = os.path.splitext(wav_path)[0]
    for ext in (".txt", ".lab"):
        p = stem + ext
        if os.path.isfile(p):
            with open(p, encoding="utf-8-sig", errors="replace") as f:
                return _clean_text(f.read())
    return ""


def load_entries(args) -> list[dict]:
    """返回 [{'wav': 绝对路径, 'speaker': str, 'lang': str, 'text': str}]。"""
    entries: list[dict] = []
    if args.data_dir:
        data_dir = os.path.abspath(args.data_dir)
        if not os.path.isdir(data_dir):
            _die(f"--data-dir 不存在：{data_dir}")
        for name in sorted(os.listdir(data_dir)):
            p = os.path.join(data_dir, name)
            if not os.path.isfile(p) or os.path.splitext(name)[1].lower() not in AUDIO_EXTS:
                continue
            text = _read_sidecar(p)
            if not text:
                print(f"[prepare] 跳过（没有同名 .txt/.lab 文本）：{name}", flush=True)
                continue
            entries.append({"wav": p, "speaker": args.speaker, "lang": _norm_lang(args.language), "text": text})
    elif args.list_file:
        lf = os.path.abspath(args.list_file)
        if not os.path.isfile(lf):
            _die(f"--list-file 不存在：{lf}")
        base = os.path.abspath(args.wav_dir) if args.wav_dir else os.path.dirname(lf)
        with open(lf, encoding="utf-8-sig", errors="replace") as f:
            for lineno, raw in enumerate(f, 1):
                line = raw.strip().lstrip("\ufeff")
                if not line or line.startswith("#"):
                    continue
                parts = line.split("|")
                if len(parts) >= 4:
                    w, spk, lang, text = parts[0].strip(), parts[1].strip(), parts[2].strip(), "|".join(parts[3:]).strip()
                elif len(parts) == 2:
                    w, spk, lang, text = parts[0].strip(), args.speaker, args.language, parts[1].strip()
                else:
                    print(f"[prepare] 跳过格式不对的第 {lineno} 行：{line[:80]}", flush=True)
                    continue
                wav = w if os.path.isabs(w) else os.path.join(base, w)
                if not os.path.isfile(wav):
                    print(f"[prepare] 跳过（音频不存在）：{wav}", flush=True)
                    continue
                text = _clean_text(text)
                if not text:
                    print(f"[prepare] 跳过（文本为空）：{wav}", flush=True)
                    continue
                entries.append({"wav": os.path.abspath(wav), "speaker": spk or args.speaker,
                                "lang": _norm_lang(lang or args.language), "text": text})
    else:
        _die("需要 --data-dir 或 --list-file 之一")
    return entries


def _normalize_one(src: str, dst: str) -> float:
    try:
        import soundfile as sf
        import librosa
    except Exception as e:
        _die(f"缺少 librosa / soundfile：{e}。请通过 `python main.py prepare ...` 运行（使用 GPT-SoVITS/.venv）。")
    y, sr = librosa.load(src, sr=32000, mono=True)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    sf.write(dst, y, 32000, subtype="PCM_16")
    return len(y) / 32000.0


def _cleanup_artifacts(exp_dir: str) -> None:
    for name in ("audio_norm", "dataset.list", "dataset_manifest.json", "2-name2text.txt",
                 "2-name2text-0.txt", "6-name2semantic.tsv", "6-name2semantic-0.tsv"):
        p = os.path.join(exp_dir, name)
        if os.path.isdir(p):
            shutil.rmtree(p, ignore_errors=True)
        elif os.path.exists(p):
            os.remove(p)
    for name in ("3-bert", "4-cnhubert", "5-wav32k", "7-sv_cn"):
        shutil.rmtree(os.path.join(exp_dir, name), ignore_errors=True)


def _run_official(script: str, env: dict, use_gpu: bool, step: str) -> None:
    e = dict(os.environ)
    e.update(env)
    e["PYTHONIOENCODING"] = "utf-8"
    e["PYTHONUTF8"] = "1"
    e.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    # 官方预处理脚本默认按当前目录找 text / feature_extractor / tools，需要显式加 PYTHONPATH
    pp = [REPO, os.path.join(REPO, "GPT_SoVITS")]
    if e.get("PYTHONPATH"):
        pp.append(e["PYTHONPATH"])
    e["PYTHONPATH"] = os.pathsep.join(pp)
    # Windows 上若 PATH 里只有 ffmpeg.cmd 包装器，subprocess 直接调 "ffmpeg" 可能找不到；
    # 尝试从包装器里解析出真正的 ffmpeg.exe 目录并放到 PATH 前面。
    if os.name == "nt":
        ff = shutil.which("ffmpeg")
        if ff and os.path.splitext(ff)[1].lower() in (".cmd", ".bat"):
            try:
                wrap = open(ff, encoding="utf-8", errors="ignore").read()
                m = re.search(r'([A-Za-z]:\\[^"\r\n]+?\.exe)', wrap)
                if m and os.path.isfile(m.group(1)):
                    e["PATH"] = os.path.dirname(m.group(1)) + os.pathsep + e.get("PATH", "")
            except OSError:
                pass
    if use_gpu:
        e["CUDA_VISIBLE_DEVICES"] = str(env.get("_CUDA_VISIBLE_DEVICES", "0"))
    else:
        e["CUDA_VISIBLE_DEVICES"] = ""  # 明确走 CPU，避免有卡机器误用 GPU
    cmd = [sys.executable, "-s", os.path.join("GPT_SoVITS", "prepare_datasets", script)]
    print(f"\n[prepare] === {step} ===\n[prepare] $ {' '.join(cmd)}", flush=True)
    t0 = time.time()
    p = subprocess.run(cmd, cwd=REPO, env=e)
    if p.returncode != 0:
        _die(f"{step} 失败（exit {p.returncode}）。看上面的日志；常见原因：缺模型（先运行 download --training）、"
             f"或文本里有生僻符号。修复后可加 --force 重跑。")
    print(f"[prepare] {step} 完成，用时 {time.time() - t0:.1f}s", flush=True)


def _check_models() -> None:
    need = {
        "中文 BERT": os.path.join(REPO, "GPT_SoVITS", "pretrained_models", "chinese-roberta-wwm-ext-large", "config.json"),
        "HuBERT": os.path.join(REPO, "GPT_SoVITS", "pretrained_models", "chinese-hubert-base", "config.json"),
        "SV 模型": os.path.join(REPO, "GPT_SoVITS", "pretrained_models", "sv", "pretrained_eres2netv2w24s4ep4.ckpt"),
        "SoVITS 底模": os.path.join(REPO, "GPT_SoVITS", "pretrained_models", "v2Pro", "s2Gv2ProPlus.pth"),
        "G2PWModel": os.path.join(REPO, "GPT_SoVITS", "text", "G2PWModel", "g2pW.onnx"),
    }
    missing = [f"{k}: {v}" for k, v in need.items() if not os.path.exists(v)]
    if missing:
        _die("缺少预训练资源：\n  " + "\n  ".join(missing) +
             "\n先运行 `python main.py download --training`（或 setup 脚本 + download_models 脚本）。")


def _detect_cuda(device: str) -> bool:
    if device == "cpu":
        return False
    if device in ("cuda", "gpu"):
        try:
            import torch
            if not torch.cuda.is_available():
                _die("指定了 GPU，但当前 Python 环境里 torch.cuda.is_available() 为 False；先建 CUDA 环境：setup_gpu.ps1 / setup_gpu.sh")
            return True
        except ImportError as e:
            _die(f"当前解释器没有 torch（{e}）；请用 `python main.py prepare --device cuda ...`")
    # auto
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="生成 GPT-SoVITS v2ProPlus 训练数据集")
    ap.add_argument("--data-dir", default="", help="wav + 同名 .txt/.lab 所在目录")
    ap.add_argument("--list-file", default="", help="或直接给 GPT-SoVITS .list 文件")
    ap.add_argument("--wav-dir", default="", help=".list 里相对路径的基准目录（默认 .list 所在目录）")
    ap.add_argument("--exp-name", default="myvoice", help="实验名（输出到 GPT-SoVITS/logs/<exp-name>/）")
    ap.add_argument("--speaker", default="speaker", help="自动建列表时的说话人字段（默认 speaker）")
    ap.add_argument("--language", default="zh", help="自动建列表时的语言（zh / ja / en / ko / yue）")
    ap.add_argument("--device", default="cpu", help="cpu / cuda / auto（默认 cpu）")
    ap.add_argument("--gpu", default="0", help="CUDA 卡号（默认 0）")
    ap.add_argument("--version", default="v2ProPlus", help="模型版本（默认 v2ProPlus）")
    ap.add_argument("--force", action="store_true", help="清掉旧数据集产物后重建（不会动 logs_s1/logs_s2 训练日志）")
    ap.add_argument("--no-normalize", action="store_true", help="不重采样音频，直接用 --data-dir/--list-file 里的 wav（需自行保证 32k 单声道）")
    ap.add_argument("--dry-run", action="store_true", help="只检查输入与路径，不写文件")
    args = ap.parse_args()

    exp = args.exp_name.strip()
    if not exp or any(c in exp for c in r'\/:*?"<>|'):
        _die(f"--exp-name 不合法：{args.exp_name!r}")
    if args.version != "v2ProPlus":
        _die("当前脚本只针对 v2ProPlus（其他版本需自行改底模与配置）。")

    entries = load_entries(args)
    if not entries:
        _die("没有可用训练条目：请检查 wav 是否配了同名 .txt 文本，或 .list 格式是否正确。")
    total_sec = 0.0
    for e in entries:
        try:
            import soundfile as sf
            total_sec += float(sf.info(e["wav"]).duration)
        except Exception:
            pass
    print(f"[prepare] 实验名={exp}  条目={len(entries)}  总时长≈{total_sec:.1f}s  设备={args.device}")
    print(f"[prepare] 输出目录：{os.path.join(REPO, 'logs', exp)}")

    if args.dry_run:
        print("[prepare] dry-run：只检查，不生成数据集。")
        return 0

    _check_models()
    use_gpu = _detect_cuda(args.device.lower())
    exp_dir = os.path.join(REPO, "logs", exp)
    os.makedirs(exp_dir, exist_ok=True)
    ready = (os.path.isfile(os.path.join(exp_dir, "2-name2text.txt"))
             and os.path.isfile(os.path.join(exp_dir, "6-name2semantic.tsv")))
    if ready and not args.force:
        print("[prepare] 数据集已存在（2-name2text.txt + 6-name2semantic.tsv）；跳过。要重建请加 --force。")
        return 0
    if args.force:
        _cleanup_artifacts(exp_dir)

    # 1) 规范化音频 + 生成 .list
    audio_dir = os.path.join(exp_dir, "audio_norm")
    os.makedirs(audio_dir, exist_ok=True)
    list_path = os.path.join(exp_dir, "dataset.list")
    manifest = []
    lines = []
    for i, e in enumerate(entries, 1):
        if args.no_normalize:
            wav_for_list = os.path.abspath(e["wav"])
            dur = 0.0
            try:
                import soundfile as sf
                dur = float(sf.info(wav_for_list).duration)
            except Exception:
                pass
        else:
            wav_for_list = os.path.join(audio_dir, f"utt_{i:04d}.wav")
            if not os.path.exists(wav_for_list):
                dur = _normalize_one(e["wav"], wav_for_list)
            else:
                dur = 0.0
                try:
                    import soundfile as sf
                    dur = float(sf.info(wav_for_list).duration)
                except Exception:
                    pass
        lines.append(f"{wav_for_list}|{e['speaker']}|{e['lang']}|{e['text']}")
        manifest.append({"index": i, "original": e["wav"], "normalized": wav_for_list,
                         "speaker": e["speaker"], "lang": e["lang"], "duration_s": round(dur, 2),
                         "text": e["text"]})
        print(f"[prepare] [{i}/{len(entries)}] {os.path.basename(e['wav'])}  {dur:.2f}s  {e['text'][:36]}", flush=True)

    with open(list_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(exp_dir, "dataset_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    inp_wav_dir = "" if args.no_normalize else audio_dir

    # 2) 1-get-text（BERT 特征 + 音素）
    bert_dir = os.path.join("GPT_SoVITS", "pretrained_models", "chinese-roberta-wwm-ext-large")
    hubert_dir = os.path.join("GPT_SoVITS", "pretrained_models", "chinese-hubert-base")
    sv_path = os.path.join("GPT_SoVITS", "pretrained_models", "sv", "pretrained_eres2netv2w24s4ep4.ckpt")
    s2g = os.path.join("GPT_SoVITS", "pretrained_models", "v2Pro", "s2Gv2ProPlus.pth")
    s2cfg = os.path.join("GPT_SoVITS", "configs", "s2v2ProPlus.json")
    base_env = {
        "inp_text": list_path, "inp_wav_dir": inp_wav_dir, "exp_name": exp, "opt_dir": exp_dir,
        "i_part": "0", "all_parts": "1", "version": args.version,
        "is_half": "True" if use_gpu else "False", "_CUDA_VISIBLE_DEVICES": str(args.gpu),
    }
    part_text = os.path.join(exp_dir, "2-name2text-0.txt")
    if os.path.exists(part_text):
        os.remove(part_text)
    _run_official("1-get-text.py", dict(base_env, bert_pretrained_dir=bert_dir), use_gpu, "1/4 文本音素 + BERT 特征")
    final_text = os.path.join(exp_dir, "2-name2text.txt")
    if os.path.exists(part_text):
        with open(part_text, encoding="utf-8") as f:
            txt = f.read().strip("\n")
        os.remove(part_text)
        if not txt.strip():
            _die("1-get-text 输出为空：请检查文本语言与生僻符号。")
        with open(final_text, "w", encoding="utf-8") as f:
            f.write(txt + "\n")
    if not os.path.isfile(final_text) or os.path.getsize(final_text) == 0:
        _die("没有生成 2-name2text.txt")

    # 3) HuBERT SSL 特征 + 32k wav
    _run_official("2-get-hubert-wav32k.py",
                  dict(base_env, cnhubert_base_dir=hubert_dir, sv_path=sv_path), use_gpu, "2/4 HuBERT 特征 + 32k wav")
    n_wav32 = len([x for x in os.listdir(os.path.join(exp_dir, "5-wav32k")) if os.path.isfile(os.path.join(exp_dir, "5-wav32k", x))]) if os.path.isdir(os.path.join(exp_dir, "5-wav32k")) else 0
    n_hub = len([x for x in os.listdir(os.path.join(exp_dir, "4-cnhubert")) if os.path.isfile(os.path.join(exp_dir, "4-cnhubert", x))]) if os.path.isdir(os.path.join(exp_dir, "4-cnhubert")) else 0
    if n_wav32 < len(entries) or n_hub < len(entries):
        _die(f"HuBERT 步骤产物不完整：5-wav32k={n_wav32}/{len(entries)}，4-cnhubert={n_hub}/{len(entries)}。\n"
             "  该官方脚本会吞掉单条异常并照常退出 0；最常见原因是找不到 ffmpeg 可执行文件（Windows 需 ffmpeg.exe 在 PATH），"
             "或音频太短/过大被过滤。修好后加 --force 重跑。")

    # 4) SV 说话人向量（v2ProPlus 需要）
    _run_official("2-get-sv.py", dict(base_env, sv_path=sv_path), use_gpu, "3/4 说话人向量 SV")
    sv_dir = os.path.join(exp_dir, "7-sv_cn")
    n_sv = len([x for x in os.listdir(sv_dir) if os.path.isfile(os.path.join(sv_dir, x))]) if os.path.isdir(sv_dir) else 0
    if n_sv < len(entries):
        _die(f"说话人向量（7-sv_cn）不完整：{n_sv}/{len(entries)}。该官方脚本同样会吞异常退出 0，"
             "请检查上面的 traceback（常见为 5-wav32k 缺失或 SV 模型路径不对）；修复后加 --force 重跑。")

    # 5) 语义 token
    part_sem = os.path.join(exp_dir, "6-name2semantic-0.tsv")
    if os.path.exists(part_sem):
        os.remove(part_sem)
    _run_official("3-get-semantic.py",
                  dict(base_env, pretrained_s2G=s2g, s2config_path=s2cfg), use_gpu, "4/4 语义 Token")
    final_sem = os.path.join(exp_dir, "6-name2semantic.tsv")
    if os.path.exists(part_sem):
        with open(part_sem, encoding="utf-8") as f:
            body = f.read().strip("\n")
        os.remove(part_sem)
        with open(final_sem, "w", encoding="utf-8") as f:
            f.write("item_name\tsemantic_audio\n" + body + "\n")
    if not os.path.isfile(final_sem) or os.path.getsize(final_sem) == 0:
        _die("没有生成 6-name2semantic.tsv")

    n_text = sum(1 for _ in open(final_text, encoding="utf-8"))
    n_sem = max(0, sum(1 for _ in open(final_sem, encoding="utf-8")) - 1)
    if n_text < len(entries) or n_sem < len(entries):
        _die(f"语义/音素产物不完整：2-name2text={n_text}，6-name2semantic={n_sem}，输入条目={len(entries)}。\n"
             "  官方预处理脚本会吞掉单条异常并退出 0；请回看上面日志里的 traceback，修复后加 --force 重跑。")
    print(f"\n[prepare] 数据集就绪：{exp_dir}")
    print(f"[prepare] 2-name2text.txt={n_text} 条；6-name2semantic.tsv={n_sem} 条；wav32k={len(os.listdir(os.path.join(exp_dir, '5-wav32k')))} 个")
    print(f"[prepare] 下一步训练：python main.py train --exp-name {exp} --device {'cuda' if use_gpu else 'cpu'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())