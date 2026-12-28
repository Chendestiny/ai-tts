#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""跨平台下载 GPT-SoVITS v2ProPlus 推理/训练所需模型与前端资源（ModelScope 源）。

在仓库根目录运行：
    python main.py download                # 推理最小集（约 2 GB）
    python main.py download --training     # 额外下载训练判别器 s2Dv2ProPlus.pth（约 200 MB）
    python download_models.py --root . --training

Windows 也可继续用 .\\download_models.ps1（支持 -Training）。已下载且大于 100 KB 的文件会自动跳过；
压缩包解压到 GPT-SoVITS/GPT_SoVITS/text 与各 venv 目录（不再需要可删压缩包）。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
BASE = "https://www.modelscope.cn/models/XXXXRT/GPT-SoVITS-Pretrained/resolve/master/"


def _log(msg: str) -> None:
    print(f"[download] {msg}", flush=True)


def _download(url: str, dest: str) -> None:
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    if os.path.exists(tmp):
        try:
            os.remove(tmp)
        except OSError:
            pass
    _log(f"GET {url}")
    t0 = time.time()
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
            total = int(r.headers.get("Content-Length") or 0)
            got = 0
            last = 0.0
            while True:
                chunk = r.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                got += len(chunk)
                now = time.time()
                if now - last > 2:
                    last = now
                    pct = f"{got * 100 / total:.0f}%" if total else "?"
                    mb = got / (1024 * 1024)
                    _log(f"  {os.path.basename(dest)} {mb:.1f} MB ({pct})")
        os.replace(tmp, dest)
        _log(f"  done {os.path.basename(dest)}  {os.path.getsize(dest) / 1048576:.1f} MB  {time.time() - t0:.1f}s")
    except Exception as e:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
        raise RuntimeError(f"下载失败：{url}\n  {e}\n  可设 HTTPS_PROXY / HTTP_PROXY 后重试，或手动下载到 {dest}") from e


def get_file(rel: str, dest: str) -> None:
    # 下载先写 .part 再一次性改名，所以已存在的目标文件就是完整文件（小 json 也跳过）
    if os.path.isfile(dest) and os.path.getsize(dest) > 0:
        _log(f"skip {rel} (exists, {os.path.getsize(dest) / 1048576:.2f} MB)")
        return
    _download(BASE + rel, dest)


def extract_zip(zip_path: str, dest: str, marker: str, label: str) -> None:
    if os.path.exists(marker):
        _log(f"skip extract {label} (exists)")
        return
    os.makedirs(dest, exist_ok=True)
    _log(f"extract {os.path.basename(zip_path)} -> {dest}")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(dest)
    _log(f"extract {label} done")


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="下载 GPT-SoVITS v2ProPlus 模型与前端资源")
    ap.add_argument("--root", default=ROOT, help="ai-tts 仓库根目录（默认脚本所在目录）")
    ap.add_argument("--training", action="store_true", help="同时下载微调所需的 s2Dv2ProPlus.pth")
    ap.add_argument("--no-extract", action="store_true", help="只下载压缩包，不解压")
    ap.add_argument("--keep-zips", action="store_true", help="解压后保留 zip（默认保留；传 --purge-zips 才删）")
    ap.add_argument("--purge-zips", action="store_true", help="解压成功后删除 zip 包")
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    repo = os.path.join(root, "GPT-SoVITS")
    if not os.path.isdir(repo):
        _log(f"ERROR: 没找到 {repo}。先运行 setup_cpu.ps1 / setup_gpu.ps1 / setup_gpu.sh 获取官方源码。")
        return 1
    pm = os.path.join(repo, "GPT_SoVITS", "pretrained_models")

    items = [
        ("pretrained_models/s1v3.ckpt", os.path.join(pm, "s1v3.ckpt")),
        ("pretrained_models/v2Pro/s2Gv2ProPlus.pth", os.path.join(pm, "v2Pro", "s2Gv2ProPlus.pth")),
    ]
    if args.training:
        items.append(("pretrained_models/v2Pro/s2Dv2ProPlus.pth", os.path.join(pm, "v2Pro", "s2Dv2ProPlus.pth")))
    items += [
        ("pretrained_models/sv/pretrained_eres2netv2w24s4ep4.ckpt", os.path.join(pm, "sv", "pretrained_eres2netv2w24s4ep4.ckpt")),
        ("pretrained_models/chinese-hubert-base/config.json", os.path.join(pm, "chinese-hubert-base", "config.json")),
        ("pretrained_models/chinese-hubert-base/preprocessor_config.json", os.path.join(pm, "chinese-hubert-base", "preprocessor_config.json")),
        ("pretrained_models/chinese-hubert-base/pytorch_model.bin", os.path.join(pm, "chinese-hubert-base", "pytorch_model.bin")),
        ("pretrained_models/chinese-roberta-wwm-ext-large/config.json", os.path.join(pm, "chinese-roberta-wwm-ext-large", "config.json")),
        ("pretrained_models/chinese-roberta-wwm-ext-large/pytorch_model.bin", os.path.join(pm, "chinese-roberta-wwm-ext-large", "pytorch_model.bin")),
        ("pretrained_models/chinese-roberta-wwm-ext-large/tokenizer.json", os.path.join(pm, "chinese-roberta-wwm-ext-large", "tokenizer.json")),
        ("pretrained_models/fast_langdetect/lid.176.ftz", os.path.join(pm, "fast_langdetect", "lid.176.ftz")),
    ]
    try:
        for rel, dest in items:
            get_file(rel, dest)
        gz = os.path.join(root, "G2PWModel.zip")
        nz = os.path.join(root, "nltk_data.zip")
        get_file("G2PWModel.zip", gz)
        get_file("nltk_data.zip", nz)
    except Exception as e:
        _log(f"ERROR: {e}")
        return 1

    if not args.no_extract:
        try:
            extract_zip(gz, os.path.join(repo, "GPT_SoVITS", "text"),
                        os.path.join(repo, "GPT_SoVITS", "text", "G2PWModel", "g2pW.onnx"), "G2PWModel")
            for venv_name in (".venv", ".venv-gpu"):
                vd = os.path.join(repo, venv_name)
                if os.path.isdir(vd):
                    extract_zip(nz, vd, os.path.join(vd, "nltk_data"), f"nltk_data -> {venv_name}")
            if not any(os.path.isdir(os.path.join(repo, v)) for v in (".venv", ".venv-gpu")):
                _log("提示：还没有 .venv / .venv-gpu，装好环境后重跑本脚本即可解压 nltk_data（zip 已下载）。")
        except Exception as e:
            _log(f"ERROR 解压失败：{e}")
            return 1
        if args.purge_zips:
            for z in (gz, nz):
                try:
                    if os.path.exists(z):
                        os.remove(z)
                        _log(f"removed {os.path.basename(z)}")
                except OSError:
                    pass

    _log("ALL DONE" + ("（含训练判别器 s2Dv2ProPlus.pth）" if args.training else "（推理最小集；微调请加 --training）"))
    return 0


if __name__ == "__main__":
    sys.exit(main())