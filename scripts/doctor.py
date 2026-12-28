#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""检查 ai-tts 当前环境：GPT-SoVITS 源码、模型、torch/设备、角色、训练底模。"""
from __future__ import annotations

import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.join(ROOT, "GPT-SoVITS")


def _ok(b) -> str:
    return "OK  " if b else "MISS"


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print(f"仓库根目录 : {ROOT}")
    print(f"Python     : {sys.executable}  ({sys.version.split()[0]})")
    print(f"GPT-SoVITS : {REPO}  [{_ok(os.path.isfile(os.path.join(REPO, 'webui.py')))}]")
    try:
        import torch
        print(f"torch      : {torch.__version__}  CUDA={torch.version.cuda}  cuda_available={torch.cuda.is_available()}")
        if torch.cuda.is_available():
            try:
                print(f"GPU        : {torch.cuda.get_device_name(0)}")
            except Exception:
                pass
    except Exception as e:
        print(f"torch      : 未安装或导入失败（{e}）")

    pm = os.path.join(REPO, "GPT_SoVITS", "pretrained_models")
    checks = {
        "GPT 底模 s1v3.ckpt": os.path.join(pm, "s1v3.ckpt"),
        "SoVITS 底模 s2Gv2ProPlus.pth": os.path.join(pm, "v2Pro", "s2Gv2ProPlus.pth"),
        "训练判别器 s2Dv2ProPlus.pth": os.path.join(pm, "v2Pro", "s2Dv2ProPlus.pth"),
        "SV 模型": os.path.join(pm, "sv", "pretrained_eres2netv2w24s4ep4.ckpt"),
        "中文 BERT": os.path.join(pm, "chinese-roberta-wwm-ext-large", "config.json"),
        "HuBERT": os.path.join(pm, "chinese-hubert-base", "config.json"),
        "G2PWModel": os.path.join(REPO, "GPT_SoVITS", "text", "G2PWModel", "g2pW.onnx"),
        "nltk_data (.venv)": os.path.join(REPO, ".venv", "nltk_data"),
        "CUDA 环境 .venv-gpu": os.path.join(REPO, ".venv-gpu"),
    }
    print("\n[模型与资源]")
    for name, p in checks.items():
        print(f"  [{_ok(os.path.exists(p))}] {name}: {p}")

    print("\n[示例角色]")
    try:
        sys.path.insert(0, os.path.join(ROOT, "test"))
        import say as saymod  # type: ignore
        reg = saymod.load_registry()
        for k, v in reg.items():
            print(f"  {k:<12} {v.get('display_name', ''):<8} ref={v.get('ref')}  base={v.get('_base', '')}")
        if not reg:
            print("  (没有登记角色)")
    except Exception as e:
        print(f"  读取角色表失败：{e}")

    print("\n[训练产物]")
    for pat in ("SoVITS_weights_v2ProPlus/*.pth", "GPT_weights_v2ProPlus/*.ckpt"):
        files = sorted(glob.glob(os.path.join(REPO, pat)), key=os.path.getmtime, reverse=True)[:5]
        print(f"  {pat}: {len(files)} 个最近文件")
        for p in files:
            print("    -", os.path.basename(p))
    return 0


if __name__ == "__main__":
    sys.exit(main())