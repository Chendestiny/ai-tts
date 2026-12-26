# -*- coding: utf-8 -*-
"""说话人相似度打分（CPU）

用 GPT-SoVITS 自带的 SV 模型（ERes2NetV2，pretrained_models/sv/pretrained_eres2netv2w24s4ep4.ckpt）
计算「生成音频」与「参考音」的说话人余弦相似度（越高越像；同一个人一般 0.6+，越高越好）。

用法：
    python test/speaker_sim.py <ref.wav> <cand1.wav> [cand2.wav ...]
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.join(ROOT, "GPT-SoVITS")
os.chdir(REPO)
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "GPT_SoVITS"))

import numpy as np
import soundfile as sf
import torch
import torchaudio
from sv import SV


def load16k(path):
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(1)
    t = torch.from_numpy(np.ascontiguousarray(y)).unsqueeze(0)  # (1, T)
    if sr != 16000:
        t = torchaudio.functional.resample(t, sr, 16000)
    return t


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    sv = SV("cpu", False)

    def emb(path):
        with torch.no_grad():
            e = sv.compute_embedding3(load16k(path)).reshape(-1).float()
        return e / e.norm()

    ref_path = sys.argv[1]
    ref = emb(ref_path)
    print(f"REF  {os.path.basename(ref_path)}")
    rows = []
    for p in sys.argv[2:]:
        cos = float(torch.dot(ref, emb(p)))
        rows.append((cos, p))
    for cos, p in sorted(rows, reverse=True):
        print(f"{cos:.3f}  {os.path.basename(p)}")


if __name__ == "__main__":
    main()