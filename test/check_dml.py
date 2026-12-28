# -*- coding: utf-8 -*-
import time, torch, numpy as np, soundfile as sf
from pathlib import Path
import torch_directml

dev = torch_directml.device()
out_dir = Path(__file__).resolve().parent / "out"

# 1) 合成音频一致性对比（先分别用 cpu / dml 跑 bench_tts.py，产物放 test/out/）
a, sr = sf.read(out_dir / "cpu_run0.wav")
b, sr2 = sf.read(out_dir / "dml_run0.wav")
n = min(len(a), len(b))
a, b = a[:n].astype("float64"), b[:n].astype("float64")
corr = float(np.corrcoef(a, b)[0, 1])
import scipy.signal as ss
c = ss.correlate(b, a, mode="full")
lag = int(np.argmax(np.abs(c)) - (n - 1))
print(f"audio compare: len cpu={len(a)} dml={len(b)} corr@0={corr:.4f} best_lag={lag} corr_max={float(np.abs(c).max()/np.sqrt((a*a).sum()*(b*b).sum())):.4f}")

# 2) 算力微基准
for N, iters in [(1024, 300), (2048, 100)]:
    x = torch.randn(N, N); y = torch.randn(N, N)
    xd, yd = x.to(dev), y.to(dev)
    # warmup
    for _ in range(5): _ = xd @ yd
    torch_directml.synchronize() if hasattr(torch_directml, "synchronize") else None
    t = time.time()
    for _ in range(iters): z = xd @ yd
    t_dml = time.time() - t
    try:
        z.cpu()
    except Exception: pass
    t = time.time()
    for _ in range(iters): zc = x @ y
    t_cpu = time.time() - t
    flops = 2 * N**3 * iters
    print(f"matmul fp32 {N}x{N} x{iters}: DML {t_dml:.2f}s ({flops/t_dml/1e9:.1f} GFLOPS) | CPU {t_cpu:.2f}s ({flops/t_cpu/1e9:.1f} GFLOPS) | 加速 {t_cpu/t_dml:.1f}x")
print("gpu_memory MB:", torch_directml.gpu_memory())