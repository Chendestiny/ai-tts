# -*- coding: utf-8 -*-
"""GPT-SoVITS v2ProPlus 推理基准测试（CPU / CUDA / 历史 DirectML 兼容；可指定微调权重）"""
import os, sys, time, json, argparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.join(ROOT, "GPT-SoVITS")
ORIG_CWD = os.getcwd()
os.chdir(REPO)
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "GPT_SoVITS"))

import numpy as np
import soundfile as sf
import torch

p = argparse.ArgumentParser(description="GPT-SoVITS v2ProPlus 推理（默认权重或微调权重）")
p.add_argument("--device", default="cpu")          # cpu（默认）/ cuda（NVIDIA）/ dml（历史备用，见 docs/06-DirectML备用与排错.md）
p.add_argument("--tag", default="cpu")
p.add_argument("--version", default="v2ProPlus", help="模型版本（默认 v2ProPlus）")
p.add_argument("--ref", default=os.path.join(ROOT, "test", "ref", "ref_xiaoyi.wav"))
p.add_argument("--ref_text", default="你好呀，今天也要元气满满的哦！不管遇到什么困难，我都会一直陪着你的，我们一起加油吧！")
p.add_argument("--text", default="", help="要合成的目标文本（留空 = 用脚本内置的默认可爱风文本）")
p.add_argument("--temperature", type=float, default=1.0, help="采样温度（默认 1.0；调低更稳）")
p.add_argument("--top_k", type=int, default=5, help="top_k（默认 5）")
p.add_argument("--top_p", type=float, default=1.0, help="top_p（默认 1.0）")
p.add_argument("--seed", type=int, default=42, help="随机种子（默认 42）")
p.add_argument("--outdir", default=os.path.join(ROOT, "test", "out"))
p.add_argument("--runs", type=int, default=2)
p.add_argument("--t2s-weights", default="", help="GPT(s1) 权重 .ckpt；默认用自带 v2ProPlus 底模")
p.add_argument("--vits-weights", default="", help="SoVITS(s2) 权重 .pth；默认用自带 v2ProPlus 底模")
p.add_argument("--is-half", action="store_true", help="CUDA 上半精度推理（省显存，可能略降音质）")
args = p.parse_args()

def _resolve_path(path_value, default_value):
    """用户显式传入的相对路径按调用时工作目录解析；默认值保持仓库内相对路径。"""
    if not path_value:
        return default_value
    if os.path.isabs(path_value):
        return path_value
    cand = os.path.abspath(os.path.join(ORIG_CWD, path_value))
    if os.path.exists(cand):
        return cand
    cand_repo = os.path.join(REPO, path_value)
    return cand_repo if os.path.exists(cand_repo) else cand

args.ref = _resolve_path(args.ref if args.ref != os.path.join(ROOT, "test", "ref", "ref_xiaoyi.wav") else "", os.path.join(ROOT, "test", "ref", "ref_xiaoyi.wav"))
args.outdir = _resolve_path(args.outdir if args.outdir != os.path.join(ROOT, "test", "out") else "", os.path.join(ROOT, "test", "out"))
t2s_weights = _resolve_path(args.t2s_weights, "GPT_SoVITS/pretrained_models/s1v3.ckpt")
vits_weights = _resolve_path(args.vits_weights, "GPT_SoVITS/pretrained_models/v2Pro/s2Gv2ProPlus.pth")
if args.device == "gpu":
    args.device = "cuda"
if args.device == "auto":
    args.device = "cuda" if torch.cuda.is_available() else "cpu"
if args.device == "cuda" and not torch.cuda.is_available():
    print("[bench] ERROR: 指定了 --device cuda，但当前环境 torch.cuda.is_available() 为 False；"
          "请用 setup_gpu.ps1 / setup_gpu.sh 建 CUDA 环境，或改用 --device cpu", file=sys.stderr)
    sys.exit(2)

os.makedirs(args.outdir, exist_ok=True)

TEXT = args.text or "你好呀，今天也要元气满满的哦！不管遇到什么困难，我都会一直陪着你的，我们一起加油吧！加油加油！"

from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config
import GPT_SoVITS.TTS_infer_pack.TTS as ttsmod

def _is_dml(dev):
    return "privateuseone" in str(dev)

if args.device == "dml":
    # 1) torch.stft 产生 complex 张量，DirectML 不支持会直接 abort —— 放到 CPU 算
    _orig_spec = ttsmod.spectrogram_torch
    def _spec_cpu(audio, *a, **k):
        if _is_dml(audio.device):
            return _orig_spec(audio.cpu().float(), *a, **k)
        return _orig_spec(audio, *a, **k)
    ttsmod.spectrogram_torch = _spec_cpu
    # 2) 重采样（torchaudio.transforms.Resample / resampy 索引算子）也放 CPU，再搬回 GPU
    _orig_resample = ttsmod.resample
    def _resample_cpu(audio_tensor, sr0, sr1, device, match_librosa=False):
        if _is_dml(device):
            out = _orig_resample(audio_tensor.cpu(), sr0, sr1, torch.device("cpu"), match_librosa=match_librosa)
            return out.to(device)
        return _orig_resample(audio_tensor, sr0, sr1, device, match_librosa=match_librosa)
    ttsmod.resample = _resample_cpu
    # 3) SV 的 fbank 特征（内部用 STFT/complex）放到 CPU 算，再交给 GPU 上的模型
    import sv as svmod
    import kaldi as _Kaldi
    def _sv_embed(self, wav):
        with torch.no_grad():
            wav_cpu = wav.cpu()
            if self.is_half:
                wav_cpu = wav_cpu.half()
            feat = torch.stack([_Kaldi.fbank(w0.unsqueeze(0), num_mel_bins=80, sample_frequency=16000, dither=0) for w0 in wav_cpu])
            p = next(self.embedding_model.parameters())
            feat = feat.to(device=p.device, dtype=p.dtype)
            return self.embedding_model.forward3(feat)
    svmod.SV.compute_embedding3 = _sv_embed

device = args.device
if device == "dml":
    import torch_directml
    _cls = torch_directml.PrivateUse1Module
    _orig_dml_device = _cls.device
    def _dml_device(device_id=None):
        # torch._utils._to 会传 torch.device 进来，DirectML 的实现只认 int
        if isinstance(device_id, torch.device):
            device_id = device_id.index if device_id.index is not None else 0
        return _orig_dml_device(device_id)
    _cls.device = staticmethod(_dml_device)
    torch_directml.device = _dml_device
    # torch.load 直接反序列化到 privateuseone 会崩（0xC0000005），统一先落 CPU
    _orig_torch_load = torch.load
    def _torch_load(*a, **kw):
        ml = kw.get("map_location")
        if ml is not None and "privateuseone" in str(ml):
            kw["map_location"] = "cpu"
        return _orig_torch_load(*a, **kw)
    torch.load = _torch_load
    # DirectML 的 scatter 不支持 one_hot，挪到 CPU 算再搬回
    import torch.nn.functional as _F
    _orig_one_hot = _F.one_hot
    def _one_hot(t, num_classes=-1):
        if getattr(t, "device", None) is not None and t.device.type == "privateuseone":
            return _orig_one_hot(t.cpu(), num_classes).to(t.device)
        return _orig_one_hot(t, num_classes)
    _F.one_hot = _one_hot
    device = torch_directml.device()

config = {
    "custom": {
        "device": str(device),
        "is_half": bool(args.is_half and args.device == "cuda"),
        "version": args.version,
        "t2s_weights_path": t2s_weights,
        "vits_weights_path": vits_weights,
        "bert_base_path": "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large",
        "cnhuhbert_base_path": "GPT_SoVITS/pretrained_models/chinese-hubert-base",
    }
}

t0 = time.time()
tts = TTS(TTS_Config(config))
load_time = time.time() - t0
print(f"[load] {load_time:.2f}s  device={device}", flush=True)

inputs = {
    "text": TEXT,
    "text_lang": "zh",
    "ref_audio_path": args.ref,
    "prompt_text": args.ref_text,
    "prompt_lang": "zh",
    "top_k": args.top_k,
    "top_p": args.top_p,
    "temperature": args.temperature,
    "text_split_method": "cut5",
    "batch_size": 1,
    "speed_factor": 1.0,
    "split_bucket": False,
    "return_fragments": False,
    "fragment_interval": 0.3,
    "seed": args.seed,
    "parallel_infer": True,
    "repetition_penalty": 1.35,
    "sample_steps": 32,
    "super_sampling": False,
}

results = []
for i in range(args.runs):
    t1 = time.time()
    audio = None
    sr = 32000
    for sr_, a in tts.run(inputs):
        sr, audio = sr_, a
    dt = time.time() - t1
    dur = len(audio) / sr
    rtf = dt / dur
    results.append({"run": i, "synth_s": round(dt, 3), "audio_s": round(dur, 2), "rtf": round(rtf, 3)})
    print(f"[run {i}] synth={dt:.2f}s audio={dur:.2f}s RTF={rtf:.3f}", flush=True)
    out = os.path.join(args.outdir, f"{args.tag}_run{i}.wav")
    sf.write(out, audio, sr)
    print("saved", out, flush=True)

summary = {"tag": args.tag, "device": str(device), "torch": torch.__version__,
           "version": args.version, "t2s_weights": t2s_weights, "vits_weights": vits_weights,
           "is_half": bool(args.is_half and args.device == "cuda"),
           "load_s": round(load_time, 2), "runs": results}
with open(os.path.join(args.outdir, f"bench_{args.tag}.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print("SUMMARY", json.dumps(summary, ensure_ascii=False))