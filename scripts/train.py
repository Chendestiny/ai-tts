#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GPT-SoVITS v2ProPlus 微调（CPU / GPU 共用；GPU 为推荐路线）。

流程：数据预处理（可选，调用 prepare_dataset.py）→ SoVITS (s2) → GPT (s1) → 输出权重到
GPT-SoVITS/SoVITS_weights_v2ProPlus/ 与 GPT-SoVITS/GPT_weights_v2ProPlus/。

常用：
    python main.py train --data-dir data/voice --exp-name myvoice --device gpu
    python main.py train --exp-name myvoice --device cpu --epochs-s2 2 --epochs-s1 2 --batch-size-s2 1 --batch-size-s1 1
    python main.py train --exp-name myvoice --device gpu --stage s2
    python main.py train --exp-name myvoice --device gpu --stage s1
    python main.py train --exp-name myvoice --device gpu --dry-run       # 只生成配置，不训练

注意：
  - CPU 训练仅适合小数据冒烟/验证（非常慢）；正式微调请用 6–8 GB 以上显存的 NVIDIA 卡。
  - SoVITS 与 GPT 是两个独立阶段；默认 all（先 s2 再 s1）。已训练完一端可只跑另一端。
  - 训练产物在 GPT-SoVITS/ 内，不入 git。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time


def _die(msg: str) -> None:
    print(f"[train] ERROR: {msg}", file=sys.stderr, flush=True)
    sys.exit(1)


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.join(ROOT, "GPT-SoVITS")


def _resolve_device(device: str) -> tuple[str, bool]:
    """返回 (规范化 device, 是否使用 CUDA)。"""
    try:
        import torch
    except Exception as e:
        _die(f"当前解释器没有 torch：{e}。请通过 `python main.py train ...` 运行（会自动选 GPT-SoVITS/.venv 或 .venv-gpu）。")
    dev = (device or "auto").lower()
    if dev == "gpu":
        dev = "cuda"
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        if not torch.cuda.is_available():
            _die("选择 GPU 训练，但当前 Python 环境 torch.cuda.is_available() 为 False。\n"
                 "  - 本机 N 卡：先运行 .\\setup_gpu.ps1（或 bash setup_gpu.sh）建好 CUDA 环境\n"
                 "  - 当前 torch：" + str(torch.__version__) + " CUDA=" + str(torch.version.cuda))
        return "cuda", True
    if dev == "cpu":
        return "cpu", False
    _die(f"不支持 --device {device!r}（可用：cpu / cuda / gpu / auto）")


def _check_weights(version: str, stage: str) -> None:
    pm = os.path.join(REPO, "GPT_SoVITS", "pretrained_models")
    need = {}
    if stage in ("all", "s2"):
        need["SoVITS G 底模"] = os.path.join(pm, "v2Pro", "s2Gv2ProPlus.pth")
        need["SoVITS D 底模"] = os.path.join(pm, "v2Pro", "s2Dv2ProPlus.pth")
    if stage in ("all", "s1"):
        need["GPT 底模"] = os.path.join(pm, "s1v3.ckpt")
    missing = [f"{k}: {v}" for k, v in need.items() if not os.path.isfile(v)]
    if missing:
        _die("缺少训练底模：\n  " + "\n  ".join(missing) +
             "\n请先运行 `python main.py download --training`（或 .\\download_models.ps1 -Training / "
             "python download_models.py --training）。")


def _check_dataset(exp_dir: str) -> None:
    need = [
        os.path.join(exp_dir, "2-name2text.txt"),
        os.path.join(exp_dir, "6-name2semantic.tsv"),
        os.path.join(exp_dir, "5-wav32k"),
        os.path.join(exp_dir, "4-cnhubert"),
    ]
    missing = [p for p in need if not os.path.exists(p)]
    if missing:
        _die("数据集还没准备好：\n  " + "\n  ".join(missing) +
             "\n先运行 `python main.py prepare --data-dir <wav+txt目录> --exp-name " + os.path.basename(exp_dir) + "`，"
             "或给 train 加 --data-dir 让它自动准备。")


def _run(cmd: list[str], env: dict, title: str) -> None:
    print(f"\n[train] === {title} ===\n[train] $ {' '.join(cmd)}", flush=True)
    e = dict(os.environ)
    e.update(env)
    e["PYTHONPATH"] = REPO + (os.pathsep + e["PYTHONPATH"] if e.get("PYTHONPATH") else "")
    e["PYTHONIOENCODING"] = "utf-8"
    e["PYTHONUTF8"] = "1"
    e.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    t0 = time.time()
    p = subprocess.run(cmd, cwd=REPO, env=e)
    if p.returncode != 0:
        _die(f"{title} 失败（exit {p.returncode}）。看上面的日志；显存不够就减小 batch size，"
             f"数据问题回看 prepare 步骤。")
    print(f"[train] {title} 完成，用时 {time.time() - t0:.1f}s", flush=True)


def _latest_weight(folder: str, exp: str, ext: str) -> str:
    files = []
    if os.path.isdir(folder):
        for p in glob.glob(os.path.join(folder, f"*{exp}*{ext}")):
            files.append(p)
        # 兜底：某些版本文件名可能不含 exp，只取目录里最新的对应扩展名（仅当目录只有本实验时才有意义）
    files.sort(key=os.path.getmtime, reverse=True)
    return files[0] if files else ""


def _rel(p: str) -> str:
    if not p:
        return ""
    try:
        r = os.path.relpath(p, ROOT)
        return r.replace("\\", "/") if not r.startswith("..") else p
    except Exception:
        return p


def _write_result(exp_dir: str, exp: str, device: str, version: str, stage: str, extra: dict) -> dict:
    path = os.path.join(exp_dir, "train_result.json")
    data = {}
    if os.path.isfile(path):
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            data = {}
    data.update({"exp_name": exp, "device": device, "version": version,
                 "last_stage": stage, "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    data.update(extra)
    vits = _latest_weight(os.path.join(REPO, f"SoVITS_weights_{version}"), exp, ".pth")
    t2s = _latest_weight(os.path.join(REPO, f"GPT_weights_{version}"), exp, ".ckpt")
    if vits:
        data["vits_weights"] = _rel(vits)
    if t2s:
        data["t2s_weights"] = _rel(t2s)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return data


def _prepare_from_data_dir(args, exp_dir: str, use_cuda: bool) -> None:
    ready = (os.path.isfile(os.path.join(exp_dir, "2-name2text.txt"))
             and os.path.isfile(os.path.join(exp_dir, "6-name2semantic.tsv")))
    if ready and not args.rebuild_data:
        print(f"[train] 数据集已存在：{exp_dir}（加 --rebuild-data 可重建）", flush=True)
        return
    script = os.path.join(ROOT, "scripts", "prepare_dataset.py")
    cmd = [sys.executable, script, "--data-dir", args.data_dir, "--exp-name", args.exp_name,
           "--speaker", args.speaker, "--language", args.language,
           "--device", "cuda" if use_cuda else "cpu", "--gpu", str(args.gpu), "--version", args.version]
    if args.rebuild_data:
        cmd.append("--force")
    print(f"[train] 先准备训练数据集：{' '.join(cmd)}", flush=True)
    p = subprocess.run(cmd, cwd=ROOT, env=dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1"))
    if p.returncode != 0:
        _die("数据集准备失败；修复后再重试 train。")


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="GPT-SoVITS v2ProPlus 微调（CPU / GPU）")
    ap.add_argument("--data-dir", default="", help="训练数据目录（wav + 同名 .txt/.lab）；给了且数据集不存在时会先自动 prepare")
    ap.add_argument("--exp-name", default="myvoice", help="实验名（默认 myvoice）")
    ap.add_argument("--speaker", default="speaker", help="自动 prepare 时的说话人字段")
    ap.add_argument("--language", default="zh", help="自动 prepare 时的语言（zh / ja / en / ko / yue）")
    ap.add_argument("--device", default="auto", help="cpu / cuda / gpu / auto（默认 auto：有 CUDA 用 GPU）")
    ap.add_argument("--gpu", default="0", help="CUDA 卡号（默认 0）")
    ap.add_argument("--version", default="v2ProPlus", help="模型版本（默认 v2ProPlus）")
    ap.add_argument("--stage", default="all", choices=["all", "s2", "s1"],
                    help="训练阶段：all=SoVITS+GPT；s2=只跑 SoVITS；s1=只跑 GPT")
    ap.add_argument("--epochs-s2", type=int, default=8, help="SoVITS 训练轮数（默认 8）")
    ap.add_argument("--epochs-s1", type=int, default=12, help="GPT 训练轮数（默认 12）")
    ap.add_argument("--batch-size-s2", type=int, default=None, help="SoVITS batch size（默认 GPU 4 / CPU 1）")
    ap.add_argument("--batch-size-s1", type=int, default=None, help="GPT batch size（默认 GPU 4 / CPU 1）")
    ap.add_argument("--save-every-s2", type=int, default=1, help="SoVITS 每几轮保存一次权重（默认 1）")
    ap.add_argument("--save-every-s1", type=int, default=1, help="GPT 每几轮保存一次权重（默认 1）")
    ap.add_argument("--text-low-lr-rate", type=float, default=0.4, help="SoVITS 文本编码器低学习率比例（默认 0.4）")
    ap.add_argument("--grad-ckpt", action="store_true", help="SoVITS 开梯度检查点（省显存、略慢）")
    ap.add_argument("--rebuild-data", action="store_true", help="配合 --data-dir：强制重建数据集")
    ap.add_argument("--dry-run", action="store_true", help="只校验并写出训练配置，不真正启动训练")
    args = ap.parse_args()

    exp = args.exp_name.strip()
    if not exp or any(c in exp for c in r'\/:*?"<>|'):
        _die(f"--exp-name 不合法：{args.exp_name!r}")
    if args.version != "v2ProPlus":
        _die("当前脚本只支持 v2ProPlus。")

    if not os.path.isdir(REPO):
        _die(f"没找到 GPT-SoVITS/：{REPO}。先运行 setup_cpu.ps1 / setup_gpu.ps1（或 .sh），或 git clone 官方仓库到该目录。")

    dev, use_cuda = _resolve_device(args.device)
    args.device = dev
    print(f"[train] 设备={dev}  torch={__import__('torch').__version__}  GPU={use_cuda}  exp={exp}")

    exp_dir = os.path.join(REPO, "logs", exp)
    os.makedirs(exp_dir, exist_ok=True)
    if args.data_dir:
        _prepare_from_data_dir(args, exp_dir, use_cuda)
    else:
        _check_dataset(exp_dir)
    _check_weights(args.version, args.stage)

    rel_exp = f"logs/{exp}"
    bs2 = args.batch_size_s2 if args.batch_size_s2 is not None else (4 if use_cuda else 1)
    bs1 = args.batch_size_s1 if args.batch_size_s1 is not None else (4 if use_cuda else 1)
    if bs2 < 1 or bs1 < 1 or args.epochs_s2 < 1 or args.epochs_s1 < 1:
        _die("epochs / batch size 必须是正整数")

    env_common = {
        "version": args.version,
        "hz": "25hz",
        "_CUDA_VISIBLE_DEVICES": str(args.gpu) if use_cuda else "",
        "CUDA_VISIBLE_DEVICES": str(args.gpu) if use_cuda else "",
    }
    # 上游 s2_train / s1_train 不会自建日志与权重输出目录（只有 webui 会建），
    # 不预建的话训到第一个 checkpoint 就 FileNotFoundError（weights 则是 savee 静默失败）。
    for _d in (
        os.path.join(REPO, rel_exp, f"logs_s2_{args.version}"),
        os.path.join(REPO, rel_exp, f"logs_s1_{args.version}"),
        os.path.join(REPO, f"SoVITS_weights_{args.version}"),
        os.path.join(REPO, f"GPT_weights_{args.version}"),
    ):
        os.makedirs(_d, exist_ok=True)

    # ---------- SoVITS (s2) ----------
    s2_cfg_path = os.path.join(exp_dir, "train_s2.json")
    s2_result = {}
    if args.stage in ("all", "s2"):
        try:
            with open(os.path.join(REPO, "GPT_SoVITS", "configs", "s2v2ProPlus.json"), encoding="utf-8") as f:
                cfg = json.load(f)
        except Exception as e:
            _die(f"读不到上游配置 GPT_SoVITS/configs/s2v2ProPlus.json：{e}")
        cfg["train"].update({
            "epochs": args.epochs_s2,
            "batch_size": bs2,
            "text_low_lr_rate": args.text_low_lr_rate,
            "fp16_run": bool(use_cuda),
            "if_save_latest": False,
            "if_save_every_weights": True,
            "save_every_epoch": args.save_every_s2,
            "pretrained_s2G": "GPT_SoVITS/pretrained_models/v2Pro/s2Gv2ProPlus.pth",
            "pretrained_s2D": "GPT_SoVITS/pretrained_models/v2Pro/s2Dv2ProPlus.pth",
            "gpu_numbers": str(args.gpu) if use_cuda else "0",
            "grad_ckpt": bool(args.grad_ckpt),
        })
        cfg["model"]["version"] = args.version
        cfg["data"]["exp_dir"] = rel_exp
        cfg["s2_ckpt_dir"] = rel_exp
        cfg["save_weight_dir"] = f"SoVITS_weights_{args.version}"
        cfg["name"] = exp
        cfg["version"] = args.version
        with open(s2_cfg_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
        print(f"[train] SoVITS 配置：{s2_cfg_path}  (epochs={args.epochs_s2}, batch={bs2}, fp16={bool(use_cuda)})")
        s2_result = {"s2_config": _rel(s2_cfg_path), "s2_epochs": args.epochs_s2, "s2_batch_size": bs2}
        if not args.dry_run:
            _run([sys.executable, "-s", "GPT_SoVITS/s2_train.py", "--config", s2_cfg_path], env_common, "SoVITS 训练 (s2)")
            print("[train] SoVITS 权重：" + (os.path.join(REPO, f"SoVITS_weights_{args.version}")), flush=True)

    # ---------- GPT (s1) ----------
    s1_cfg_path = os.path.join(exp_dir, "train_s1.yaml")
    s1_result = {}
    if args.stage in ("all", "s1"):
        try:
            import yaml
        except Exception as e:
            _die(f"缺少 PyYAML：{e}")
        with open(os.path.join(REPO, "GPT_SoVITS", "configs", "s1longer-v2.yaml"), encoding="utf-8") as f:
            cfg1 = yaml.safe_load(f)
        cfg1["train"].update({
            "epochs": args.epochs_s1,
            "batch_size": bs1,
            "save_every_n_epoch": args.save_every_s1,
            "precision": "16-mixed" if use_cuda else "32",
            "if_save_every_weights": True,
            "if_save_latest": False,
            "if_dpo": False,
            "half_weights_save_dir": f"GPT_weights_{args.version}",
            "exp_name": exp,
        })
        cfg1["pretrained_s1"] = "GPT_SoVITS/pretrained_models/s1v3.ckpt"
        cfg1["train_semantic_path"] = f"{rel_exp}/6-name2semantic.tsv"
        cfg1["train_phoneme_path"] = f"{rel_exp}/2-name2text.txt"
        cfg1["output_dir"] = f"{rel_exp}/logs_s1_{args.version}"
        with open(s1_cfg_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg1, f, allow_unicode=True, sort_keys=False)
        print(f"[train] GPT 配置：{s1_cfg_path}  (epochs={args.epochs_s1}, batch={bs1}, precision={cfg1['train']['precision']})")
        s1_result = {"s1_config": _rel(s1_cfg_path), "s1_epochs": args.epochs_s1, "s1_batch_size": bs1}
        if not args.dry_run:
            _run([sys.executable, "-s", "GPT_SoVITS/s1_train.py", "--config_file", s1_cfg_path], env_common, "GPT 训练 (s1)")
            print("[train] GPT 权重：" + os.path.join(REPO, f"GPT_weights_{args.version}"), flush=True)

    if args.dry_run:
        print("[train] dry-run：配置已生成，未启动训练。")
        return 0

    res = _write_result(exp_dir, exp, dev, args.version, args.stage, {**s2_result, **s1_result})
    print("\n[train] 全部完成。权重：")
    if res.get("vits_weights"):
        print("  SoVITS:", res["vits_weights"])
    if res.get("t2s_weights"):
        print("  GPT   :", res["t2s_weights"])
    print(f"  结果清单: {os.path.join(exp_dir, 'train_result.json')}")
    if res.get("vits_weights") and res.get("t2s_weights"):
        flag = "--device cuda" if use_cuda else "--device cpu"
        print(f"\n[train] 用微调后的音色合成（示例）：\n"
              f"  python main.py say {flag} --t2s-weights \"{res['t2s_weights']}\" "
              f"--vits-weights \"{res['vits_weights']}\" 一二 \"你好，这是我的微调音色。\"")
    return 0


if __name__ == "__main__":
    sys.exit(main())