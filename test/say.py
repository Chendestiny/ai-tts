# -*- coding: utf-8 -*-
"""用某个角色的音源说一段话（GPT-SoVITS v2ProPlus 零样本 · CPU / CUDA）。

最省事的写法（根目录的 say.cmd 会转到 main.py → 这个脚本，不用背路径）：

    say.cmd 一二 "你好，我是一二，下面……"
    say.cmd "用一二的语音说：你好，我是一二，下面……"
    say.cmd --list                          # 看有哪些角色
    say.cmd 一二 稿子.txt                    # 第二个参数是 .txt/.md 文件就读整篇
    python main.py say --device cuda 一二 "你好"   # GPU 推理（需先 setup_gpu）

也兼容旧的参数写法：

    python test/say.py --voice yier --text "你好，我是一二，下面……"

角色来源（按顺序）：
  1) voices\\voices.json 登记的角色（yier 一二 / bubu 布布）；
     另可选加载扩展音源目录（结构同 voices\\：voices.json + <角色>\\*.wav）：
     环境变量 AI_TTS_VOICES_DIRS（多个用系统分隔符隔开），或自动发现同级仓库里带
     tts\\assets\\work\\voices.json（旧布局 voices\\voices.json 也兼容）的目录；
     不会把任何额外目录写进公开仓库；
  2) 没登记的新角色：直接把参考音丢进 voices\\<名字>\\ 就能用（单个 .wav，或名字带 ref 的，
     或 meta.json 的 reference.file；参考文本取 meta.json / 同目录 ref.txt / 自动 Whisper 转写）。
音源只读 voices\\<角色>\\（或扩展音源目录的 <角色>\\）；成品默认写到所属仓库
output\\<角色>\\（扩展音源：若音源在 <域>\\assets\\work\\ 则写 <域>\\output\\<角色>\\）
<角色>-<cpu|gpu>-<YYYYmmdd-HHMMSS>.wav（或 --name 指定），
32 kHz 单声道 16bit、峰值归一化到 −1 dBFS。内部调用 test\\bench_tts.py。
（临时目录优先 %TEMP%；不可写时退到项目根 tmp\\，已 gitignore）。
"""
import argparse
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.join(ROOT, "GPT-SoVITS")
BENCH = os.path.join(ROOT, "test", "bench_tts.py")
ASR = os.path.join(ROOT, "test", "asr.py")
VOICES_DIR = os.path.join(ROOT, "voices")
VOICES_JSON = os.path.join(VOICES_DIR, "voices.json")
EXTRA_ENV_VARS = ("AI_TTS_VOICES_DIRS",)  # 可选：扩展音源目录（与 voices\ 同结构），多个用 os.pathsep 分隔

ALIASES = {"一二": "yier", "布布": "bubu"}
SELF_ALIASES = ("我", "本人", "me", "myself")  # 指向登记表里 "self": true 的角色
USAGE = '用法：say.cmd 一二 "你好，我是一二，下面……" ／ say.cmd "用一二的语音说：……" ／ say.cmd --list'


def die(msg, code=2):
    print(f"[say.py] ERROR: {msg}\n[say.py] {USAGE}", file=sys.stderr, flush=True)
    sys.exit(code)


def _looks_like_voices_root(d):
    """目录是否像 voices\\（含 voices.json 或带 wav 的角色子目录）。"""
    if not os.path.isdir(d):
        return False
    if os.path.exists(os.path.join(d, "voices.json")):
        return True
    try:
        for x in os.listdir(d):
            p = os.path.join(d, x)
            if os.path.isdir(p) and any(y.lower().endswith(".wav") for y in os.listdir(p)):
                return True
    except OSError:
        pass
    return False


def external_voice_roots():
    """可选的扩展音源目录（与 voices\\ 同结构）；指向仓库根时自动下探 tts\\assets\\work\\（或旧 voices\\）。

    来源：环境变量 AI_TTS_VOICES_DIRS + 同级目录中带 tts\\assets\\work\\voices.json（或旧 voices\\voices.json）的仓库（自动发现）。
    """
    cands = []
    for var in EXTRA_ENV_VARS:
        for p in (os.environ.get(var, "") or "").split(os.pathsep):
            p = p.strip().strip('"')
            if p:
                cands.append(os.path.expanduser(p))
    parent = os.path.dirname(ROOT)
    try:
        for name in sorted(os.listdir(parent)):
            p = os.path.join(parent, name)
            if os.path.normcase(os.path.abspath(p)) == os.path.normcase(os.path.abspath(ROOT)):
                continue
            if os.path.isdir(p) and any(
                os.path.isfile(os.path.join(p, *rel, "voices.json"))
                for rel in (("tts", "assets", "work"), ("voices",))
            ):
                cands.append(p)
    except OSError:
        pass
    out, seen = [], set()
    for c in cands:
        c = os.path.abspath(c)
        for sub in (
            os.path.join(c, "tts", "assets", "work"),  # 新布局：<仓库>/tts/assets/work/
            os.path.join(c, "voices"),                 # 旧布局：<仓库>/voices/
            c,                                         # 直接指向 voices 目录（含 tts/assets/work 本身）
        ):
            if _looks_like_voices_root(sub):
                k = os.path.normcase(sub)
                if k not in seen:
                    seen.add(k)
                    out.append(sub)
                break
    return out


def voice_roots():
    """主音源目录 voices\\ + 扩展音源目录（后者可用同名角色覆盖前者）。"""
    return [VOICES_DIR] + external_voice_roots()


def load_registry():
    """voices.json + 扩展音源目录的 voices.json（后加载的覆盖同名项）。"""
    sources = [(VOICES_JSON, VOICES_DIR)]
    for r in external_voice_roots():
        sources.append((os.path.join(r, "voices.json"), r))
    reg = {}
    for path, base in sources:
        if not os.path.exists(path):
            continue
        try:
            with open(path, encoding="utf-8") as f:
                items = json.load(f).get("voices", {}) or {}
            for k, v in items.items():
                if isinstance(v, dict):
                    v = dict(v)
                    v["_base"] = base
                reg[k] = v
        except Exception as e:
            print(f"[say.py] 提示：读取 {os.path.basename(path)} 失败（已忽略）：{e}", flush=True)
    return reg


def self_key(reg):
    """登记表里标记了 "self": true 的角色 id。"""
    for k, v in reg.items():
        if isinstance(v, dict) and v.get("self"):
            return k
    return None


def alias_map(reg):
    amap = dict(ALIASES)
    sk = self_key(reg)
    if sk:
        for a in SELF_ALIASES:
            amap[a] = sk
    return amap


def voice_dirs():
    """主 voices\\ 与扩展音源目录下含有 .wav 的子目录名（去重）。"""
    out, seen = [], set()
    for root in voice_roots():
        if not os.path.isdir(root):
            continue
        for d in sorted(os.listdir(root)):
            if d in seen:
                continue
            p = os.path.join(root, d)
            if os.path.isdir(p) and any(x.lower().endswith(".wav") for x in os.listdir(p)):
                seen.add(d)
                out.append(d)
    return out


def voice_dir_path(key):
    """角色目录的绝对路径（先查主 voices\\，再查扩展音源目录）；不存在返回 None。"""
    for root in voice_roots():
        p = os.path.join(root, key)
        if os.path.isdir(p):
            return p
    return None


def output_root_for(key, reg):
    """成品根目录：公开角色写本仓库 output\\；扩展音源目录的角色写到其所属域仓库的 output\\。

    新布局 <仓库>\\<域>\\assets\\work\\voices.json → <仓库>\\<域>\\output\\；
    旧布局 <仓库>\\voices\\voices.json → <仓库>\\output\\。
    """
    v = reg.get(key)
    base = v.get("_base") if isinstance(v, dict) else None
    if base and os.path.normcase(os.path.abspath(base)) != os.path.normcase(os.path.abspath(VOICES_DIR)):
        b = os.path.abspath(base)
        parts = b.replace("\\", "/").rstrip("/").split("/")
        if len(parts) >= 3 and parts[-2].lower() == "assets" and parts[-1].lower() in ("work", "voices"):
            domain_root = os.path.dirname(os.path.dirname(b))  # <仓库>/<域>
            return os.path.join(domain_root, "output")
        ext_root = os.path.dirname(b) if os.path.basename(b).lower() == "voices" else b
        return os.path.join(ext_root, "output")
    return os.path.join(ROOT, "output")


def all_names(reg):
    """可用于匹配角色的名字 -> 排序后的列表（长的优先）。"""
    names = set(reg.keys()) | set(voice_dirs()) | set(alias_map(reg).keys())
    for k, v in reg.items():
        dn = (v.get("display_name") or "").strip()
        if dn and dn != k:
            names.add(dn)
    return sorted(names, key=len, reverse=True)


def resolve_voice(name, reg):
    """名字 -> 规范 id（登记表的 key 或 voices\\ 下的目录名）；认不出返回 None。"""
    n = (name or "").strip()
    if not n:
        return None
    low = n.lower()
    if low in reg:
        return low
    amap = alias_map(reg)
    if n in amap:
        return amap[n]
    if low in amap:
        return amap[low]
    for k, v in reg.items():
        dn = (v.get("display_name") or "").strip()
        if n == dn or n == dn.split("（")[0].strip():
            return k
    for d in voice_dirs():
        if d.lower() == low:
            return d
    return None


def asr_ref_text(ref_path):
    """没有参考文本时，用 test\\asr.py（faster-whisper small，本地模型缓存）自动转写。"""
    if not os.path.exists(ASR):
        return None
    uv = shutil.which("uv") or os.path.join(os.path.expanduser("~"), ".local", "bin", "uv.exe")
    if not os.path.exists(uv):
        return None
    try:
        p = subprocess.run(
            [uv, "run", "--python", "3.11", "--with", "faster-whisper", "python", ASR, ref_path],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=420,
            env=dict(os.environ, HF_ENDPOINT=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")),
        )
    except Exception:
        return None
    if p.returncode != 0:
        return None
    parts = []
    for line in (p.stdout or "").splitlines():
        m = re.match(r"^\s*\[[\d.\-]+\]\s*(.+?)\s*$", line)
        if m:
            parts.append(m.group(1).strip())
    return "".join(parts).strip() or None


def _resolve_registry_weight(rel, base):
    """voices.json 里可选 t2s_weights / vits_weights（相对所属仓库根或本仓库根）。"""
    if not rel:
        return ""
    if os.path.isabs(rel):
        return rel if os.path.isfile(rel) else ""
    b = os.path.abspath(base or VOICES_DIR)
    repo_root = os.path.dirname(b) if os.path.basename(b).lower() == "voices" else b
    for root in (repo_root, ROOT):
        cand = os.path.normpath(os.path.join(root, rel))
        if os.path.isfile(cand):
            return cand
    return os.path.normpath(os.path.join(repo_root, rel))


def find_voice(key, reg, alt="", ref_file=""):
    """返回 dict(display, ref_abs, ref_rel_for_log, ref_text, source_note, t2s_weights, vits_weights)。"""
    if key in reg:
        v = reg[key]
        display = v.get("display_name", key)
        ref_rel, ref_text, note = v["ref"], v.get("ref_text", ""), "角色登记表"
        if alt:
            alts = v.get("ref_alts", {}) or {}
            ak = alt.strip().upper() if alt.strip().upper() in alts else alt.strip()
            if ak not in alts:
                die(f"{key} 没有备选参考音 {alt!r}（可选：{', '.join(alts) or '无'}）")
            ref_rel, ref_text, note = alts[ak]["ref"], alts[ak].get("ref_text", ""), f"角色登记表 · 备选 {ak}"
        base = v.get("_base", VOICES_DIR)
        ref_abs = os.path.normpath(os.path.join(base, ref_rel))
        if not os.path.exists(ref_abs):
            die(f"参考音不存在：{ref_abs}")
        return dict(key=key, display=display, ref=ref_abs, ref_show=ref_rel.replace("\\", "/"),
                    ref_text=ref_text, note=note,
                    t2s_weights=_resolve_registry_weight(v.get("t2s_weights", ""), base),
                    vits_weights=_resolve_registry_weight(v.get("vits_weights", ""), base))

    # 未登记的新角色：voices\<key>\（或扩展音源目录）自动发现
    d = voice_dir_path(key)
    if d is None:
        die(f"找不到角色目录：voices\\{key}\\")
    meta = {}
    mp = os.path.join(d, "meta.json")
    if os.path.exists(mp):
        try:
            with open(mp, encoding="utf-8") as f:
                meta = json.load(f)
        except Exception:
            meta = {}
    wavs = sorted(x for x in os.listdir(d) if x.lower().endswith(".wav"))
    if ref_file:
        cand = os.path.join(d, ref_file)
        if not os.path.exists(cand):
            die(f"{key} 里没有 {ref_file!r}（可选：{', '.join(wavs)}）")
        rf = ref_file
    else:
        rf = (meta.get("reference", {}) or {}).get("file", "")
        if rf and rf not in wavs and not os.path.exists(os.path.join(d, rf)):
            rf = ""
        if not rf:
            if len(wavs) == 1:
                rf = wavs[0]
            else:
                ref_like = [w for w in wavs if "ref" in w.lower()]
                if len(ref_like) == 1:
                    rf = ref_like[0]
                else:
                    die(f"voices\\{key}\\ 里有多个参考音（{', '.join(wavs)}）：请用 --ref-file <文件名> 指定，"
                        f"或把首选参考音登记到 voices.json")
    ref_abs = os.path.join(d, rf)
    meta_ref = meta.get("reference", {}) or {}
    ref_text = meta_ref.get("text", "") if rf == meta_ref.get("file", "") else ""
    note = "voices\\ 目录自动发现（未登记）"
    if not ref_text:
        txt_file = os.path.join(d, "ref.txt")
        if os.path.exists(txt_file):
            with open(txt_file, encoding="utf-8-sig") as f:
                ref_text = f.read().strip()
            note += " · ref.txt"
    if not ref_text:
        print(f"[say.py] {key} 未找到参考文本，先用 Whisper 自动转写参考音（个别字可能不准；"
              f"建议校对后写到 voices\\{key}\\ref.txt）……", flush=True)
        ref_text = asr_ref_text(ref_abs) or ""
        if not ref_text:
            die(f"voices\\{key}\\ 没有参考文本：请在 voices\\{key}\\ 放一个 ref.txt（参考音里说的那句话，逐字一致）后重试")
        note += " · Whisper 自动转写"
    return dict(key=key, display=key, ref=ref_abs, ref_show=f"{key}/{rf}", ref_text=ref_text, note=note,
                t2s_weights="", vits_weights="")


def parse_inline(s, reg):
    """把「用一二的语音说：你好……」这类一句话拆成 (角色名, 文本)；拆不出返回 None。"""
    names = all_names(reg)
    best = None
    for nm in names:
        if not nm:
            continue
        i = s.find(nm)
        if i < 0:
            continue
        # 名字必须出现在句首附近（允许「请 / 帮我 / 用」等前缀）且尽量靠前、尽量长
        if i <= 12 and (best is None or i < best[0] or (i == best[0] and len(nm) > len(best[1]))):
            best = (i, nm)
    if best is not None:
        i, nm = best
        rest = s[i + len(nm):]
        while True:
            m = re.match(r"^(的|语音|声音|音色|来一段|来一句|来|说|讲|读|念|生成|合成|配音|一下|[：:，,、\s])+", rest)
            if not m or m.end() == 0:
                break
            rest = rest[m.end():]
        rest = rest.strip()
        return (nm, rest) if rest else None
    # 句首没找到已知名字：按第一个冒号切，左边清洗后当作角色名（可能指向未登记的新目录）
    m = re.search(r"[：:]", s)
    if m:
        head, rest = s[:m.start()], s[m.start() + 1:].strip()
        name = re.sub(r"(请|帮我|帮忙|用|拿|让|以|的|语音|声音|音色|说|生成|合成|配音|来一段|来一句)", "", head)
        name = name.strip(" ，,、。")
        if name and rest and resolve_voice(name, reg):
            return (name, rest)
    return None


def pick_tmp_root():
    """选一个真正可写的临时目录根：优先系统 %TEMP%；被安全策略拒绝时退到仓库内 tmp\\（已被 .gitignore 忽略）。"""
    cands = []
    try:
        td = tempfile.gettempdir()
        if td and os.path.normcase(os.path.abspath(td)) != os.path.normcase(ROOT):
            cands.append(td)
    except Exception:
        pass
    for k in ("TEMP", "TMP"):
        v = os.environ.get(k, "")
        if v:
            cands.append(v)
    cands.append(os.path.join(ROOT, "tmp"))
    for c in cands:
        try:
            os.makedirs(c, exist_ok=True)
            probe = os.path.join(c, f"tts_say_probe_{os.getpid()}_{time.time_ns()}.tmp")
            with open(probe, "x", encoding="utf-8") as f:
                f.write("")
            os.remove(probe)
            return c
        except Exception:
            continue
    die("找不到可写的临时目录（%TEMP% 被拒绝，仓库 tmp\\ 也写不了）", 1)


def cleanup_tmp(d):
    """删掉本次临时目录；Windows 偶发「目录不是空的」时重试并退到 cmd rd。"""
    for _ in range(3):
        shutil.rmtree(d, ignore_errors=True)
        if not os.path.exists(d):
            return
        time.sleep(0.3)
    if os.name == "nt" and os.path.exists(d):
        subprocess.run(["cmd", "/c", "rd", "/s", "/q", d], capture_output=True)
    if os.path.exists(d):
        print(f"[say.py] 提示：临时目录没删干净（已忽略，可手动删）：{d}", flush=True)


def clean_text(text):
    return "".join(line.strip() for line in text.splitlines() if line.strip())


def print_list(reg):
    print("可用角色（--voice 取值 / 也可直接用中文名）：", flush=True)
    seen = set()
    for k, v in reg.items():
        seen.add(k)
        print(f"  {k:<12} {v.get('display_name', ''):<14} 参考音={v['ref']}  [{len(v.get('ref_text', ''))} 字参考文本]")
        for ak, av in (v.get("ref_alts", {}) or {}).items():
            print(f"  {k} --alt {ak:<2} {'':<14} 参考音={av['ref']}  [备选]")
    extra = [d for d in voice_dirs() if d not in seen]
    for d in extra:
        dp = voice_dir_path(d) or os.path.join(VOICES_DIR, d)
        wavs = [x for x in sorted(os.listdir(dp)) if x.lower().endswith(".wav")]
        print(f"  {d:<12} {'(未登记，自动发现)':<14} 参考音={', '.join(wavs)}")
    if not reg and not extra:
        print("  （voices\\ 下还没有任何角色）")
    alias_txt = " / ".join(list(ALIASES.keys()) + (["我", "本人"] if self_key(reg) else []))
    print(f"别名：{alias_txt}；新角色：把参考音放进 voices\\<名字>\\ 即可（建议同目录放 ref.txt）")


def _resolve_cli_weight(p):
    if not p:
        return ""
    if os.path.isabs(p):
        return p
    for base in (os.getcwd(), ROOT):
        cand = os.path.abspath(os.path.join(base, p))
        if os.path.isfile(cand):
            return cand
    return os.path.abspath(os.path.join(os.getcwd(), p))


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ap = argparse.ArgumentParser(
        description="用某个角色的音源说一段话（GPT-SoVITS 零样本 · CPU / CUDA）",
        usage='say.cmd 一二 "你好，我是一二，下面……"  ｜  say.cmd --list  ｜  python main.py say --device cuda 一二 "你好"')
    ap.add_argument("args", nargs="*", help='位置写法：<角色> <文本>，或一整句「用XX的语音说：……」')
    ap.add_argument("--voice", default="", help="角色：一二/yier · 布布/bubu · 或 voices\\ 下任意目录名")
    ap.add_argument("--text", default=None, help="要说的文本")
    ap.add_argument("--text-file", default=None, help="UTF-8 文本文件（.txt/.md）")
    ap.add_argument("--name", default="", help="成品文件名（可不带 .wav）；默认 <角色>-<cpu|gpu>-<YYYYmmdd-HHMMSS>")
    ap.add_argument("--device", default="cpu", help="cpu / cuda / gpu / auto / dml（默认 cpu；cuda 需先 setup_gpu）")
    ap.add_argument("--alt", default="", help="备选参考音（登记表 ref_alts 里的键，如 A2）")
    ap.add_argument("--ref-file", default="", help="新角色目录里有多个 wav 时指定用哪个（或覆盖登记表的参考音）")
    ap.add_argument("--t2s-weights", default="", help="GPT(s1) 微调权重 .ckpt（也可在 voices.json 里登记 t2s_weights）")
    ap.add_argument("--vits-weights", default="", help="SoVITS(s2) 微调权重 .pth（也可在 voices.json 里登记 vits_weights）")
    ap.add_argument("--seed", type=int, default=42, help="随机种子（默认 42）")
    ap.add_argument("--keep-raw", action="store_true", help="同时保留未归一化的原始输出 <name>.raw.wav")
    ap.add_argument("--list", action="store_true", help="列出可用角色后退出")
    ap.add_argument("--dry-run", action="store_true", help="只解析（角色/参考音/文本/输出路径），不推理")
    a = ap.parse_args()

    reg = load_registry()
    if a.list:
        print_list(reg)
        return

    # ---- 1) 解析：角色 + 文本（兼容 --voice/--text、位置参数、自然语言一句话） ----
    voice_name, text, text_file = a.voice, a.text, a.text_file
    pos = list(a.args)
    if pos and not voice_name and text is None and text_file is None:
        if len(pos) == 1:
            parsed = parse_inline(pos[0], reg)
            if parsed:
                voice_name, text = parsed
            else:
                cand = resolve_voice(pos[0], reg)
                if cand:
                    die(f'只给角色还不够，还要给文本：say.cmd {pos[0]} "要说的内容"')
                die(f'看不懂这一句：{pos[0]!r}。{USAGE}')
        else:
            voice_name = resolve_voice(pos[0], reg) or pos[0]
            rest = pos[1:]
            if len(rest) == 1 and os.path.isfile(rest[0]) and rest[0].lower().endswith((".txt", ".md")):
                text_file = rest[0]
            else:
                text = " ".join(rest)
    elif pos and not voice_name:
        voice_name = pos[0]

    if not voice_name:
        die(f"没给角色。{USAGE}")
    key = resolve_voice(voice_name, reg)
    if not key:
        avail = ", ".join(list(reg.keys()) + [d for d in voice_dirs() if d not in reg])
        aliases = ", ".join(alias_map(reg).keys())
        die(f"未知角色 {voice_name!r}；可用：{avail}（别名：{aliases}）；新角色把参考音放进 voices\\<名字>\\")

    if text is None:
        if not text_file:
            die('没给要说的文本。例：say.cmd 一二 "你好，我是一二，下面……"')
        if not os.path.exists(text_file):
            die(f"文本文件不存在：{text_file}")
        with open(text_file, encoding="utf-8-sig") as f:
            text = f.read()
    text = clean_text(text)
    if not text:
        die("文本为空")

    # ---- 2) 解析音源 ----
    info = find_voice(key, reg, alt=a.alt, ref_file=a.ref_file)
    if a.ref_file and key in reg:
        d = voice_dir_path(key) or os.path.dirname(info["ref"])
        cand = os.path.join(d, a.ref_file)
        if not os.path.exists(cand):
            die(f"voices\\{key}\\ 里没有 {a.ref_file!r}")
        info["ref"], info["ref_show"] = cand, f"{key}/{a.ref_file}"
        info["note"] = "命令指定 --ref-file"

    device = (a.device or "cpu").strip().lower()
    if device == "gpu":
        device = "cuda"
    if device == "auto":
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"
    if device not in ("cpu", "cuda", "dml"):
        die(f"不支持 --device {a.device!r}（可用：cpu / cuda / gpu / auto / dml）")

    t2s_w = _resolve_cli_weight(a.t2s_weights) or (info.get("t2s_weights") or "")
    vits_w = _resolve_cli_weight(a.vits_weights) or (info.get("vits_weights") or "")
    if t2s_w and not os.path.isfile(t2s_w):
        die(f"GPT 权重不存在：{t2s_w}")
    if vits_w and not os.path.isfile(vits_w):
        die(f"SoVITS 权重不存在：{vits_w}")
    if bool(t2s_w) != bool(vits_w):
        print("[say.py] 提示：只指定了 GPT/SoVITS 其中一个微调权重，另一端会用自带底模。", flush=True)

    outroot = output_root_for(key, reg)
    outdir = os.path.join(outroot, key)
    dev_tag = {"cuda": "gpu", "dml": "dml"}.get(device, device)
    name = a.name.strip() or f"{key}-{dev_tag}-{datetime.datetime.now():%Y%m%d-%H%M%S}"
    if not name.lower().endswith(".wav"):
        name += ".wav"
    dst = os.path.join(outdir, name)

    print(f"[say.py] 角色={key}（{info['display']}）  音源={info['ref_show']}  [{info['note']}]  文本={len(text)} 字  设备={device}", flush=True)
    if t2s_w or vits_w:
        print(f"[say.py] 权重：GPT={t2s_w or '底模'}  SoVITS={vits_w or '底模'}", flush=True)
    if len(text) > 500:
        print(f"[say.py] 注意：文本 {len(text)} 字，较长（耗时明显变长）", flush=True)

    if a.dry_run:
        print(f"[say.py] dry-run：参考文本={info['ref_text']!r}", flush=True)
        print(f"[say.py] dry-run：将输出到 {dst}", flush=True)
        return

    if os.path.exists(dst):
        die(f"目标已存在（换个 --name，或删掉旧文件）：{dst}")

    try:
        import numpy as np
        import soundfile as sf
    except Exception as e:  # 用错解释器时给明确提示
        die("请通过根目录 say.cmd 运行（它用仓库自带 CPU 环境的 python；"
            f"当前解释器缺少 numpy/soundfile：{e}）")

    # ---- 3) 推理 ----
    fallback_root = os.path.join(ROOT, "output")
    try:
        os.makedirs(outdir, exist_ok=True)
    except PermissionError:
        if os.path.normcase(os.path.abspath(outroot)) == os.path.normcase(os.path.abspath(fallback_root)):
            raise
        outdir = os.path.join(fallback_root, key)
        os.makedirs(outdir, exist_ok=True)
        dst = os.path.join(outdir, name)
        print(f"[say.py] 提示：{outroot} 无写入权限，成品改写到 {outdir}", flush=True)
    tmp_root = pick_tmp_root()
    if os.path.normcase(os.path.abspath(tmp_root)) == os.path.normcase(os.path.join(ROOT, "tmp")):
        print("[say.py] 提示：系统 %TEMP% 不可写，临时文件改放仓库 tmp\\（已 gitignore，用完自动删）", flush=True)
    tmp = tempfile.mkdtemp(prefix=f"tts_say_{key}_", dir=tmp_root)
    cmd = [
        sys.executable, BENCH, "--device", device, "--tag", "say", "--runs", "1",
        "--outdir", tmp, "--ref", info["ref"], "--ref_text", info["ref_text"], "--text", text,
        "--seed", str(a.seed),
    ]
    if t2s_w:
        cmd += ["--t2s-weights", t2s_w]
    if vits_w:
        cmd += ["--vits-weights", vits_w]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    dev_label = {"cuda": "GPU"}.get(device, device.upper())
    print(f"[say.py] {dev_label} 推理中……（CPU 上 7–9 秒文本约 45–100 s；GPU 上通常几秒内）", flush=True)
    p = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode != 0:
        tail = "\n".join((p.stdout or "").splitlines()[-15:] + (p.stderr or "").splitlines()[-15:])
        print(tail, file=sys.stderr, flush=True)
        cleanup_tmp(tmp)
        die(f"bench_tts.py 失败（exit {p.returncode}）", 1)

    try:
        with open(os.path.join(tmp, "bench_say.json"), encoding="utf-8") as f:
            summ = json.load(f)
        raw = os.path.join(tmp, "say_run0.wav")
        y, sr = sf.read(raw, dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        raw_peak = float(np.abs(y).max())
        if raw_peak > 0:
            y = y / raw_peak * (10 ** (-1 / 20))
        sf.write(dst, y, sr, subtype="PCM_16")
        if a.keep_raw:
            sf.write(dst[:-4] + ".raw.wav", sf.read(raw, dtype="float32")[0], sr, subtype="PCM_16")
        dur = len(y) / float(sr)
    finally:
        cleanup_tmp(tmp)

    run = summ["runs"][0]
    print(f"[say.py] 完成 → {dst}", flush=True)
    print(f"[say.py] 时长 {dur:.2f} s ｜ 采样率 {sr} Hz 单声道 16bit ｜ 峰值 −1 dBFS（原始峰值 {20 * np.log10(max(raw_peak, 1e-9)):.1f} dBFS）", flush=True)
    print(f"[say.py] 耗时：加载 {summ.get('load_s')} s + 合成 {run['synth_s']} s（RTF {run['rtf']}）", flush=True)


if __name__ == "__main__":
    main()