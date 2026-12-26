import sys, os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
from faster_whisper import WhisperModel
m = WhisperModel("small", device="cpu", compute_type="int8", download_root=os.path.join(os.path.dirname(__file__), "whisper_models"))
for f in sys.argv[1:]:
    segs, info = m.transcribe(f, language="zh", beam_size=5)
    print("FILE:", os.path.basename(f))
    for s in segs:
        print(f"  [{s.start:.2f}-{s.end:.2f}] {s.text}")