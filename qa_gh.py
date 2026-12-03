# GH runner: whisper exact-match judge + speaker similarity for line clips. python qa_gh.py in out
import sys, os, subprocess, json, glob
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "faster-whisper", "librosa"], check=True)
i, o = sys.argv[1], sys.argv[2]; os.makedirs(o, exist_ok=True)
os.environ["EP_DIR"] = i; sys.path.insert(0, i)
K, N = int(os.environ.get("SHARD", 0)), int(os.environ.get("NSHARDS", 1))
files = [f for n, f in enumerate(sorted(glob.glob(f"{i}/clips/*.wav") + glob.glob(f"{i}/clips/*.flac"))) if n % N == K]
if not files: sys.exit(0)
import torch, numpy as np, soundfile as sf, librosa
torch.set_num_threads(os.cpu_count())
# speaker encoder from 1.7B Base
from huggingface_hub import snapshot_download
from safetensors import safe_open
from qwen_tts.core.models.configuration_qwen3_tts import Qwen3TTSConfig
from qwen_tts.core.models.modeling_qwen3_tts import Qwen3TTSSpeakerEncoder, mel_spectrogram
D = snapshot_download("Qwen/Qwen3-TTS-12Hz-1.7B-Base")
cfg = Qwen3TTSConfig.from_pretrained(D); enc = Qwen3TTSSpeakerEncoder(cfg.speaker_encoder_config).eval(); sd = {}
for st in glob.glob(D + "/*.safetensors"):
    with safe_open(st, "pt") as f:
        for k in f.keys():
            if k.startswith("speaker_encoder."): sd[k[16:]] = f.get_tensor(k).float()
print(enc.load_state_dict(sd, strict=True), flush=True)
def emb(a):
    m = mel_spectrogram(torch.from_numpy(a).unsqueeze(0), n_fft=1024, num_mels=128, sampling_rate=24000, hop_size=256, win_size=1024, fmin=0, fmax=12000).transpose(1, 2)
    with torch.inference_mode(): e = enc(m)[0]
    return torch.nn.functional.normalize(e.flatten(), dim=0)
def load(p):
    a, sr = sf.read(p, dtype="float32")
    if a.ndim > 1: a = a.mean(1)
    return librosa.resample(a, orig_sr=sr, target_sr=24000) if sr != 24000 else a
R = emb(load(f"{i}/ref.wav")); sims = {}
for p in files: sims[os.path.splitext(os.path.basename(p))[0]] = round(float((emb(load(p)) * R).sum()), 4)
json.dump(sims, open(f"{o}/sims_{K}.json", "w"))
# whisper judge (same logic as asr_judge.py)
import difflib
from common import SCRIPT, norm
from faster_whisper import WhisperModel
base = WhisperModel("base.en", device="cpu", compute_type="int8"); small = []
FILL = {"mhm", "um", "uh", "hmm", "mm", "ah", "oh"}
def run(model, a16, Rf):
    segs, _ = model.transcribe(a16, language="en", beam_size=5, word_timestamps=True, condition_on_previous_text=False)
    W = [(t, w.probability, w.end - w.start, w.start, w.end) for s in segs for w in s.words for t in norm(w.word)]
    H = [t for t, *_ in W]
    oc = difflib.SequenceMatcher(None, Rf, H, autojunk=False).get_opcodes(); keep = [True] * len(H); ign = []
    pk = max(1e-6, float(np.abs(a16).max()))
    def quiet(j):   # whisper word placed over silence (< -40 dB re peak) = decoder hallucination
        s0, s1 = int(W[j][3] * 16000), int(max(W[j][4], W[j][3] + 0.05) * 16000); x = a16[s0:s1]
        return len(x) == 0 or 20 * np.log10(np.sqrt(np.mean(x ** 2)) / pk + 1e-9) < -40
    for op, i1, i2, j1, j2 in oc:
        if op == "insert" and all((W[j][1] < 0.3 and W[j][2] < 0.2) or quiet(j) for j in range(j1, j2)):
            for j in range(j1, j2): keep[j] = False
            ign.append(" ".join(H[j1:j2]))
    H2 = [h for h, k in zip(H, keep) if k]
    oc2 = difflib.SequenceMatcher(None, Rf, H2, autojunk=False).get_opcodes()
    diff = [(op, " ".join(Rf[i1:i2]), " ".join(H2[j1:j2])) for op, i1, i2, j1, j2 in oc2 if op != "equal"]
    tail = bool(oc2) and oc2[-1][0] == "insert" and oc2[-1][4] == len(H2)
    rep = any(op == "insert" and H2[j1:j2] == H2[max(0, j1 - (j2 - j1)):j1] for op, i1, i2, j1, j2 in oc2)
    fil = any(op in ("insert", "replace") and set(H2[j1:j2]) & FILL for op, i1, i2, j1, j2 in oc2)
    return {"ok": H2 == Rf, "diff": diff, "ignored": ign, "tail": tail, "repeat": rep, "filler": fil, "text": " ".join(H)}
J = {}
for p in files:
    k = os.path.splitext(os.path.basename(p))[0]
    if k.startswith("CAL"): continue
    Rf = norm(SCRIPT[int(k.split("__")[1])]); a16 = librosa.resample(load(p), orig_sr=24000, target_sr=16000)
    r = run(base, a16, Rf); r["by"] = "base.en"
    if not r["ok"] and not (r["tail"] or r["repeat"] or r["filler"]):
        if not small: small.append(WhisperModel("small", device="cpu", compute_type="int8"))
        r2 = run(small[0], a16, Rf); r["small"] = r2
        if r2["ok"]: r["ok"] = True; r["by"] = "small"
    J[k] = r; print(k, r["ok"], r["by"], r["diff"][:3], flush=True)
json.dump(J, open(f"{o}/asr_{K}.json", "w"))
