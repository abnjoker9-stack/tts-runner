import sys, os, json, time, gc, torch, soundfile as sf, numpy as np
torch.set_num_threads(os.cpu_count())
from qwen_tts import Qwen3TTSModel
i, o = sys.argv[1], sys.argv[2]; os.makedirs(o, exist_ok=True)
job = json.load(open(f"{i}/job.json"))
K, N = int(os.environ.get("SHARD", 0)), int(os.environ.get("NSHARDS", 1))
lines = [l for n, l in enumerate(job["lines"]) if n % N == K]
if not lines: sys.exit(0)
log = {"lines": []}
def instr_ids(m, s): return [m._tokenize_texts([m._build_instruct_text(s)])[0]] if s else [None]
# --- A: Base 1.7B, ICL clone + instruct
m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cpu", dtype=torch.float32)
w, sr = sf.read(f"{i}/{job['ref_audio']}"); w = w.astype(np.float32)
emb = m.model.extract_speaker_embedding(w, sr).detach().clone()
items = m.create_voice_clone_prompt(ref_audio=f"{i}/{job['ref_audio']}", ref_text=job["ref_text"])
orig = m.model.generate
for ln in (lines if "A" in job.get("modes", ["A", "B"]) else []):
    m.model.generate = lambda *a, _ins=instr_ids(m, ln["instruct"]), **k: orig(*a, instruct_ids=_ins, **k)
    t = time.time(); wav, s = m.generate_voice_clone(text=ln["text"], language="English", voice_clone_prompt=items)
    sf.write(f"{o}/A_{ln['id']}.wav", wav[0], s); log["lines"].append({"m": "A", "id": ln["id"], "gen_s": round(time.time()-t, 1)}); print(log["lines"][-1], flush=True)
del m, orig, items; gc.collect()
# --- B: CustomVoice 1.7B + user's x-vector + instruct
m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", device_map="cpu", dtype=torch.float32)
vcp = dict(ref_code=[None], ref_spk_embedding=[emb], x_vector_only_mode=[True], icl_mode=[False])
for ln in lines:
    t = time.time()
    ids = m._tokenize_texts([m._build_assistant_text(ln["text"])])
    codes, _ = m.model.generate(input_ids=ids, instruct_ids=instr_ids(m, ln["instruct"]), voice_clone_prompt=vcp, languages=["English"], non_streaming_mode=True, **m._merge_generate_kwargs())
    wavs, s = m.model.speech_tokenizer.decode([{"audio_codes": codes[0]}])
    sf.write(f"{o}/B_{ln['id']}.wav", wavs[0], s); log["lines"].append({"m": "B", "id": ln["id"], "gen_s": round(time.time()-t, 1)}); print(log["lines"][-1], flush=True)
json.dump(log, open(f"{o}/log_{K}.json", "w"), indent=1)
