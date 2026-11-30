import sys, os, json, time, torch, soundfile as sf
torch.set_num_threads(os.cpu_count())
from qwen_tts import Qwen3TTSModel
i, o = sys.argv[1], sys.argv[2]; os.makedirs(o, exist_ok=True)
job = json.load(open(f"{i}/job.json"))
t0 = time.time()
m = Qwen3TTSModel.from_pretrained(os.environ["MODEL"], device_map="cpu", dtype=torch.float32)
log = {"load_s": round(time.time()-t0, 1), "cpus": os.cpu_count(), "lines": []}
prompt = m.create_voice_clone_prompt(ref_audio=f"{i}/{job['ref_audio']}", ref_text=job["ref_text"]) if hasattr(m, "create_voice_clone_prompt") else None
for ln in job["lines"]:
    t = time.time()
    kw = dict(text=ln["text"], language="English")
    if prompt is not None: kw["voice_clone_prompt"] = prompt
    else: kw.update(ref_audio=f"{i}/{job['ref_audio']}", ref_text=job["ref_text"])
    w, sr = m.generate_voice_clone(**kw)
    sf.write(f"{o}/{ln['id']}.wav", w[0], sr)
    log["lines"].append({"id": ln["id"], "gen_s": round(time.time()-t, 1), "audio_s": round(len(w[0])/sr, 2)})
    print(log["lines"][-1], flush=True)
json.dump(log, open(f"{o}/log.json", "w"), indent=1)
