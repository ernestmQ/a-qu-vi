"""Muestras de voz con Qwen3-TTS: párrafo de una vez y por trozos con pausas variables, clonando la referencia.
Uso: python prueba_qwen.py <texto.json> <ref.wav> <ref.txt> <dir_salida>"""
import json, os, sys, time
import numpy as np, soundfile as sf, torch
from qwen_tts import Qwen3TTSModel
tx, ref, reft, out = sys.argv[1:5]; os.makedirs(out, exist_ok=True)
T = json.load(open(tx)); trozos, pausas = T["trozos"], T["pausas"]
torch.set_num_threads(os.cpu_count() or 4); t0 = time.time()
m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cpu", dtype=torch.float32)
P = m.create_voice_clone_prompt(ref_audio=ref, ref_text=open(reft).read().strip())
def gen(t):
    torch.manual_seed(7); w, sr = m.generate_voice_clone(text=t, language="spanish", voice_clone_prompt=P)
    return np.asarray(w[0], np.float32).reshape(-1), sr
a, sr = gen(" ".join(trozos)); sf.write(f"{out}/qwen_parrafo.wav", a, sr); print("párrafo", round(time.time() - t0), flush=True)
pista = []
for t, p in zip(trozos, pausas): a, sr = gen(t); pista += [a, np.zeros(int(p * sr), np.float32)]
sf.write(f"{out}/qwen_trozos.wav", np.concatenate(pista), sr); print("trozos", round(time.time() - t0), flush=True)
