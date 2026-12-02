"""Muestras de voz con Higgs TTS 3 (Boson AI, licencia de investigación y uso no comercial con permiso para creadores).
Uso: python prueba_higgs.py <texto.json> <ref.wav> <ref.txt> <dir_salida>
Saca higgs_clon.wav (clonando la referencia) y higgs_libre.wav (sin referencia)."""
import json, os, sys, time
import torch, torchaudio
from transformers import AutoModelForCausalLM, AutoTokenizer
tx, ref, reft, out = sys.argv[1:5]; os.makedirs(out, exist_ok=True)
T = json.load(open(tx)); texto = T["parrafo"]
torch.set_num_threads(os.cpu_count() or 4); t0 = time.time()
repo = "multimodalart/higgs-audio-v3-tts-4b-transformers"
tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
m = AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=True, torch_dtype=torch.bfloat16).to("cpu").eval()
print("cargado", round(time.time() - t0), flush=True)
wav, sr = torchaudio.load(ref)
with torch.no_grad():
    torch.manual_seed(7)
    a = m.generate_speech(texto, tok, reference_audio=wav.mean(0), reference_sample_rate=sr, reference_text=open(reft).read().strip(), temperature=0.7, top_p=0.95)
    torchaudio.save(f"{out}/higgs_clon.wav", a.float().unsqueeze(0), m.config.sample_rate); print("clon", round(time.time() - t0), flush=True)
    torch.manual_seed(7)
    a = m.generate_speech(texto, tok, temperature=0.7, top_p=0.95)
    torchaudio.save(f"{out}/higgs_libre.wav", a.float().unsqueeze(0), m.config.sample_rate); print("libre", round(time.time() - t0), flush=True)
