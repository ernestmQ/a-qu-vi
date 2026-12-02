"""Muestras de voz con VoxCPM2 (OpenBMB, Apache-2.0).
Uso: python prueba_voxcpm.py <texto.json> <ref.wav> <ref.txt> <dir_salida>
Saca voxcpm_diseno.wav (voz descrita con palabras) y voxcpm_clon.wav (clonando la referencia)."""
import json, os, sys, time
import soundfile as sf, torch
from voxcpm import VoxCPM
tx, ref, reft, out = sys.argv[1:5]; os.makedirs(out, exist_ok=True)
T = json.load(open(tx)); texto = T["parrafo"]; desc = T["descripcion"]
torch.set_num_threads(os.cpu_count() or 4); t0 = time.time()
m = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)
print("cargado", round(time.time() - t0), flush=True)
torch.manual_seed(7)
w = m.generate(text=f"({desc}){texto}", cfg_value=2.0, inference_timesteps=10)
sf.write(f"{out}/voxcpm_diseno.wav", w, m.tts_model.sample_rate); print("diseño", round(time.time() - t0), flush=True)
torch.manual_seed(7)
w = m.generate(text=texto, prompt_wav_path=ref, prompt_text=open(reft).read().strip(), reference_wav_path=ref, cfg_value=2.0, inference_timesteps=10)
sf.write(f"{out}/voxcpm_clon.wav", w, m.tts_model.sample_rate); print("clon", round(time.time() - t0), flush=True)
