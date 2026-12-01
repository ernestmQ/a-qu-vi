"""Muestras de voz con MOSS-TTS (llama.cpp, CPU): párrafo de una vez y por trozos, clonando una referencia.
Uso: python prueba_moss.py <texto.json> <ref.wav> <dir_salida>   (ejecutar desde la carpeta de MOSS-TTS)"""
import json, os, sys, time
import numpy as np, soundfile as sf
from moss_tts_delay.llama_cpp import LlamaCppPipeline, PipelineConfig
tx, ref, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True)
T = json.load(open(tx)); trozos, pausas = T["trozos"], T["pausas"]
c = PipelineConfig.from_yaml("configs/llama_cpp/cpu-only.yaml"); c.n_threads = os.cpu_count() or 4
SR = 24000; t0 = time.time()
with LlamaCppPipeline(c) as pl:
    def gen(t, **k):
        w = pl.generate(text=t, reference_audio=ref, language="Spanish", **k); return np.asarray(w, np.float32).reshape(-1)
    a = gen(" ".join(trozos)); sf.write(f"{out}/moss_parrafo.wav", a, SR); print("párrafo", len(a) / SR, "s", round(time.time() - t0), flush=True)
    a = gen(" ".join(trozos), instruction=T["instruccion"]); sf.write(f"{out}/moss_parrafo_instr.wav", a, SR); print("párrafo instr", len(a) / SR, round(time.time() - t0), flush=True)
    pista = []
    for t, p in zip(trozos, pausas): pista += [gen(t), np.zeros(int(p * SR), np.float32)]
    sf.write(f"{out}/moss_trozos.wav", np.concatenate(pista), SR); print("trozos", round(time.time() - t0), flush=True)
