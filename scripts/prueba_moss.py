"""Muestras de voz con MOSS-TTS v1.5 (openmoss, CPU): párrafo de una vez, párrafo con instrucción de estilo y por trozos.
Uso: python prueba_moss.py <texto.json> <ref.wav> <dir_salida> <moss-tts-cli> <modelo.gguf>"""
import json, os, subprocess, sys, time
import numpy as np, soundfile as sf
tx, ref, out, cli, mod = sys.argv[1:6]; os.makedirs(out, exist_ok=True)
T = json.load(open(tx)); trozos, pausas = T["trozos"], T["pausas"]; t0 = time.time()
def gen(t, dst, extra=()):
    subprocess.run([cli, "--model", mod, "--text", t, "--reference", ref, "--language", "es", "--seed", "7", "--output", dst, *extra], check=True)
    a, sr = sf.read(dst, dtype="float32"); a = a.mean(1) if a.ndim > 1 else a; print(os.path.basename(dst), round(len(a) / sr, 1), "s", round(time.time() - t0), flush=True); return a, sr
gen(" ".join(trozos), f"{out}/moss_parrafo.wav")
pista = []
for i, (t, p) in enumerate(zip(trozos, pausas)):
    a, sr = gen(t, f"/tmp/tr{i}.wav"); pista += [a, np.zeros(int(p * sr), np.float32)]
sf.write(f"{out}/moss_trozos.wav", np.concatenate(pista), sr)
try: gen(" ".join(trozos), f"{out}/moss_parrafo_instr.wav", ("--instruction", T["instruccion"]))
except Exception as e: print("instrucción no admitida con referencia:", e, flush=True)
