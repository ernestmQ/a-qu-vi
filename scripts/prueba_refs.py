"""Clona varias voces de referencia (refs/*.wav con refs/ref.txt) con MOTOR = qwen | higgs y lee cada variante del texto.
Uso: python prueba_refs.py <motor> <texto.json> <dir_refs> <dir_salida>
texto.json: {"variantes": {"nombre": "texto", ...}}. Salida: <motor>_<voz>_<variante>.wav"""
import glob, json, os, sys, time
import numpy as np, soundfile as sf, torch
motor, tx, refs, out = sys.argv[1:5]; os.makedirs(out, exist_ok=True)
V = json.load(open(tx))["variantes"]
TXT = {}
if not os.path.exists(f"{refs}/ref.txt"):
    # sin transcripción: se transcribe con Whisper y se toma un trozo limpio de 30–45 s como referencia
    from faster_whisper import WhisperModel
    wm = WhisperModel("small", device="cpu", compute_type="int8")
    for ref in sorted(glob.glob(f"{refs}/*.wav")):
        import subprocess
        a16 = np.frombuffer(subprocess.run(["ffmpeg", "-loglevel", "error", "-i", ref, "-f", "f32le", "-ac", "1", "-ar", "16000", "-"], capture_output=True, check=True).stdout, np.float32)
        segs = list(wm.transcribe(a16, language="es", vad_filter=True)[0]); a, sr = sf.read(ref, dtype="float32")
        open(f"{out}/transcripcion_{os.path.basename(ref)[:-4]}.txt", "w").write("\n".join(f"[{x.start:.1f}-{x.end:.1f}] {x.text.strip()}" for x in segs))
        sel = []
        for x in segs[1:]:
            sel.append(x)
            if sel[-1].end - sel[0].start >= 30: break
        t0, t1 = sel[0].start - 0.15, sel[-1].end + 0.25
        sf.write(ref, a[int(t0 * sr):int(t1 * sr)], sr); TXT[ref] = " ".join(x.text.strip() for x in sel)
        open(f"{out}/referencia_{os.path.basename(ref)[:-4]}.txt", "w").write(f"{t0:.1f}-{t1:.1f} s: {TXT[ref]}")
    del wm
else:
    for ref in sorted(glob.glob(f"{refs}/*.wav")): TXT[ref] = open(f"{refs}/ref.txt").read().strip()
torch.set_num_threads(os.cpu_count() or 4); t0 = time.time()
if motor == "qwen":
    from qwen_tts import Qwen3TTSModel
    m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cpu", dtype=torch.float32)
    def voz(ref):
        P = m.create_voice_clone_prompt(ref_audio=ref, ref_text=TXT[ref])
        def gen(t):
            torch.manual_seed(7); w, sr = m.generate_voice_clone(text=t, language="spanish", voice_clone_prompt=P)
            return np.asarray(w[0], np.float32).reshape(-1), sr
        return gen
else:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    repo = "multimodalart/higgs-audio-v3-tts-4b-transformers"
    tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
    m = AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=True, torch_dtype=torch.bfloat16).to("cpu").eval()
    def voz(ref):
        w, sr = sf.read(ref, dtype="float32"); w = torch.from_numpy(w if w.ndim == 1 else w.mean(1))
        def gen(t):
            torch.manual_seed(7)
            with torch.no_grad(): a = m.generate_speech(t, tok, reference_audio=w, reference_sample_rate=sr, reference_text=TXT[ref], temperature=0.7, top_p=0.95)
            return a.float().numpy().reshape(-1), m.config.sample_rate
        return gen
print("cargado", round(time.time() - t0), flush=True)
for ref in sorted(glob.glob(f"{refs}/*.wav")):
    nv = os.path.basename(ref)[:-4]; gen = voz(ref)
    for nt, t in V.items():
        a, sr = gen(t); sf.write(f"{out}/{motor}_{nv}_{nt}.wav", a, sr); print(nv, nt, round(time.time() - t0), flush=True)
