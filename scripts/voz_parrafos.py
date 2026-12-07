"""Narración con Qwen3-TTS 1.7B Base clonando una voz fija, POR PÁRRAFOS (suena a persona explicando, no a locutor),
con alineación por palabras (faster-whisper) para cortar las frases y sincronizar la animación palabra a palabra.
Uso: python scripts/voz_parrafos.py <guion.json> <dir_salida> <ref.wav> <ref.txt>
Salida: crudo.wav y manifest.json (segmentos con start/end y «palabras»: [[texto, inicio, fin], ...] en segundos de la pista)."""
import json, os, re, sys, time, unicodedata
import numpy as np, soundfile as sf, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from numeros import para_voz
from qwen_tts import Qwen3TTSModel

g, d, ref, reft = sys.argv[1:5]; os.makedirs(d, exist_ok=True)
PAUSA_P = float(os.environ.get("AQ_PAUSA_P", "0.40"))      # silencio entre párrafos (5-12-2026: 0,75 → 0,40; con el recorte, ≈ 0,7 s de pausa, como una pausa de frase larga)
PMAX = int(os.environ.get("AQ_PMAX", "430"))               # caracteres máximos por párrafo
FMAX = int(os.environ.get("AQ_FMAX", "4"))                 # frases del guion máximas por párrafo
torch.set_num_threads(os.cpu_count() or 4)
m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cpu", dtype=torch.float32)
P = m.create_voice_clone_prompt(ref_audio=ref, ref_text=open(reft).read().strip())
SR = 24000
from faster_whisper import WhisperModel
asr = WhisperModel("small", device="cpu", compute_type="int8")

def hablado(s):
    t = para_voz(s.get("sub") or s["text"]).replace("{", "").replace("}", "")
    for a, b in ((r"\bMAD\b", "eme a de"), (r"\bcvxpy\b", "ce uve equis pai"), (r"\bHRP\b", "hache erre pe"),
                 (r"\bopera\b", "opéra"), (r"\bOpera\b", "Opéra")): t = re.sub(a, b, t)  # «opera» (verbo): tilde de ayuda
    return t

def norm(t):
    t = unicodedata.normalize("NFKD", t.lower()); t = "".join(c for c in t if not unicodedata.combining(c))
    return re.sub(r"[^a-zñ0-9]+", "", t)

def recorta(a, u=0.01):
    """Silencio de los extremos fuera, sin comerse el final de las palabras (0,25 s tras el último sonido) y con fundidos suaves."""
    i = np.where(np.abs(a) > u)[0]
    if not len(i): return a
    x = a[max(0, i[0] - int(.05 * SR)): min(len(a), i[-1] + int(.25 * SR))].copy()
    fi, fo = min(len(x), int(.01 * SR)), min(len(x), int(.06 * SR))
    x[:fi] *= np.linspace(0, 1, fi); x[-fo:] *= np.linspace(1, 0, fo)
    return x

def db(x): return float(20 * np.log10(np.sqrt(np.mean(np.square(x))) + 1e-9)) if len(x) else -180.0

def desigual(a, W):
    """Arranque o final del párrafo poco naturales (5-12-2026, el usuario oyó la voz «indecisa» al empezar los párrafos):
    · sonido suelto antes de la primera palabra (respiración o titubeo) separado de ella por un hueco;
    · arranque lento o atropellado: ritmo del primer segundo y medio fuera de 0,8–1,3 veces el del párrafo;
    · final que se apaga: el último 0,7 s más de 6 dB por debajo de la media del párrafo."""
    if len(W) < 4: return []
    mal, t0, t1 = [], W[0][1], W[-1][2]
    if t0 > 0.15:   # entre el inicio del audio y la primera palabra: ¿hay sonido y luego un hueco?
        v = [db(a[int(x * SR): int((x + .01) * SR)]) for x in np.arange(0, t0 - 0.02, 0.01)]
        if v and max(v) > -50 and min(v[int(np.argmax(v)):] or [0]) < -55: mal.append("titubeo al empezar")
    ritmo = len(W) / max(t1 - t0, 0.5); ini = len([w for w in W if w[1] < t0 + 1.5]) / 1.5
    if not 0.8 <= ini / ritmo <= 1.3: mal.append(f"arranque {ini / ritmo:.2f}x")
    if t1 - t0 > 3 and db(a[int((t1 - .7) * SR): int(t1 * SR)]) - db(a[int(t0 * SR): int(t1 * SR)]) < -6: mal.append("final apagado")
    return mal

def genera(t):
    """Genera un párrafo entero. Se descarta la toma si la duración por carácter es anómala o si, oída literalmente,
    tiene tartamudeos o repeticiones («empe, empe, empecemos»); se reintenta con otra semilla y, si ninguna sale limpia,
    se queda la de menos fallos."""
    global SR
    mejor = None
    for semilla in (7, 11, 23, 31, 47, 59):
        torch.manual_seed(semilla)
        w, SR = m.generate_voice_clone(text=t, language="spanish", voice_clone_prompt=P)
        a = recorta(np.asarray(w[0], dtype=np.float32).reshape(-1)); r = len(a) / SR / max(len(t), 1)
        W = palabras(a); f = fallos(t, W); e = desigual(a, W)
        nota = len(f) * 10 + (0 if 0.045 <= r <= 0.090 else 5) + abs(r - 0.064) + 3 * len(e)
        if mejor is None or nota < mejor[0]: mejor = (nota, a, W)
        if not f and not e and 0.045 <= r <= 0.090: break
        print(f"  reintento (semilla {semilla}, {r:.3f} s/car, fallos {f}, arranque/final {e}): {t[:60]}", flush=True)
    if mejor[0] >= 5: print(f"  AVISO: sin toma limpia; queda la de nota {mejor[0]:.1f}: {t[:60]}", flush=True)
    return mejor[1], mejor[2]

LITERAL = "Eh... em, empe... empecemos. Bueno, o sea, este, la, la cartera."

def palabras(a):
    import torchaudio.functional as AF
    a16 = AF.resample(torch.from_numpy(a), SR, 16000).numpy()
    segs, _ = asr.transcribe(a16, language="es", word_timestamps=True, vad_filter=False, initial_prompt=LITERAL,
                             condition_on_previous_text=False)
    return [(w.word.strip(), w.start, w.end) for s in segs for w in (s.words or []) if norm(w.word)]

def fallos(t, W):
    """Tartamudeos, repeticiones o palabras sobrantes: lo oído (literal) frente al texto. Devuelve la lista de problemas."""
    import difflib
    esp = [norm(x) for x in t.split() if norm(x)]; oi = [norm(w[0]) for w in W]
    mal = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, esp, oi, autojunk=False).get_opcodes():
        if op == "replace" and "".join(oi[j1:j2]) == "".join(esp[i1:i2]): continue   # «strategy quant» = «StrategyQuant»
        extra = oi[j1:j2] if op == "insert" else (oi[j1:j2 - (i2 - i1)] if op == "replace" and j2 - j1 > i2 - i1 else [])
        vecinas = esp[max(0, i1 - 1): i2 + 1]
        for x in extra:   # sobrante que es un trozo o copia de una palabra vecina = tartamudeo/repetición
            if any(v.startswith(x) or x == v or (x.startswith(v) and len(v) >= 3) or (len(x) >= 2 and len(v) >= 3 and x[:2] == v[:2]) or (2 <= len(x) <= 4 and len(v) >= 4 and x[0] == v[0]) for v in vecinas if len(x) >= 2): mal.append(x)   # 6-12-2026: también «esas, esa» y «tietit tiene» (mismo arranque)
        if op == "insert" and j2 - j1 >= 3: mal.append("+" + " ".join(oi[j1:j2]))
        if op == "insert" and i1 == 0 and j1 == 0: mal.append("+al empezar: " + " ".join(oi[j1:j2]))
        # 7-12-2026: palabras que faltan (≥ 2 seguidas, «Como la simulación» se tragó) y arranque de párrafo cambiado («La década» → «Ya», «La misma» → «Mi misma»)
        if op == "delete" and i2 - i1 >= 2 and not any(re.search(r"[0-9]", x) for x in esp[i1:i2]): mal.append("faltan: " + " ".join(esp[i1:i2]))
        if op == "replace" and i1 == 0 and not any(re.search(r"[0-9]", x) for x in oi[j1:j2]) and "".join(oi[j1:j2]) != "".join(esp[i1:i2]): mal.append("arranque: " + " ".join(oi[j1:j2]))
        if op == "replace":   # 7-12-2026: sílaba pegada delante de la palabra («Departimos» por «Partimos»)
            for x, v in zip(oi[j1:j2], esp[i1:i2]):
                if len(v) >= 3 and x != v and x.endswith(v) and len(x) - len(v) >= 1: mal.append("prefijo:" + x)   # 6-12-2026: sílaba o palabra suelta antes de la primera palabra (p. ej. «Hoy, un…»)
    for w in W:   # 6-12-2026: palabra estirada («y» de 0,8 s tras una coma): suena a titubeo. Las cifras se excluyen (Whisper junta «treinta por ciento» en «30%»)
        n = norm(w[0])
        if n and len(n) <= 3 and not re.search(r"[0-9]", n) and (w[2] - w[1]) > 0.85: mal.append("estirada:" + n)   # solo palabras cortas: en las largas Whisper mete la pausa siguiente
    for k in range(1, len(oi)):   # palabra repetida seguida que el texto no repite
        if oi[k] == oi[k - 1] and len(oi[k]) > 2 and not any(esp[q] == esp[q - 1] == oi[k] for q in range(1, len(esp))): mal.append(oi[k] * 2)
    return mal

datos = json.load(open(g))["segments"]
TX = [hablado(s) for s in datos]
# párrafos: frases consecutivas del guion hasta PMAX caracteres o FMAX frases
grupos, cur = [], []
for i, t in enumerate(TX):
    otro = "p" in datos[i] and cur and datos[i]["p"] != datos[cur[-1]].get("p")   # párrafos marcados en el guion: se respetan
    if cur and (otro or ("p" not in datos[i] and (sum(len(TX[j]) for j in cur) + len(t) > PMAX or len(cur) >= FMAX))): grupos.append(cur); cur = []
    cur.append(i)
if cur: grupos.append(cur)

t0 = time.time(); pista, segs, t, audios = [np.zeros(int(0.4 * SR), np.float32)], [], 0.4, []
for gi, gr in enumerate(grupos):
    texto = " ".join(TX[j] for j in gr); a, W = genera(texto); dur = len(a) / SR
    # fronteras entre frases: proporción de caracteres del guion → palabra de Whisper con la misma proporción acumulada
    cs = np.cumsum([len(norm(TX[j])) for j in gr]); tot = cs[-1]
    wl = np.array([len(norm(w[0])) for w in W], float); wc = np.cumsum(wl) / wl.sum() if len(W) else np.array([])
    cortes = [0.0]
    for k in range(len(gr) - 1):
        r = cs[k] / tot
        if len(W) >= 2:
            i = int(np.argmin(np.abs(wc - r))); i = min(i, len(W) - 2)
            # se ajusta al final de frase (punto, interrogación…) más cercano en ±3 palabras; si hay dos, el de mayor pausa
            cand = [j for j in range(max(0, i - 3), min(len(W) - 1, i + 4)) if re.search(r"[.?!:;…]$", W[j][0])]
            if cand: i = min(cand, key=lambda j: (abs(j - i), -(W[j + 1][1] - W[j][2])))
            cortes.append((W[i][2] + W[i + 1][1]) / 2)
        else:
            cortes.append(dur * r)
    cortes.append(dur)
    for k, j in enumerate(gr):
        a0, a1 = cortes[k], cortes[k + 1]
        pw = [[w[0], round(t + w[1], 3), round(t + w[2], 3)] for w in W if a0 - 0.02 <= (w[1] + w[2]) / 2 < a1]
        segs.append({**datos[j], "voz": TX[j], "start": round(t + a0, 3), "duration": round(a1 - a0, 3), "end": round(t + a1, 3), "palabras": pw})
    audios.append(a); t += dur + PAUSA_P
    print(f"párrafo {gi + 1}/{len(grupos)} ({', '.join(datos[j]['id'] for j in gr)}): {dur:.1f} s, {len(W)} palabras ({time.time() - t0:.0f} s)", flush=True)
# 5-12-2026: cada párrafo es una generación distinta y puede salir más fuerte o más flojo que el anterior; se iguala
# la sonoridad de la voz de cada párrafo a la mediana (solo volumen, máximo ±3 dB; nunca tiempo ni tono)
def sonoridad(x):
    v = [db(x[k: k + int(.05 * SR)]) for k in range(0, len(x) - int(.05 * SR), int(.05 * SR))]; v = [q for q in v if q > -45]
    return float(np.mean(v)) if v else -30.0
nv = [sonoridad(x) for x in audios]; med = float(np.median(nv))
for x, n in zip(audios, nv):
    gdb = float(np.clip(med - n, -3, 3)); pista += [x * 10 ** (gdb / 20), np.zeros(int(PAUSA_P * SR), np.float32)]
print("sonoridad por párrafo (dB):", [round(q, 1) for q in nv], "→ mediana", round(med, 1), flush=True)
sf.write(f"{d}/crudo.wav", np.concatenate(pista), SR)
json.dump({"provider": "qwen3-tts-1.7b-base-parrafos", "duration": round(segs[-1]["end"], 3), "segments": segs},
          open(f"{d}/manifest.json", "w"), ensure_ascii=False, indent=1)
