"""Utilidades comunes del sistema de estilo interpretativo: audio, transcripción literal, normalización y control de tomas."""
import difflib, json, os, re, subprocess, unicodedata
import numpy as np

SR = 24000


def leer(ruta, sr=SR):
    """Cualquier WAV/MP3/FLAC → float32 mono a sr (vía ffmpeg)."""
    b = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", ruta, "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
                       capture_output=True, check=True).stdout
    return np.frombuffer(b, np.float32).copy()


def escribir(ruta, a, sr=SR):
    import soundfile as sf
    sf.write(ruta, np.asarray(a, np.float32), sr)


def exportar_mp3(wav, mp3, kbps=192):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", wav, "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
                    "-ar", "48000", "-c:a", "libmp3lame", "-b:a", f"{kbps}k", mp3], check=True)


def remuestrea(a, de, a_sr):
    if de == a_sr: return np.asarray(a, np.float32)
    import torch, torchaudio.functional as AF
    return AF.resample(torch.from_numpy(np.asarray(a, np.float32)), de, a_sr).numpy()


def norm(t):
    t = unicodedata.normalize("NFKD", t.lower()); t = "".join(c for c in t if not unicodedata.combining(c))
    return re.sub(r"[^a-zñ0-9]+", "", t)


def palabras_de(t): return [norm(x) for x in t.split() if norm(x)]


def silabas(t):
    """Sílabas aproximadas en español: grupos vocálicos."""
    t = unicodedata.normalize("NFKD", t.lower()); t = "".join(c for c in t if not unicodedata.combining(c))
    return max(1, len(re.findall(r"[aeiouy]+", t)))


def recorta(a, sr=SR, u=0.01):
    """Quita el silencio de los extremos sin comerse el final de las palabras: 0,05 s antes y 0,25 s después
    del último sonido, con entrada (10 ms) y salida (60 ms) suaves para que no se oiga ningún corte."""
    i = np.where(np.abs(a) > u)[0]
    if not len(i): return a
    x = a[max(0, i[0] - int(.05 * sr)): min(len(a), i[-1] + int(.25 * sr))].copy()
    fi, fo = min(len(x), int(.01 * sr)), min(len(x), int(.06 * sr))
    x[:fi] *= np.linspace(0, 1, fi); x[-fo:] *= np.linspace(1, 0, fo)
    return x


# ---------- transcripción ----------
_ASR = {}
LITERAL = "Eh... em, empe... empecemos. Bueno, o sea, este, la, la cartera."


def asr(modelo="small"):
    if modelo not in _ASR:
        from faster_whisper import WhisperModel
        _ASR[modelo] = WhisperModel(modelo, device="cpu", compute_type="int8")
    return _ASR[modelo]


def transcribe(a, sr=SR, literal=True, modelo="small"):
    """Palabras [(texto, inicio, fin)] en segundos. literal=True: no limpia tartamudeos ni muletillas."""
    a16 = remuestrea(a, sr, 16000)
    kw = dict(initial_prompt=LITERAL, condition_on_previous_text=False) if literal else {}
    segs, _ = asr(modelo).transcribe(a16, language="es", word_timestamps=True, vad_filter=False, **kw)
    return [(w.word.strip(), float(w.start), float(w.end)) for s in segs for w in (s.words or []) if norm(w.word)]


def fallos(t, W):
    """Tartamudeos, repeticiones o palabras sobrantes de lo oído (W) frente al texto t."""
    esp = palabras_de(t); oi = [norm(w[0]) for w in W]; mal = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, esp, oi, autojunk=False).get_opcodes():
        if op == "replace" and "".join(oi[j1:j2]) == "".join(esp[i1:i2]): continue
        extra = oi[j1:j2] if op == "insert" else (oi[j1:j2 - (i2 - i1)] if op == "replace" and j2 - j1 > i2 - i1 else [])
        vecinas = esp[max(0, i1 - 1): i2 + 1]
        for x in extra:
            if any(v.startswith(x) or x == v for v in vecinas if len(x) >= 2): mal.append(x)
        if op == "insert" and j2 - j1 >= 3: mal.append("+" + " ".join(oi[j1:j2]))
    for k in range(1, len(oi)):
        if oi[k] == oi[k - 1] and len(oi[k]) > 2 and not any(esp[q] == esp[q - 1] == oi[k] for q in range(1, len(esp))): mal.append(oi[k] * 2)
    return mal


def faltan(t, W):
    """Palabras del texto que no se oyen (sílabas tragadas, «por ciento» que desaparece…). Cifras y símbolos se pasan a letra en los dos lados; se ignoran las palabras de 1–2 letras, que el transcriptor pierde a menudo."""
    esp = palabras_de(para_voz(t)); oi = palabras_de(para_voz(" ".join(w[0] for w in W))); mal = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, esp, oi, autojunk=False).get_opcodes():
        if op in ("delete", "replace"):
            if op == "replace" and "".join(esp[i1:i2]) == "".join(oi[j1:j2]): continue
            mal += [x for x in esp[i1:i2] if len(x) > 2]
    return mal


def wer(t, W):
    esp = palabras_de(t); oi = [norm(w[0]) for w in W]
    sm = difflib.SequenceMatcher(None, esp, oi, autojunk=False)
    ok = sum(b.size for b in sm.get_matching_blocks())
    return 1 - ok / max(1, len(esp))


def empareja(t, W):
    """Índice de palabra del texto → índice en W (solo coincidencias exactas)."""
    esp = palabras_de(t); oi = [norm(w[0]) for w in W]; m = {}
    for b in difflib.SequenceMatcher(None, esp, oi, autojunk=False).get_matching_blocks():
        for k in range(b.size): m[b.a + k] = b.b + k
    return m


def para_voz(t):
    """Texto tal como se le pasa al motor: números en letra (numeros.py) y ayudas de pronunciación."""
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from numeros import para_voz as pv
    t = pv(t).replace("{", "").replace("}", "")
    for a, b in ((r"\bMAD\b", "eme a de"), (r"\bcvxpy\b", "ce uve equis pai"), (r"\bHRP\b", "hache erre pe"),
                 (r"\bopera\b", "opéra"), (r"\bOpera\b", "Opéra")): t = re.sub(a, b, t)
    return t


def guarda_json(o, ruta): json.dump(o, open(ruta, "w"), ensure_ascii=False, indent=1)
