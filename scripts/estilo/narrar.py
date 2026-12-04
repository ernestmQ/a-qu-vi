"""Genera una narración nueva con el ESTILO de un perfil (perfil.py), con el motor elegido.

  python narrar.py --motor voxcpm|indextts|qwen --perfil DIR --guion G.json|T.txt --salida OUT
                   [--ref p01-p03 | --ref p01,p05 | --ref auto] [--solo s04,s05] [--nombre NOMBRE]

- El guion es un JSON {"segments":[{"id","text","p"?}]} o un texto con párrafos separados por línea en blanco.
- Genera POR PÁRRAFOS (como habla una persona, no frase a frase). Cada toma se oye literalmente (Whisper) y se
  descarta si tartamudea, repite o tiene una duración anómala; se reintenta con otra semilla.
- La referencia interpretativa es un tramo continuo de la grabación (ultimate cloning de VoxCPM2: audio + su transcripción;
  IndexTTS 2.5: timbre y emoción del mismo audio; Qwen3: audio + transcripción).
- Salida: OUT/<nombre>.wav y .mp3, OUT/parrafos/<id>.wav y OUT/manifest.json (frases con inicio/fin y palabras)."""
import argparse, json, os, re, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comun import SR, leer, escribir, exportar_mp3, remuestrea, transcribe, fallos, faltan, norm, para_voz, guarda_json, recorta, silabas

PAUSA_P = float(os.environ.get("AQ_PAUSA_P", "0.95"))    # entre párrafos (0,75 + 0,2 de final de frase)
PAUSA_F = float(os.environ.get("AQ_PAUSA_F", "0.2"))     # silencio extra al final de cada frase dentro del párrafo (guía §3)


def silencio_cercano(a, c, rad=0.25, lim=None):
    """Punto más silencioso (ventana de 20 ms) a ±rad s del corte previsto, sin salirse del hueco entre la última palabra
    de una frase y la primera de la siguiente (lim): así la pausa nunca se mete después de una palabra corta («Y», «Lo»)."""
    v, h = int(0.02 * SR), int(0.005 * SR); lo, hi = c - rad, c + rad
    if lim: lo, hi = max(lo, lim[0] - 0.03), min(hi, lim[1] + 0.03)
    i0, i1 = max(v, int(lo * SR)), min(len(a) - v, int(hi * SR))
    mejor, pos = 9.0, int(c * SR)
    for i in range(i0, i1, h):
        e = float(np.sqrt((a[i - v // 2:i + v // 2] ** 2).mean()))
        if e < mejor - 1e-7 or (abs(e - mejor) < 1e-7 and abs(i - c * SR) < abs(pos - c * SR)): mejor, pos = e, i
    return pos / SR


# ---------------- motores ----------------
class Qwen:
    def __init__(s, ref, txt):
        from qwen_tts import Qwen3TTSModel
        s.m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cpu", dtype=torch.float32)
        s.P = s.m.create_voice_clone_prompt(ref_audio=ref, ref_text=txt)

    def gen(s, t):
        w, sr = s.m.generate_voice_clone(text=t, language="spanish", voice_clone_prompt=s.P)
        return np.asarray(w[0], np.float32).reshape(-1), sr


class VoxCPM:
    """VoxCPM2 en modo Ultimate Cloning: continúa el audio de referencia a partir de su transcripción exacta."""
    def __init__(s, ref, txt):
        from voxcpm import VoxCPM as V
        s.m = V.from_pretrained("openbmb/VoxCPM2", load_denoiser=False); s.ref, s.txt = ref, txt
        s.cfg = float(os.environ.get("AQ_VOX_CFG", "2.0")); s.pasos = int(os.environ.get("AQ_VOX_PASOS", "10"))

    def gen(s, t):
        w = s.m.generate(text=t, prompt_wav_path=s.ref, prompt_text=s.txt, reference_wav_path=s.ref,
                         cfg_value=s.cfg, inference_timesteps=s.pasos)
        return np.asarray(w, np.float32).reshape(-1), s.m.tts_model.sample_rate


class IndexTTS:
    """IndexTTS 2.5 (Bilibili): timbre y emoción tomados del mismo audio de referencia; español = lang «es»."""
    def __init__(s, ref, txt):
        repo = os.environ.get("AQ_INDEXTTS", "/tmp/index-tts"); s.cwd = os.getcwd(); os.chdir(repo); sys.path.insert(0, repo)
        from indextts.infer_v2_5 import IndexTTS2
        s.m = IndexTTS2(cfg_path="checkpoints/config.yaml", model_dir="checkpoints", device=os.environ.get("AQ_DISPOSITIVO", "cpu"))
        os.chdir(s.cwd); s.ref = os.path.abspath(ref); s.repo = repo

    def gen(s, t):
        import soundfile as sf
        tmp = "/tmp/_itts.wav"; os.chdir(s.repo)
        try: s.m.infer(spk_audio_prompt=s.ref, text=t, output_path=tmp, lang="es", verbose=False)
        finally: os.chdir(s.cwd)
        a, sr = sf.read(tmp, dtype="float32")
        return (a.mean(1) if a.ndim > 1 else a), sr


MOTORES = {"qwen": Qwen, "voxcpm": VoxCPM, "indextts": IndexTTS}


# ---------------- referencia ----------------
def referencia(perfil, sel, out):
    """Tramo continuo de la grabación original que cubre los fragmentos elegidos → (wav, transcripción)."""
    P = json.load(open(os.path.join(perfil, "perfil.json"))); C = {c["id"]: c for c in P["clips"]}; ids = list(C)
    if sel == "auto":   # el tramo de ~30 s con más naturalidad: los primeros párrafos completos que sumen 25–40 s
        tomados, d = [], 0
        for i in ids:
            tomados.append(i); d += C[i]["fin"] - C[i]["ini"]
            if d >= 25: break
    elif "-" in sel:
        a, b = sel.split("-"); tomados = ids[ids.index(a): ids.index(b) + 1]
    else:
        tomados = sel.split(",")
    k = C[tomados[0]]["audio"]; ini, fin = C[tomados[0]]["ini"], C[tomados[-1]]["fin"]
    a = leer(os.path.join(perfil, P["originales"][k]))[int(ini * SR): int(fin * SR)]
    ruta = os.path.join(out, "referencia.wav"); escribir(ruta, a)
    txt = " ".join(C[i]["texto"] for i in tomados)
    open(os.path.join(out, "referencia.txt"), "w").write(txt)
    return ruta, txt, tomados, P


# ---------------- generación ----------------
def grupos_de(datos):
    g, cur = [], []
    for i, s in enumerate(datos):
        otro = cur and ("p" in s and s["p"] != datos[cur[-1]].get("p"))
        lleno = cur and "p" not in s and (sum(len(datos[j]["text"]) for j in cur) + len(s["text"]) > 430 or len(cur) >= 4)
        if otro or lleno: g.append(cur); cur = []
        cur.append(i)
    if cur: g.append(cur)
    return g


def leer_guion(ruta):
    if ruta.endswith(".json"): return json.load(open(ruta))["segments"]
    S = []
    for n, p in enumerate(x.strip().replace("\n", " ") for x in open(ruta).read().split("\n\n") if x.strip()):
        for f in re.split(r"(?<=[.?!])\s+(?=[A-ZÁÉÍÓÚÑ¿¡])", p): S.append({"id": f"s{len(S) + 1:02d}", "text": f, "p": n + 1})
    return S


def toma(motor, t, rango):
    """Mejor toma de un párrafo: sin tartamudeos ni repeticiones y con velocidad dentro del rango del perfil."""
    mejor = None
    for semilla in (7, 11, 23, 31, 47, 59)[: int(os.environ.get("AQ_TOMAS", "6"))]:
        torch.manual_seed(semilla); np.random.seed(semilla)
        a, sr = motor.gen(t); a = recorta(remuestrea(a, sr, SR))
        W = transcribe(a); f = fallos(t, W)
        pausas = sum(h for h in (W[k + 1][1] - W[k][2] for k in range(len(W) - 1)) if h >= 0.18)
        habla = max(0.3, (W[-1][2] - W[0][1]) - pausas) if W else len(a) / SR   # como en el perfil: sin pausas
        v = silabas(t) / habla; fuera = not (rango[0] <= v <= rango[1])
        nota = 10 * len(f) + (5 if fuera else 0)
        if mejor is None or nota < mejor[0]: mejor = (nota, a, W, semilla, f, round(v, 2))
        if nota == 0: break
        print(f"   reintento (semilla {semilla}, {v:.1f} sil/s, fallos {f})", flush=True)
    return mejor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--motor", required=True, choices=MOTORES); ap.add_argument("--perfil")
    ap.add_argument("--guion", required=True); ap.add_argument("--salida", required=True)
    ap.add_argument("--ref", default="auto"); ap.add_argument("--solo", default=""); ap.add_argument("--nombre", default=None)
    ap.add_argument("--ref-wav"); ap.add_argument("--ref-txt"); ap.add_argument("--velocidad", type=float, default=6.45)
    o = ap.parse_args(); os.makedirs(os.path.join(o.salida, "parrafos"), exist_ok=True)
    torch.set_num_threads(os.cpu_count() or 4)
    if o.ref_wav:   # producción: referencia fija (siempre la misma, para que la voz no cambie entre vídeos)
        ref, txt, tomados, vm = o.ref_wav, open(o.ref_txt).read().strip(), ["fija"], o.velocidad
    else:
        ref, txt, tomados, P = referencia(o.perfil, o.ref, o.salida); vm = P["prosodia_media"].get("silabas_s", 5.5)
    rango = (vm * 0.72, vm * 1.3)   # como en el curso (decisión del usuario, 3-12-2026)
    print(f"referencia {tomados[0]}–{tomados[-1]} ({len(leer(ref)) / SR:.1f} s); velocidad del perfil {vm} sil/s", flush=True)
    t0 = time.time(); motor = MOTORES[o.motor](ref, txt); print(f"motor {o.motor} cargado ({time.time() - t0:.0f} s)", flush=True)
    datos = leer_guion(o.guion); solo = set(filter(None, o.solo.split(",")))
    pista, segs, t, info = [np.zeros(int(0.3 * SR), np.float32)], [], 0.3, []
    for gr in grupos_de(datos):
        if solo and not any(datos[j]["id"] in solo or f"p{datos[j].get('p', 0):02d}" in solo for j in gr): continue
        TX = [para_voz(datos[j].get("voz") or datos[j].get("sub") or datos[j]["text"]) for j in gr]; texto = " ".join(TX)   # «voz»: cómo se lee
        t1 = time.time(); nota, a, W, semilla, f, v = toma(motor, texto, rango); dur = len(a) / SR
        pid = f"p{datos[gr[0]]['p']:02d}" if "p" in datos[gr[0]] else datos[gr[0]]["id"]
        escribir(os.path.join(o.salida, "parrafos", pid + ".wav"), a)
        # frases dentro del párrafo: corte en el final de frase más cercano a la proporción de caracteres
        cs = np.cumsum([len(norm(x)) for x in TX]); wl = np.array([len(norm(w[0])) for w in W], float)
        wc = np.cumsum(wl) / wl.sum() if len(W) else np.array([]); cortes = [0.0]; huecos = []
        for k in range(len(gr) - 1):
            r = cs[k] / cs[-1]
            if len(W) >= 2:
                i = min(int(np.argmin(np.abs(wc - r))), len(W) - 2)
                cand = [j for j in range(max(0, i - 3), min(len(W) - 1, i + 4)) if re.search(r"[.?!:;…]$", W[j][0])]
                if cand: i = min(cand, key=lambda j: (abs(j - i), -(W[j + 1][1] - W[j][2])))
                cortes.append((W[i][2] + W[i + 1][1]) / 2); huecos.append((W[i][2], W[i + 1][1]))
            else: cortes.append(dur * r); huecos.append(None)
        cortes.append(dur)
        # pausa de final de frase: se mete en el silencio real más cercano a cada corte interno
        if PAUSA_F > 0 and len(gr) > 1:
            cortes = [0.0] + [silencio_cercano(a, c, lim=hz) for c, hz in zip(cortes[1:-1], huecos)] + [dur]
            # la pausa solo se mete donde de verdad hay silencio; si el punto aún tiene voz, la frase queda como salió (sin corte audible)
            rms = lambda c: float(np.sqrt((a[max(0, int(c * SR) - int(.01 * SR)): int(c * SR) + int(.01 * SR)] ** 2).mean()))
            mete = [rms(c) < 0.004 for c in cortes[1:-1]]
            trozos, fd = [], int(0.012 * SR)
            for k in range(len(gr)):
                x = a[int(cortes[k] * SR): int(cortes[k + 1] * SR)].copy()
                if k and mete[k - 1]: x[:fd] *= np.linspace(0, 1, fd)
                if k < len(gr) - 1 and mete[k]: x[-fd:] *= np.linspace(1, 0, fd); trozos += [x, np.zeros(int(PAUSA_F * SR), np.float32)]
                else: trozos.append(x)
            a = np.concatenate(trozos); dur = len(a) / SR
            desp = lambda x: x + PAUSA_F * sum(1 for c, mt in zip(cortes[1:-1], mete) if mt and x >= c)
            W = [(w[0], desp(w[1]), desp(w[2])) for w in W]
            cortes = [0.0] + [c + PAUSA_F * sum(mete[:i + 1]) for i, c in enumerate(cortes[1:-1])] + [dur]
            escribir(os.path.join(o.salida, "parrafos", pid + ".wav"), a)
        for k, j in enumerate(gr):
            a0, a1 = cortes[k], cortes[k + 1]
            segs.append({**datos[j], "voz": TX[k], "start": round(t + a0, 3), "duration": round(a1 - a0, 3), "end": round(t + a1, 3),
                         "palabras": [[w[0], round(t + w[1], 3), round(t + w[2], 3)] for w in W if a0 - 0.02 <= (w[1] + w[2]) / 2 < a1]})
        info.append({"parrafo": pid, "dur": round(dur, 2), "semilla": semilla, "fallos": f, "silabas_s": v, "seg": round(time.time() - t1)})
        pista += [a, np.zeros(int(PAUSA_P * SR), np.float32)]; t += dur + PAUSA_P
        print(f"{pid}: {dur:.1f} s, semilla {semilla}, {v} sil/s, fallos {f or 'ninguno'} ({time.time() - t1:.0f} s)", flush=True)
    nombre = o.nombre or o.motor; wav = os.path.join(o.salida, nombre + ".wav")
    escribir(wav, np.concatenate(pista)); exportar_mp3(wav, os.path.join(o.salida, nombre + ".mp3"))
    guarda_json({"provider": f"estilo-{o.motor}", "referencia": tomados, "duration": round(segs[-1]["end"], 3) if segs else 0,
                 "segments": segs, "tomas": info, "segundos": round(time.time() - t0)}, os.path.join(o.salida, "manifest.json"))
    print(f"listo: {wav} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
