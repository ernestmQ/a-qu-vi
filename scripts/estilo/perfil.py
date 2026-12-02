"""Crea un PERFIL DE ESTILO reutilizable a partir de grabaciones autorizadas (WAV o MP3).

  python perfil.py <dir_perfil> <audio1> [<audio2> ...] [--texto texto.txt|guion.json] [--nombre NOMBRE]

- Convierte cada grabación a 24 kHz mono y la transcribe (faster-whisper, con marcas de tiempo por palabra).
- Si se da el texto leído (párrafos separados por línea en blanco, o guion con «p»), corta la grabación por esos párrafos;
  si no, la corta en fragmentos de 6–20 s en pausas largas y finales de frase.
- Guarda cada fragmento (clips/*.wav) con su transcripción exacta y sus palabras, y unas estadísticas de prosodia
  (velocidad, pausas, entonación) que sirven de objetivo para generar y para evaluar.
El perfil se reutiliza: narrar.py elige de él las referencias interpretativas."""
import argparse, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comun import SR, leer, escribir, transcribe, empareja, palabras_de, silabas, guarda_json, norm


def parrafos_de(ruta):
    if ruta.endswith(".json"):
        import json
        S = json.load(open(ruta))["segments"]; ps = {}
        for s in S: ps.setdefault(s.get("p", s["id"]), []).append(s.get("sub") or s["text"])
        return [" ".join(v) for v in ps.values()]
    return [p.strip().replace("\n", " ") for p in open(ruta).read().split("\n\n") if p.strip()]


def prosodia(a, W, texto):
    """Estadísticas de un fragmento: velocidad de articulación, pausas internas y entonación."""
    from evalua import f0_semitonos
    dur = len(a) / SR
    huecos = [(W[k + 1][1] - W[k][2]) for k in range(len(W) - 1)]
    pausas = [h for h in huecos if h >= 0.18]
    habla = max(0.5, (W[-1][2] - W[0][1]) - sum(pausas)) if W else dur
    f0 = f0_semitonos(a, SR)
    return {"dur": round(dur, 2), "silabas_s": round(silabas(texto) / habla, 2), "pausas_10pal": round(10 * len(pausas) / max(1, len(W)), 2),
            "pausa_media": round(float(np.mean(pausas)), 3) if pausas else 0.0, "f0_media_st": round(float(np.nanmedian(f0)), 2) if np.isfinite(f0).any() else None,
            "f0_rango_st": round(float(np.nanpercentile(f0, 95) - np.nanpercentile(f0, 5)), 2) if np.isfinite(f0).sum() > 10 else None}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("audios", nargs="+")
    ap.add_argument("--texto"); ap.add_argument("--nombre", default="voz"); o = ap.parse_args()
    os.makedirs(os.path.join(o.dir, "clips"), exist_ok=True)
    clips, orig = [], []
    P = parrafos_de(o.texto) if o.texto else None
    for k, ruta in enumerate(o.audios):
        a = leer(ruta); escribir(os.path.join(o.dir, f"original_{k}.wav"), a); orig.append(f"original_{k}.wav")
        W = transcribe(a, literal=False)
        print(f"{os.path.basename(ruta)}: {len(a) / SR:.1f} s, {len(W)} palabras", flush=True)
        if P and k == 0:
            # cortes entre párrafos: última palabra de un párrafo ↔ primera del siguiente (alineación por secuencia)
            todo = " ".join(P); m = empareja(todo, W); lims = np.cumsum([len(palabras_de(p)) for p in P])
            idx = []
            for i0, i1 in zip(np.r_[0, lims[:-1]], lims):
                js = [m[i] for i in range(i0, i1) if i in m]
                idx.append((min(js), max(js)) if js else None)
            for n, (p, r) in enumerate(zip(P, idx)):
                if r is None: continue
                j0, j1 = r
                ini = (W[j0 - 1][2] + W[j0][1]) / 2 if j0 > 0 else max(0.0, W[j0][1] - 0.25)
                fin = (W[j1][2] + W[j1 + 1][1]) / 2 if j1 + 1 < len(W) else min(len(a) / SR, W[j1][2] + 0.4)
                clips.append({"id": f"p{n + 1:02d}", "audio": k, "ini": round(ini, 3), "fin": round(fin, 3), "texto": p,
                              "palabras": [[w[0], round(w[1] - ini, 3), round(w[2] - ini, 3)] for w in W[j0:j1 + 1]]})
        else:
            # sin texto: fragmentos de 6–20 s cortados en pausas ≥ 0,35 s tras final de frase (o ≥ 0,6 s)
            ini_j = 0
            for j in range(len(W)):
                ult = j == len(W) - 1; hueco = 9 if ult else W[j + 1][1] - W[j][2]
                dur = W[j][2] - W[ini_j][1]
                if ult or (dur >= 6 and ((hueco >= 0.35 and re.search(r"[.?!]$", W[j][0])) or hueco >= 0.6)) or dur >= 20:
                    ini = max(0.0, W[ini_j][1] - 0.15); fin = min(len(a) / SR, W[j][2] + min(0.3, hueco / 2))
                    clips.append({"id": f"a{k}c{len(clips) + 1:02d}", "audio": k, "ini": round(ini, 3), "fin": round(fin, 3),
                                  "texto": " ".join(w[0] for w in W[ini_j:j + 1]),
                                  "palabras": [[w[0], round(w[1] - ini, 3), round(w[2] - ini, 3)] for w in W[ini_j:j + 1]]})
                    ini_j = j + 1
        for c in clips:
            if c["audio"] != k or "archivo" in c: continue
            x = a[int(c["ini"] * SR): int(c["fin"] * SR)]; c["archivo"] = f"clips/{c['id']}.wav"
            escribir(os.path.join(o.dir, c["archivo"]), x)
            c["prosodia"] = prosodia(x, [(w[0], w[1], w[2]) for w in c["palabras"]], c["texto"])
    pr = [c["prosodia"] for c in clips]
    media = {k: round(float(np.mean([p[k] for p in pr if p.get(k) is not None])), 3) for k in pr[0]} if pr else {}
    guarda_json({"nombre": o.nombre, "sr": SR, "originales": orig, "clips": clips, "prosodia_media": media}, os.path.join(o.dir, "perfil.json"))
    print(f"perfil «{o.nombre}»: {len(clips)} fragmentos; prosodia media {media}")


if __name__ == "__main__":
    main()
