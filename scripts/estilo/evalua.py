"""Evalúa narraciones generadas frente a la GRABACIÓN REAL del mismo texto (párrafos que el motor no oyó).

  python evalua.py --perfil DIR --gen OUT1 [OUT2 ...] --salida resultados.json

Para cada párrafo generado (OUT/parrafos/pNN.wav) y su grabación real (perfil clips/pNN.wav) mide, por separado:
- similitud vocal: coseno entre huellas de voz ECAPA (SpeechBrain) generada ↔ real;
- ritmo: sílabas por segundo de habla (sin pausas), relación con la real; correlación de la duración de cada palabra;
- pausas: dónde se para (tras qué palabras) → F1 frente a la real; tiempo total de pausa;
- entonación: rango y variación del tono (semitonos) y correlación del tono medio palabra a palabra;
- énfasis: correlación de la energía palabra a palabra;
- naturalidad: UTMOS (predictor de MOS, 1–5) y WER (inteligibilidad).
Las correlaciones palabra a palabra se calculan sobre las palabras que ambas versiones dicen igual."""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comun import SR, leer, transcribe, empareja, silabas, wer, guarda_json

HOP = 0.01


def f0_semitonos(a, sr=SR):
    import librosa
    x = librosa.resample(np.asarray(a, np.float32), orig_sr=sr, target_sr=16000) if sr != 16000 else a
    f0, vf, _ = librosa.pyin(x, fmin=60, fmax=320, sr=16000, frame_length=1024, hop_length=160)
    return np.where(vf, 12 * np.log2(np.maximum(f0, 1) / 100.0), np.nan)


def rms_db(a, sr=SR):
    n = int(HOP * sr); k = len(a) // n
    f = a[: k * n].reshape(k, n)
    return 20 * np.log10(np.sqrt((f ** 2).mean(1)) + 1e-5)


class Huella:
    def __init__(s):
        from speechbrain.inference.speaker import EncoderClassifier
        s.m = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb", savedir="/tmp/ecapa", run_opts={"device": "cpu"})

    def __call__(s, a, sr=SR):
        import torch, librosa
        x = librosa.resample(np.asarray(a, np.float32), orig_sr=sr, target_sr=16000)
        e = s.m.encode_batch(torch.from_numpy(x)[None]).squeeze().numpy()
        return e / np.linalg.norm(e)


class Mos:
    def __init__(s):
        import torch
        s.m = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True)

    def __call__(s, a, sr=SR):
        import torch, librosa
        x = librosa.resample(np.asarray(a, np.float32), orig_sr=sr, target_sr=16000)
        with torch.no_grad(): return float(s.m(torch.from_numpy(x)[None], 16000).item())


def rasgos(a, W, texto):
    """Rasgos por palabra del texto (índice del texto → duración, tono, energía) y pausas tras cada palabra."""
    f0 = f0_semitonos(a); en = rms_db(a); m = empareja(texto, W); R = {}
    for i, j in m.items():
        w = W[j]; s0, s1 = int(w[1] / HOP), max(int(w[1] / HOP) + 1, int(w[2] / HOP))
        tono = f0[s0:s1]; tono = tono[np.isfinite(tono)]
        R[i] = {"dur": w[2] - w[1], "dur_sil": (w[2] - w[1]) / silabas(w[0]), "f0": float(np.median(tono)) if len(tono) >= 3 else np.nan,
                "en": float(np.mean(en[s0:s1])) if s1 <= len(en) else np.nan}
    # tono sin la caída natural a lo largo de la frase: lo que queda son los acentos y énfasis propios del hablante
    ks = sorted(R); f = np.array([R[k]["f0"] for k in ks]); ok = np.isfinite(f)
    if ok.sum() >= 5:
        c = np.polyfit(np.array(ks)[ok], f[ok], 1)
        for k, v in zip(ks, f): R[k]["f0_det"] = v - np.polyval(c, k)
    else:
        for k in ks: R[k]["f0_det"] = np.nan
    inv = {j: i for i, j in m.items()}
    pausas = {inv[j]: W[j + 1][1] - W[j][2] for j in range(len(W) - 1) if j in inv and W[j + 1][1] - W[j][2] >= 0.18}
    habla = max(0.3, (W[-1][2] - W[0][1]) - sum(pausas.values())) if W else 1
    tf = f0[np.isfinite(f0)]
    # variación del tempo entre tramos de habla (entre pausas): la gente acelera y frena; una voz «leída» va uniforme
    tramos, ini = [], 0
    for j in range(len(W)):
        if j == len(W) - 1 or W[j + 1][1] - W[j][2] >= 0.18:
            d = W[j][2] - W[ini][1]
            if d > 0.6: tramos.append(sum(silabas(w[0]) for w in W[ini:j + 1]) / d)
            ini = j + 1
    return {"tempo_cv": float(np.std(tramos) / np.mean(tramos)) if len(tramos) >= 2 else np.nan,"palabras": R, "pausas": pausas, "silabas_s": silabas(texto) / habla,
            "f0_rango": float(np.percentile(tf, 95) - np.percentile(tf, 5)) if len(tf) > 10 else np.nan,
            "f0_sd": float(np.std(tf)) if len(tf) > 10 else np.nan, "pausa_total": sum(pausas.values()), "dur": len(a) / SR}


def corr(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float); ok = np.isfinite(x) & np.isfinite(y)
    return float(np.corrcoef(x[ok], y[ok])[0, 1]) if ok.sum() >= 5 and np.std(x[ok]) > 0 and np.std(y[ok]) > 0 else np.nan


def compara(real, gen):
    comunes = sorted(set(real["palabras"]) & set(gen["palabras"]))
    c = lambda k: corr([real["palabras"][i][k] for i in comunes], [gen["palabras"][i][k] for i in comunes])
    pr, pg = set(real["pausas"]), set(gen["pausas"])
    acierto = len(pr & pg); prec = acierto / len(pg) if pg else (1.0 if not pr else 0.0); rec = acierto / len(pr) if pr else 1.0
    return {"ritmo_relacion": gen["silabas_s"] / real["silabas_s"], "ritmo_corr_dur": c("dur"),
            "pausas_f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0, "pausas_relacion": (gen["pausa_total"] + 0.05) / (real["pausa_total"] + 0.05),
            "tono_corr": c("f0"), "tono_rango_relacion": gen["f0_rango"] / real["f0_rango"], "energia_corr": c("en"),
            "dur_relacion": gen["dur"] / real["dur"], "ritmo_corr_silaba": c("dur_sil"), "tono_corr_acentos": c("f0_det"),
            "tono_sd_relacion": gen["f0_sd"] / real["f0_sd"], "tempo_cv_relacion": (gen["tempo_cv"] + 0.02) / (real["tempo_cv"] + 0.02)}


def puntos(m):
    """Resumen 0–100 por aspecto (100 = igual que la grabación real)."""
    lim = lambda x: float(np.clip(x, 0, 100))
    rel = lambda r, tol: lim(100 * (1 - abs(np.log(max(r, 1e-3))) / np.log(tol)))
    return {"similitud_vocal": lim(100 * (m["sim_voz"] - 0.3) / 0.6),
            "ritmo": lim(0.3 * rel(m["ritmo_relacion"], 1.5) + 0.5 * 100 * max(0, np.nan_to_num(m["ritmo_corr_silaba"]))
                         + 0.2 * rel(np.nan_to_num(m["tempo_cv_relacion"], nan=1.0), 2.5)),
            "pausas": lim(0.6 * 100 * m["pausas_f1"] + 0.4 * rel(m["pausas_relacion"], 3)),
            "entonacion": lim(0.6 * 100 * max(0, np.nan_to_num(m["tono_corr_acentos"])) + 0.2 * rel(m["tono_rango_relacion"], 2)
                              + 0.2 * rel(np.nan_to_num(m["tono_sd_relacion"], nan=1.0), 2)),
            "enfasis": lim(100 * max(0, np.nan_to_num(m["energia_corr"]))),
            "naturalidad": lim(100 * (m["mos"] - 1) / (m["mos_real"] - 1)) if m["mos_real"] > 1 else np.nan}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--perfil", required=True); ap.add_argument("--gen", nargs="+", required=True)
    ap.add_argument("--salida", required=True); o = ap.parse_args()
    P = json.load(open(os.path.join(o.perfil, "perfil.json"))); C = {c["id"]: c for c in P["clips"]}
    hu, mos = Huella(), Mos(); cache = {}
    res = {}
    for g in o.gen:
        man = json.load(open(os.path.join(g, "manifest.json"))); nombre = os.path.basename(g.rstrip("/"))
        filas = []
        for f in sorted(os.listdir(os.path.join(g, "parrafos"))):
            pid = f[:-4]
            if pid not in C or pid in man.get("referencia", []): continue   # solo párrafos que el motor no oyó
            c = C[pid]; texto = c["texto"]
            if pid not in cache:
                ar = leer(os.path.join(o.perfil, c["archivo"])); Wr = [tuple(w) for w in c["palabras"]]
                cache[pid] = (ar, rasgos(ar, Wr, texto), hu(ar), mos(ar))
            ar, rr, er, mr = cache[pid]
            ag = leer(os.path.join(g, "parrafos", f)); Wg = transcribe(ag, literal=False)
            rg = rasgos(ag, Wg, texto); m = compara(rr, rg)
            m.update({"parrafo": pid, "sim_voz": float(np.dot(er, hu(ag))), "mos": mos(ag), "mos_real": mr, "wer": wer(texto, Wg),
                      "silabas_s": rg["silabas_s"], "silabas_s_real": rr["silabas_s"]})
            m["puntos"] = puntos(m); filas.append(m)
            print(nombre, pid, {k: round(v, 1) for k, v in m["puntos"].items()}, flush=True)
        if not filas: continue
        med = {k: float(np.nanmean([x[k] for x in filas])) for k in filas[0] if isinstance(filas[0][k], (int, float))}
        med["puntos"] = {k: float(np.nanmean([x["puntos"][k] for x in filas])) for k in filas[0]["puntos"]}
        res[nombre] = {"referencia": man.get("referencia"), "parrafos": filas, "media": med, "tomas": man.get("tomas"), "segundos": man.get("segundos")}
        print(nombre, "MEDIA", {k: round(v, 1) for k, v in med["puntos"].items()}, flush=True)
    guarda_json(res, o.salida)


if __name__ == "__main__":
    main()
