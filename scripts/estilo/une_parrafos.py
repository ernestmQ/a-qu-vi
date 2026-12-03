"""Une los párrafos generados en paralelo (narrar.py --solo pNN en máquinas distintas) en una sola pista y un solo manifiesto,
con el mismo montaje que hace narrar.py al generarlos seguidos: 0,3 s de entrada y PAUSA_P entre párrafos.
Uso: une_parrafos.py <carpeta con p01/, p02/…> <salida.wav> <salida.json>"""
import json, os, sys, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from comun import SR, leer, escribir
PAUSA_P = float(os.environ.get("AQ_PAUSA_P", "0.95"))
raiz, wav, man = sys.argv[1:4]
pista, segs, tomas, t = [np.zeros(int(0.3 * SR), np.float32)], [], [], 0.3
for d in sorted(glob.glob(os.path.join(raiz, "p*"))):
    m = json.load(open(os.path.join(d, "manifest.json"))); pid = os.path.basename(d)
    a = leer(os.path.join(d, "parrafos", pid + ".wav")); dur = len(a) / SR
    for s in m["segments"]:   # en el manifiesto suelto el párrafo empieza en 0,3
        k = t - 0.3
        segs.append({**s, "start": round(s["start"] + k, 3), "end": round(s["end"] + k, 3), "palabras": [[w[0], round(w[1] + k, 3), round(w[2] + k, 3)] for w in s.get("palabras", [])]})
    tomas += m.get("tomas", []); pista += [a, np.zeros(int(PAUSA_P * SR), np.float32)]; t += dur + PAUSA_P
escribir(wav, np.concatenate(pista))
json.dump({"provider": "estilo-voxcpm", "referencia": ["fija"], "duration": round(segs[-1]["end"], 3), "segments": segs, "tomas": tomas, "paralelo": True}, open(man, "w"), ensure_ascii=False, indent=1)
print("unidos", len(tomas), "párrafos,", round(t, 1), "s")
