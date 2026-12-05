#!/usr/bin/env bash
# Revisión automática de un vídeo corto (comprueba_video.py de academia-video) con el paquete cifrado de la rama q-* (r-* es de r.yml).
# El paquete trae src/, los scripts, los guiones y revision.json con los argumentos. Nada sale en claro:
# toda la salida va a /tmp/o y se sube cifrada a la rama o-<etiqueta>-0. Variables: RAMA, K1.
set -euo pipefail
dec() { openssl enc -d -aes-256-cbc -pbkdf2 -iter 200000 -pass env:K1 -in "$1"; }
A="$GITHUB_WORKSPACE/av"; O=/tmp/o; mkdir -p "$A" "$O"
git fetch -q --depth 1 origin "$RAMA"
git show "origin/$RAMA:p.bin" > /tmp/p.bin
dec /tmp/p.bin | tar -xz -C "$A"
cd "$A"
python -c "import json,sys;json.dump(json.load(open('revision.json'))['args'],open('/tmp/args.json','w'))"
export CHROME=remotion   # el mismo navegador con el que se renderiza el vídeo final (npx remotion render)
set +e
python - > "$O/informe.txt" 2>&1 <<'PY'
import json, subprocess, sys
a = json.load(open("/tmp/args.json"))
r = subprocess.run([sys.executable, "scripts/comprueba_video.py", *a, "--informe", "/tmp/o/informe.json"])
open("/tmp/o/codigo.txt", "w").write(str(r.returncode))
PY
set -e
echo "revisión terminada"
bash "$GITHUB_WORKSPACE/scripts/sube.sh" "$O" "o-${RAMA#q-}-0"
