#!/usr/bin/env bash
# Vuelve a evaluar todas las salidas o-<etiqueta>-* de una prueba de estilo con el evaluador actual.
set -euo pipefail
W=/tmp/w; mkdir -p $W/g; R=$GITHUB_WORKSPACE; E=$R/scripts/estilo
dec() { openssl enc -d -aes-256-cbc -pbkdf2 -iter 200000 -pass env:K1 -in "$1"; }
git fetch -q --depth 1 origin "$RAMA"; git show "origin/$RAMA:p.bin" > $W/p.bin; dec $W/p.bin | tar -xz -C $W
command -v ffmpeg >/dev/null || (sudo apt-get update -qq && sudo apt-get install -y -qq ffmpeg >/dev/null)
python -m pip install -q --upgrade pip
python -m pip install -q torch torchaudio --index-url https://download.pytorch.org/whl/cpu
python -m pip install -q faster-whisper librosa soundfile speechbrain numpy
ET=$(python3 -c "import json;print(json.load(open('$W/plan.json'))['etiqueta'])")
python $E/perfil.py $W/perfil $W/grabacion.flac --texto $W/texto.txt --nombre mia
for b in $(git ls-remote --heads origin "o-$ET-*" | sed 's#.*refs/heads/##'); do
  git fetch -q --depth 1 origin "$b"; mkdir -p $W/x; git show FETCH_HEAD:out.bin > $W/x.bin; dec $W/x.bin | tar -xz -C $W/x
done
G=$(ls -d $W/x/*/ | grep -v perfil); echo "evalúo: $G"
python $E/evalua.py --perfil $W/perfil --gen $G --salida $W/g/resultados.json
cd $W/g && tar -czf $W/r.tgz . && openssl enc -aes-256-cbc -pbkdf2 -iter 200000 -salt -pass env:K1 -in $W/r.tgz -out $W/out.bin
cd $R; B=$(git hash-object -w $W/out.bin); TR=$(printf '100644 blob %s\tout.bin\n' "$B" | git mktree)
C=$(git -c user.name=r -c user.email=r@r commit-tree "$TR" -m o); git push -q -f origin "$C:refs/heads/o-${RAMA}"
echo ok
