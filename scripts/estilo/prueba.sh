#!/usr/bin/env bash
# Prueba de estilo: perfil de la grabación → narración con MOTOR usando la referencia del PLIEGUE → evaluación frente a lo real.
set -euo pipefail
W=/tmp/w; mkdir -p $W/out; R=$GITHUB_WORKSPACE; E=$R/scripts/estilo
dec() { openssl enc -d -aes-256-cbc -pbkdf2 -iter 200000 -pass env:K1 -in "$1"; }
git fetch -q --depth 1 origin "$RAMA"; git show "origin/$RAMA:p.bin" > $W/p.bin; dec $W/p.bin | tar -xz -C $W
command -v ffmpeg >/dev/null || (sudo apt-get update -qq && sudo apt-get install -y -qq ffmpeg >/dev/null)
sudo rm -rf /usr/share/dotnet /usr/local/lib/android /opt/ghc /opt/hostedtoolcache/CodeQL || true
REF=$(python3 -c "import json;print(json.load(open('$W/plan.json'))['pliegues']['$PLIEGUE'])")
# entorno de análisis (perfil y evaluación), aislado del motor
python -m venv /tmp/ev; /tmp/ev/bin/pip install -q --upgrade pip
/tmp/ev/bin/pip install -q torch torchaudio --index-url https://download.pytorch.org/whl/cpu
/tmp/ev/bin/pip install -q faster-whisper librosa soundfile speechbrain numpy
/tmp/ev/bin/python $E/perfil.py $W/perfil $W/grabacion.flac --texto $W/texto.txt --nombre mia
SOLO=$(python3 -c "
import json;P=json.load(open('$W/perfil/perfil.json'));ids=[c['id'] for c in P['clips']];r='$REF'
a,b=r.split('-');ref=ids[ids.index(a):ids.index(b)+1];print(','.join(i for i in ids if i not in ref))")
echo "referencia $REF; genera $SOLO"
python -m pip install -q --upgrade pip
case "$MOTOR" in
  qwen)   python -m pip install -q torch torchaudio --index-url https://download.pytorch.org/whl/cpu
          python -m pip install -q qwen-tts soundfile numpy faster-whisper ;;
  voxcpm) python -m pip install -q torch torchaudio --index-url https://download.pytorch.org/whl/cpu
          python -m pip install -q voxcpm soundfile numpy faster-whisper ;;
  indextts) git clone -q --depth 1 https://github.com/index-tts/index-tts /tmp/index-tts
          python -m pip install -q "torch==2.8.*" "torchaudio==2.8.*" --index-url https://download.pytorch.org/whl/cpu
          (cd /tmp/index-tts && python -m pip install -q -e .) ; python -m pip install -q faster-whisper "huggingface_hub[cli]"
          (cd /tmp/index-tts && hf download IndexTeam/IndexTTS-2.5 --local-dir=checkpoints >/dev/null) ;;
esac
df -h / | tail -1
python $E/narrar.py --motor $MOTOR --perfil $W/perfil --guion $W/texto.txt --salida $W/out/$MOTOR-$PLIEGUE --ref $REF --solo "$SOLO" --nombre $MOTOR-$PLIEGUE
/tmp/ev/bin/python $E/evalua.py --perfil $W/perfil --gen $W/out/$MOTOR-$PLIEGUE --salida $W/out/resultados-$MOTOR-$PLIEGUE.json
cp $W/perfil/perfil.json $W/out/
cd $W/out && tar -czf $W/r.tgz .
openssl enc -aes-256-cbc -pbkdf2 -iter 200000 -salt -pass env:K1 -in $W/r.tgz -out $W/out.bin
cd $R; O="o-${RAMA#e-}-$MOTOR-$PLIEGUE"
B=$(git hash-object -w $W/out.bin); TR=$(printf '100644 blob %s\tout.bin\n' "$B" | git mktree)
C=$(git -c user.name=r -c user.email=r@r commit-tree "$TR" -m o); git push -q -f origin "$C:refs/heads/$O"
echo "ok $MOTOR $PLIEGUE"
