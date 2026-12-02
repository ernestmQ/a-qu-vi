#!/usr/bin/env bash
# Muestras de voz (MOTOR = moss | qwen | higgs | voxcpm): descifra el texto y la referencia, genera y sube el resultado cifrado a o-<etiqueta>-<motor>.
set -euo pipefail
W=/tmp/w; mkdir -p $W/out $W/rq; R=$GITHUB_WORKSPACE
dec() { openssl enc -d -aes-256-cbc -pbkdf2 -iter 200000 -pass env:K1 -in "$1"; }
git fetch -q --depth 1 origin "$RAMA" base
git show "origin/$RAMA:p.bin" > $W/p.bin; dec $W/p.bin | tar -xz -C $W
git show origin/base:v-hombre.bin > $W/rq.bin; dec $W/rq.bin | tar -xz -C $W/rq
command -v ffmpeg >/dev/null || (sudo apt-get update -qq && sudo apt-get install -y -qq ffmpeg >/dev/null)
python -m pip install -q --upgrade pip
if [ -f $W/motores.txt ] && ! grep -qw "$MOTOR" $W/motores.txt; then echo "omito $MOTOR"; exit 0; fi
if [ "$MOTOR" = moss ]; then
  sudo rm -rf /usr/share/dotnet /usr/local/lib/android /opt/ghc /opt/hostedtoolcache/CodeQL || true; df -h / | tail -1
  git clone -q --recurse-submodules --shallow-submodules --depth 1 https://github.com/pwilkin/openmoss /tmp/om
  (cd /tmp/om && cmake -B build -DCMAKE_BUILD_TYPE=Release >/dev/null && cmake --build build -j4 --target moss-tts-cli >/dev/null)
  python -m pip install -q huggingface_hub numpy soundfile
  python -c "from huggingface_hub import snapshot_download as d; d('ilintar/moss-tts-gguf', local_dir='/tmp/mw', allow_patterns=['moss-tts-1.5-q8_0*'])"
  ls -la /tmp/mw; MOD=$(ls /tmp/mw/moss-tts-1.5-q8_0*.gguf | grep -v extras | head -1)
  ffmpeg -loglevel error -y -i $W/rq/ref.wav -ar 24000 -ac 1 $W/ref24.wav
  python $R/scripts/prueba_moss.py $W/texto.json $W/ref24.wav $W/out /tmp/om/build/moss-tts-cli "$MOD"
elif [ "$MOTOR" = parrafos ]; then   # voz «mia» por párrafos (producción), solo audio
  mkdir -p $W/rm; git show origin/base:v-mia.bin > $W/rm.bin; dec $W/rm.bin | tar -xz -C $W/rm
  python -m pip install -q torch torchaudio --index-url https://download.pytorch.org/whl/cpu
  python -m pip install -q qwen-tts soundfile numpy faster-whisper
  python $R/scripts/voz_parrafos.py $W/texto.json $W/vp $W/rm/ref.wav $W/rm/ref.txt
  cp $W/vp/crudo.wav $W/out/parrafos.wav; cp $W/vp/manifest.json $W/out/parrafos.txt
elif [ "$MOTOR" = miavox ]; then   # voz de producción (VoxCPM2 Ultimate, referencia fija): dos pasadas para comprobar que suena igual
  mkdir -p $W/rm; git show origin/base:v-mia-vox.bin > $W/rm.bin; dec $W/rm.bin | tar -xz -C $W/rm
  python -m pip install -q torch torchaudio --index-url https://download.pytorch.org/whl/cpu
  python -m pip install -q voxcpm soundfile numpy faster-whisper
  for k in 1 2; do python $R/scripts/estilo/narrar.py --motor voxcpm --ref-wav $W/rm/ref.wav --ref-txt $W/rm/ref.txt --guion $W/texto.json --salida $W/vx$k --nombre pasada$k
    cp $W/vx$k/pasada$k.wav $W/out/; cp $W/vx$k/manifest.json $W/out/pasada$k.txt; done
  python -c "
import soundfile as sf,numpy as np
a,_=sf.read('$W/out/pasada1.wav');b,_=sf.read('$W/out/pasada2.wav');n=min(len(a),len(b))
print('duraciones',len(a)/24000,len(b)/24000,'idénticas' if len(a)==len(b) and np.allclose(a,b,atol=1e-4) else 'distintas', 'dif max',float(np.abs(a[:n]-b[:n]).max()))" | tee $W/out/consistencia.txt
elif [ "$MOTOR" = qwenref ]; then
  python -m pip install -q torch torchaudio --index-url https://download.pytorch.org/whl/cpu
  python -m pip install -q qwen-tts soundfile numpy faster-whisper
  python $R/scripts/prueba_refs.py qwen $W/texto.json $W/refs $W/out
elif [ "$MOTOR" = higgsref ]; then
  sudo rm -rf /usr/share/dotnet /usr/local/lib/android /opt/ghc /opt/hostedtoolcache/CodeQL || true
  python -m pip install -q torch torchaudio --index-url https://download.pytorch.org/whl/cpu
  python -m pip install -q "transformers>=5.5" accelerate soundfile numpy faster-whisper
  python $R/scripts/prueba_refs.py higgs $W/texto.json $W/refs $W/out
elif [ "$MOTOR" = higgs ]; then
  sudo rm -rf /usr/share/dotnet /usr/local/lib/android /opt/ghc /opt/hostedtoolcache/CodeQL || true; df -h / | tail -1
  python -m pip install -q torch torchaudio --index-url https://download.pytorch.org/whl/cpu
  python -m pip install -q "transformers>=5.5" accelerate soundfile numpy
  python $R/scripts/prueba_higgs.py $W/texto.json $W/rq/ref.wav $W/rq/ref.txt $W/out
elif [ "$MOTOR" = voxcpm ]; then
  sudo rm -rf /usr/share/dotnet /usr/local/lib/android /opt/ghc /opt/hostedtoolcache/CodeQL || true; df -h / | tail -1
  python -m pip install -q torch torchaudio --index-url https://download.pytorch.org/whl/cpu
  python -m pip install -q voxcpm soundfile numpy
  python $R/scripts/prueba_voxcpm.py $W/texto.json $W/rq/ref.wav $W/rq/ref.txt $W/out
else
  python -m pip install -q torch torchaudio --index-url https://download.pytorch.org/whl/cpu
  python -m pip install -q qwen-tts soundfile numpy
  python $R/scripts/prueba_qwen.py $W/texto.json $W/rq/ref.wav $W/rq/ref.txt $W/out
fi
ls -la $W/out; cd $W/out && tar -czf $W/r.tgz *.wav $(ls *.txt 2>/dev/null)
openssl enc -aes-256-cbc -pbkdf2 -iter 200000 -salt -pass env:K1 -in $W/r.tgz -out $W/out.bin
cd $R; O="o-${RAMA#m-}-$MOTOR"
B=$(git hash-object -w $W/out.bin); TR=$(printf '100644 blob %s\tout.bin\n' "$B" | git mktree)
C=$(git -c user.name=r -c user.email=r@r commit-tree "$TR" -m o); git push -q -f origin "$C:refs/heads/$O"
echo "ok $MOTOR"
