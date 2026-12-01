#!/usr/bin/env bash
# Muestras de voz (MOTOR = moss | qwen): descifra el texto y la referencia, genera y sube el resultado cifrado a o-<etiqueta>-<motor>.
set -euo pipefail
W=/tmp/w; mkdir -p $W/out $W/rq; R=$GITHUB_WORKSPACE
dec() { openssl enc -d -aes-256-cbc -pbkdf2 -iter 200000 -pass env:K1 -in "$1"; }
git fetch -q --depth 1 origin "$RAMA" base
git show "origin/$RAMA:p.bin" > $W/p.bin; dec $W/p.bin | tar -xz -C $W
git show origin/base:v-hombre.bin > $W/rq.bin; dec $W/rq.bin | tar -xz -C $W/rq
command -v ffmpeg >/dev/null || (sudo apt-get update -qq && sudo apt-get install -y -qq ffmpeg >/dev/null)
python -m pip install -q --upgrade pip
if [ "$MOTOR" = moss ]; then
  git clone -q --shallow-since=2026-02-01 https://github.com/ggml-org/llama.cpp /tmp/llama
  (cd /tmp/llama && git checkout -q "$(git rev-list -n1 --before=2026-03-12 HEAD)" && cmake -B build -DBUILD_SHARED_LIBS=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=OFF >/dev/null && cmake --build build --config Release -j4 >/dev/null)
  git clone -q https://github.com/OpenMOSS/MOSS-TTS.git /tmp/moss
  cd /tmp/moss && git checkout -q "$(git rev-list -n1 --before=2026-11-30 HEAD)"
  python -m pip install -q -e ".[llama-cpp]" onnxruntime huggingface_hub
  bash moss_tts_delay/llama_cpp/build_bridge.sh /tmp/llama
  python -c "from huggingface_hub import snapshot_download as d; d('OpenMOSS-Team/MOSS-TTS-GGUF', local_dir='weights/MOSS-TTS-GGUF'); d('OpenMOSS-Team/MOSS-Audio-Tokenizer-ONNX', local_dir='weights/MOSS-Audio-Tokenizer-ONNX')"
  PYTHONPATH=/tmp/moss python $R/scripts/prueba_moss.py $W/texto.json $W/rq/ref.wav $W/out
else
  python -m pip install -q torch torchaudio --index-url https://download.pytorch.org/whl/cpu
  python -m pip install -q qwen-tts soundfile numpy
  python $R/scripts/prueba_qwen.py $W/texto.json $W/rq/ref.wav $W/rq/ref.txt $W/out
fi
cd $W/out && tar -czf $W/r.tgz *.wav
openssl enc -aes-256-cbc -pbkdf2 -iter 200000 -salt -pass env:K1 -in $W/r.tgz -out $W/out.bin
cd $R; O="o-${RAMA#m-}-$MOTOR"
B=$(git hash-object -w $W/out.bin); TR=$(printf '100644 blob %s\tout.bin\n' "$B" | git mktree)
C=$(git -c user.name=r -c user.email=r@r commit-tree "$TR" -m o); git push -q -f origin "$C:refs/heads/$O"
echo "ok $MOTOR"
