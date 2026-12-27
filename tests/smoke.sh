#!/usr/bin/env bash
set -euo pipefail

work=$(mktemp -d)
export OPENAI_BASE_URL=http://127.0.0.1:8080/v1
export OPENAI_API_KEY=local-test-key
container=$(docker run --rm -d --read-only --tmpfs /tmp:rw,noexec,nosuid,size=64m \
  -p 127.0.0.1:8080:8080 -e API_KEY="$OPENAI_API_KEY" "$1")
trap 'docker logs "$container"; docker stop "$container" >/dev/null; rm -rf "$work"' EXIT
curl -fsS --retry 20 --retry-delay 1 --retry-all-errors http://127.0.0.1:8080/health

# Public speech sample from whisper.cpp, pinned independently of the model.
curl -fsSL --retry 3 -o "$work/jfk.wav" \
  https://raw.githubusercontent.com/ggml-org/whisper.cpp/c331e9ca30b539cb5104150cabd654b6d6cd011c/samples/jfk.wav
echo "59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e  $work/jfk.wav" | sha256sum -c -

python3 -m venv "$work/venv"
"$work/venv/bin/pip" install --quiet openai==3.76.1
"$work/venv/bin/python" tests/openai_client.py "$work/jfk.wav"

cp tests/clients.mjs "$work/"
npm install --prefix "$work" --no-save --no-package-lock --ignore-scripts --no-audit --no-fund \
  ai@7.1.21 @ai-sdk/openai@4.0.145 openai@7.82.1
node "$work/clients.mjs" "$work/jfk.wav"
