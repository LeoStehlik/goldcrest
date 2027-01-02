# Add image input to Goldcrest v2027.1.1

Qwen4-35B-A3B can answer questions about still images on AMD Strix Halo. The optional [vision download](https://github.com/LeoStehlik/goldcrest/releases/download/v2027.1.1/goldcrest-v2027.1.1-gfx1151-qwen4-vision.tar.gz) supplies the Radeon and CPU image readers, a launcher and a two-picture check. Use your existing model, ROCm runtime and Python environment. You need one extra model file, `mmproj-BF16.gguf` (903 MB).

Start with a working [Goldcrest v2027.1.1 Qwen4 installation](https://github.com/LeoStehlik/goldcrest/blob/v2027.1.1/docs/QWEN4_SUSTAIN.md#install-on-linux-x86-64) on Linux x86-64 with `gfx1151`. The add-on works with default MTP and optional DFlash2. The published decode figures cover text prompts only.

## 1. Install the readers

In Bash, enter the extracted folder containing `BUILD.json` and `start.py`. The archive extracts into `vision/`. Leave the original files in place. It has its own [checksum file](https://github.com/LeoStehlik/goldcrest/releases/download/v2027.1.1/goldcrest-v2027.1.1-gfx1151-qwen4-vision.tar.gz.sha256).

```bash
(
  set -e
  sha256sum --strict --quiet -c SHA256SUMS
  test ! -e vision || { echo "A vision folder already exists. Check it before installing."; exit 1; }
  url=https://github.com/LeoStehlik/goldcrest/releases/download/v2027.1.1
  file=goldcrest-v2027.1.1-gfx1151-qwen4-vision.tar.gz
  curl -fL --retry 3 -o "$file" "$url/$file"
  curl -fL --retry 3 -o "$file.sha256" "$url/$file.sha256"
  sha256sum --strict -c "$file.sha256"
  tar --keep-old-files -xzf "$file"
  cd vision
  sha256sum --strict -c SHA256SUMS
)
```

## 2. Get the image projector

Set `D` to your Qwen4 model directory. Reuse an existing file if the checksum matches. The [BF16 projector](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad) comes from the same revision as the Q8_0 backbone. Keep the separate BF16 per-layer embeddings too.

```bash
D="$HOME/models/st-qwen4"
(
  set -e
  cd "$D"
  sha=db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e
  if [ -f mmproj-BF16.gguf ]; then
    echo "$sha  mmproj-BF16.gguf" | sha256sum --strict -c -
  else
    rev=3260a77d6f04ad2a5b227b1915b6a1d148140fad
    curl -fL --retry 3 -o mmproj-BF16.gguf.part \
      "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/$rev/mmproj-BF16.gguf"
    echo "$sha  mmproj-BF16.gguf.part" | sha256sum --strict -c -
    mv -n mmproj-BF16.gguf.part mmproj-BF16.gguf
  fi
)
```

## 3. Enable vision

Use `python vision/start.py` with `--mmproj` and your usual server arguments. For the standard directory layout, the full command is below. Use the directory containing your ROCm libraries and tuning data for `RUNTIME`. The [runtime guide](https://github.com/LeoStehlik/goldcrest/blob/v2027.1.1/docs/SKEPTIKAL_TECHIE.md#runtime) calls it `halo`.

```bash
source .venv/bin/activate
RUNTIME="${RUNTIME:-$PWD/halo}"
args=(--runtime "$RUNTIME" --pack "$D/pack" --native "$D/trunk40.gguf"
      --ple "$D/engram/Qwen4-35B-A3B-engram-BF16.gguf_file" --mtp "$D/mtp")
draft=()
# To keep DFlash2, uncomment this line and point it at your existing pack.
# draft=(--dflash2 "$D/qwen4-35b-a3b-dflash2.q4_0-selq4.pack")
vision=(--mmproj "$D/mmproj-BF16.gguf")
python vision/start.py --check "${args[@]}" "${draft[@]}" "${vision[@]}"
```

Look for `strata-vision-hip` in the reader line and one `--vision` in the worker command. This checks the files and reader versions without loading the model. To encode images on the CPU, append `--cpu` to `vision` with `vision+=(--cpu)` and repeat the check. Text still runs on the Radeon. If the GPU reader fails during initialisation, the server can fall back to the CPU reader. The image token budget is 1,024.

**Stop any previous worker before starting another.** Keep your existing API key private. These commands start a local server in the background so you can run the check in the same shell.

```bash
export STRATA_API_KEY="${STRATA_API_KEY:-$(python -c 'import secrets; print(secrets.token_hex(32))')}"
python vision/start.py "${args[@]}" "${draft[@]}" "${vision[@]}" &
server_pid=$!
```

## 4. Check two pictures

Wait for the server to finish loading, then run this in the same shell. If you changed the port, pass the same `--port NUMBER` here.

```bash
python vision/check.py
```

The check looks for `image` in the model's input types at `/v1/models`. It sends two local PNGs to `/v1/chat/completions` with identical questions and the colours reversed. Expect both lines.

```text
OK: blue on the left, red on the right
OK: red on the left, blue on the right
```

Use an OpenAI-compatible client at `http://127.0.0.1:8083/v1` with model `qwen4-35b-a3b-q8_0`. The [example request](https://github.com/LeoStehlik/goldcrest/blob/main/tools/tiercel/vision/check.py) sends an `image_url` content part with a base64 data URL and a `text` part. A text-only model listing usually means the original launcher is still serving. A 401 means the check needs the server's API key.

## Return to text only

In the same shell, stop the server you started above, wait for it to exit, then use your original command. The original launcher ignores the add-on. You can move the `vision/` folder out of the installation after shutdown.

```bash
kill -TERM "$server_pid"
wait "$server_pid"
python start.py "${args[@]}" "${draft[@]}"
```

## Build the add-on from source

This optional step is for maintainers. Use a full Goldcrest Git clone, a C++17 compiler, CMake, Ninja and the ROCm SDK with hipBLAS. Set `ROCM_PATH` to the SDK root. The [packager](https://github.com/LeoStehlik/goldcrest/blob/main/tools/tiercel/package-vision.sh) builds the two readers from the v2027.1.1 source and uses the launcher, check and guide from your checkout. The package excludes the model weights and ROCm libraries.

```bash
bash tools/tiercel/package-vision.sh dist-vision
```
