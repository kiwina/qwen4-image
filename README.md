# qwen4-image

Vast's llama.cpp image with the Qwen4-35B-A3B GGUF baked in: `ghcr.io/kiwina/qwen4-image:<quant>[-<base tag>]`.
On Vast the image pull happens while the instance is *loading* (storage billing only), so the GPU starts billing
with the model already on disk instead of during a 32–36 GB download.

| Tag | Model | For |
|---|---|---|
| `ud-iq4_xs` | `unsloth/Qwen4-35B-A3B-GGUF` UD-IQ4_XS (20.5 + 11.5 GB) | 24 GB cards |
| `ud-q4_k_xl` | UD-Q4_K_XL (24.7 + 11.5 GB) | 48 GB cards |

The image sets `LLAMA_MODEL_PATH=/models/<first shard>`; its patched `/opt/supervisor-scripts/llama.sh` then starts
`llama-server -m $LLAMA_MODEL_PATH $LLAMA_ARGS` (without it the script behaves as Vast's: `-hf $LLAMA_MODEL`).
Leave `LLAMA_MODEL` unset.

## How it is built (Actions -> "Build Qwen4 images")

No `docker build`: a 32 GB model would need ~100 GB on a runner (download, layer copy, compressed copy).
`ocistream.py` (standard library only) instead:

1. **files** job, one runner per GGUF file in parallel: streams the file from Hugging Face into one gzip'd tar layer
   on ghcr (single streamed PATCH, like `docker push`; ghcr caps upload chunks at 4 MiB), checks its sha256 against
   Hugging Face's while streaming, and tags it `file-<sha16>`. Already there = skipped. The second shard is the same
   file in both quants, so it is stored and pulled once.
2. **images** job: writes the image manifest = the base's layers (copied registry-to-registry once, ~3 GB) + the
   file layers + a tiny layer with the patched `llama.sh`. Seconds; nothing is downloaded or recompressed.
   A new Vast base = re-run with `base` changed; only this step does work.

Locally: `REGISTRY_USER=you REGISTRY_TOKEN=$(gh auth token) python3 ocistream.py --help`.
