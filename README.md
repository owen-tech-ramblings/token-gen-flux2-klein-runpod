# Token Gen MiniMax H3 Image worker

The existing private image repository and container name remain stable.
This release serves MiniMax H3 Image through the native ComfyUI node.
The generator and text encoder run in BF16 with full FP32 VAE computation.
The API supplies six Euler/simple steps with CFG 1 and a 4096 × 4096 default.
The conditioning node receives the original UTF-8 prompt. The wrapper checks
its SHA-256 digest before generation. The pinned H3 tokenizer bypasses SD
embedding syntax and rejects token streams that cannot reproduce the entire
text exactly. No caption generator is installed.

The Dockerfile pins ComfyUI and verifies the archive. The bootstrap pins
three public Comfy-Org model files to revisions, byte sizes and SHA-256 hashes.
Cold workers fetch about 93 GB to ephemeral storage. Allow one BLACKWELL_96,
200 GB ephemeral space, zero minimum workers, one maximum and five idle seconds.
Publish with the manual publish.yml workflow. Pair the immutable digest with
the matching gateway model configuration. Roll back both together.

See https://huggingface.co/Comfy-Org/MiniMax-H3-Image and
https://huggingface.co/Comfy-Org/MiniMax-H3 for checkpoint details.

## Native output delivery


The worker requires an API-issued `image_transfer` capability. It sends the
original PNG in 8 MiB authenticated chunks to Token Gen, checks the completed
SHA-256 receipt, and returns only compact file descriptors to RunPod. No image
resizing or recompression is used for transport. Missing capabilities and failed
uploads fail explicitly. The pinned upstream ComfyUI handler still runs the
workflow; `native_handler.py` wraps its result delivery.

## Large reference images

Small requests keep the existing inline format. For larger edits the gateway
sends ordered input descriptors under `image_inputs` and the same short-lived
transfer capability. Before inference, the worker requests each original in
bounded chunks from the fixed gateway origin, supplies the actual job ID and
verifies the complete length and SHA-256. The upstream handler receives the
original bytes, including any alpha and mask. Failure stops before inference.
Roll the worker out before enabling this input format at the gateway.
