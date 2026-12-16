# syntax=docker/dockerfile:1.7
FROM runpod/worker-comfyui:5.8.6-base-cuda12.8.1

ARG SOURCE_REPOSITORY=https://github.com/owen-tech-ramblings/token-gen-flux2-klein-runpod
LABEL org.opencontainers.image.source="${SOURCE_REPOSITORY}"
LABEL org.opencontainers.image.description="Full-precision MiniMax H3 Image worker for Token-Gen"
LABEL org.opencontainers.image.licenses="AGPL-3.0-only"

ENV HF_HUB_DISABLE_TELEMETRY=1
ENV MODEL_ROOT=/comfyui/models
ENV COMFY_MODEL_ROOT=/comfyui/models

# Preserve the RunPod handler/start contract and install the immutable ComfyUI
# release that implements native MiniMax H3 Image conditioning.
RUN python -c "import urllib.request; urllib.request.urlretrieve('https://codeload.github.com/Comfy-Org/ComfyUI/tar.gz/de699d5f3fe0152b516a6542982941bd95267da8', '/tmp/comfy.tar.gz')" \
    && echo 'bb30a1b6e1292aede93422e36b2a59a05d412c361e965472bac1f9528c94c9f0  /tmp/comfy.tar.gz' | sha256sum -c - \
    && tar -xzf /tmp/comfy.tar.gz --strip-components=1 -C /comfyui \
    && rm /tmp/comfy.tar.gz \
    && pip install --no-cache-dir torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128 \
    && pip install --no-cache-dir -r /comfyui/requirements.txt

COPY configure_literal.py token_gen_literal.py /
RUN python /configure_literal.py
COPY download_models.py /download_models.py
COPY configure_native_precision.py /configure_native_precision.py
COPY start_worker.py /start_worker.py
COPY image_delivery.py native_handler.py verify_h3.py /
RUN python /configure_native_precision.py
CMD ["python", "/start_worker.py"]
