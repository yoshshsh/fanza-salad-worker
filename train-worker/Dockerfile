# Training worker image for the Momo photoreal LoRA (kohya sd-scripts).
# Published as ghcr.io/yoshshsh/fanza-salad-worker:train
# (the generation image keeps the :latest tag; this Dockerfile never touches it).
#
# PRIVACY: no dataset images and no trained LoRA are baked into this image.
# The dataset is uploaded at runtime via queue jobs (upload_dataset) and the
# trained LoRA is recovered via queue jobs (fetch_chunk). See
# salad/lora/training-plan.md and salad/train-worker/train_server.py.
FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

# libgl/libglib for opencv (pulled in by sd-scripts requirements); curl for the model bake below
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 curl \
 && rm -rf /var/lib/apt/lists/*

# --- Salad HTTP job queue worker (same pinned release as the generation image) ---
ADD https://github.com/SaladTechnologies/salad-cloud-job-queue-worker/releases/download/v0.7.0/salad-http-job-queue-worker_x86_64.tar.gz /tmp/worker.tar.gz
RUN tar xzf /tmp/worker.tar.gz -C /usr/local/bin \
 && chmod +x /usr/local/bin/salad-http-job-queue-worker \
 && rm /tmp/worker.tar.gz

# --- kohya sd-scripts, pinned to v0.9.1 (commit 8f4ee8fc) ---
ADD https://github.com/kohya-ss/sd-scripts/archive/8f4ee8fc343b047965cd8976fca65c3a35b7593a.tar.gz /tmp/sd-scripts.tar.gz
RUN mkdir -p /opt/sd-scripts \
 && tar xzf /tmp/sd-scripts.tar.gz -C /opt/sd-scripts --strip-components=1 \
 && rm /tmp/sd-scripts.tar.gz
WORKDIR /opt/sd-scripts
# torch is provided by the base image (2.4.1+cu121); requirements.txt also
# installs the sd-scripts library itself via its trailing "-e ." line.
#
# numpy is pinned to 1.26.4 IN THE SAME pip resolution on purpose:
# opencv-python==4.8.1.78 (pinned by sd-scripts requirements) is compiled
# against the NumPy 1.x ABI. Nothing in requirements caps numpy from above,
# so an unpinned install pulls NumPy 2.x, and `import cv2` then dies with
# "_ARRAY_API not found" / "numpy.core.multiarray failed to import", which
# kills sdxl_train_network.py at import time. (albumentations is commented
# out in v0.9.1 requirements, so it is not a factor.) The smoke test below
# fails the build loudly if this ever regresses.
RUN pip install --no-cache-dir -r requirements.txt "numpy==1.26.4"
RUN python -c "import numpy, cv2; assert numpy.__version__ == '1.26.4', numpy.__version__; print('smoke ok: cv2', cv2.__version__, '/ numpy', numpy.__version__)"

# --- base model baked in (2026-12-15) ---
# Session-time HuggingFace downloads proved unreliable: on 2026-12-15 one
# Salad node stalled 56 minutes on this 6.9 GB file and the retrain session
# died before training started. Bake RealVisXL into the image instead;
# train_server.py skips its download when the file already exists at
# /workspace/train/models with size >= 6 GB. (The model is a public
# checkpoint, not user data, so the privacy rule above is unaffected.)
RUN mkdir -p /workspace/train/models \
 && curl -fL --retry 3 --retry-delay 5 \
      -o /workspace/train/models/RealVisXL_V5.0_fp16.safetensors \
      "https://huggingface.co/SG161222/RealVisXL_V5.0/resolve/main/RealVisXL_V5.0_fp16.safetensors" \
 && python3 -c "import os; s = os.path.getsize('/workspace/train/models/RealVisXL_V5.0_fp16.safetensors'); assert s > 6_900_000_000, s; print('model baked:', s)"

# --- training command server (cmd-multiplexed single endpoint) ---
COPY train_server.py dataset_config.toml /opt/train-server/
COPY --chmod=755 run.sh /run.sh
ENV PYTHONUNBUFFERED=1
CMD ["/run.sh"]
