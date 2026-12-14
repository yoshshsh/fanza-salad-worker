# Training worker image for the Momo photoreal LoRA (kohya sd-scripts).
# Published as ghcr.io/yoshshsh/fanza-salad-worker:train
# (the generation image keeps the :latest tag; this Dockerfile never touches it).
#
# PRIVACY: no dataset images and no trained LoRA are baked into this image.
# The dataset is uploaded at runtime via queue jobs (upload_dataset) and the
# trained LoRA is recovered via queue jobs (fetch_chunk). See
# salad/lora/training-plan.md and salad/train-worker/train_server.py.
FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

# libgl/libglib for opencv (pulled in by sd-scripts requirements)
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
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
RUN pip install --no-cache-dir -r requirements.txt

# --- training command server (cmd-multiplexed single endpoint) ---
COPY train_server.py dataset_config.toml /opt/train-server/
COPY --chmod=755 run.sh /run.sh
ENV PYTHONUNBUFFERED=1
CMD ["/run.sh"]
