FROM ghcr.io/saladtechnologies/comfyui-api:comfy0.12.3-api1.17.1-torch2.8.0-cuda12.8-runtime
ADD https://github.com/SaladTechnologies/salad-cloud-job-queue-worker/releases/download/v0.7.0/salad-http-job-queue-worker_x86_64.tar.gz /tmp/worker.tar.gz
RUN tar xzf /tmp/worker.tar.gz -C /usr/local/bin \
 && chmod +x /usr/local/bin/salad-http-job-queue-worker \
 && rm /tmp/worker.tar.gz
COPY manifest.yaml /manifest.yaml
COPY --chmod=755 run.sh /run.sh
CMD ["/run.sh"]
