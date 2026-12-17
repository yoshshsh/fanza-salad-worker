FROM ghcr.io/saladtechnologies/comfyui-api:comfy0.12.3-api1.17.1-torch2.8.0-cuda12.8-runtime
ADD https://github.com/SaladTechnologies/salad-cloud-job-queue-worker/releases/download/v0.7.0/salad-http-job-queue-worker_x86_64.tar.gz /tmp/worker.tar.gz
RUN tar xzf /tmp/worker.tar.gz -C /usr/local/bin \
 && chmod +x /usr/local/bin/salad-http-job-queue-worker \
 && rm /tmp/worker.tar.gz
# --- IPAdapter plus custom node (pinned commit a0f451a) ---
ADD https://github.com/cubiq/ComfyUI_IPAdapter_plus/archive/a0f451a5113cf9becb0847b92884cb10cbdec0ef.tar.gz /tmp/ipadapter.tar.gz
RUN mkdir -p /opt/ComfyUI/custom_nodes/ComfyUI_IPAdapter_plus \
 && tar xzf /tmp/ipadapter.tar.gz -C /opt/ComfyUI/custom_nodes/ComfyUI_IPAdapter_plus --strip-components=1 \
 && rm /tmp/ipadapter.tar.gz
# --- IPAdapter models (baked in) ---
# ip-adapter-plus-face_sdxl_vit-h (stored under the name the IPAdapterModelLoader expects)
ADD https://huggingface.co/h94/IP-Adapter/resolve/main/sdxl_models/ip-adapter-plus-face_sdxl_vit-h.safetensors /opt/ComfyUI/models/ipadapter/ipadapter-plus-face_sdxl_vit-h.safetensors
# CLIP Vision ViT-H encoder (h94 image_encoder, renamed to the conventional file name)
ADD https://huggingface.co/h94/IP-Adapter/resolve/main/models/image_encoder/model.safetensors /opt/ComfyUI/models/clip_vision/CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors
# --- Slider LoRA (baked in) ---
# Topplok2 "Breast Size Slider - SDXL" v1.0 (Civitai model 481119, LECO concept slider, rank4/alpha1.0/noxattn)
# HF mirror boopyfloopy/breast-size-xl: breast-slider-xl.safetensors is the same blob as the Civitai file
# "Breast Slider - SDXL_alpha1.0_rank4_noxattn_last.safetensors" (SHA256 87fa81fad3... verified identical)
ADD https://huggingface.co/boopyfloopy/breast-size-xl/resolve/main/breast-slider-xl.safetensors /opt/ComfyUI/models/loras/breast-slider-sdxl.safetensors
# --- ControlNet OpenPose SDXL (baked in, 2026-12-16) ---
# xinsir/controlnet-openpose-sdxl-1.0: diffusion_pytorch_model.safetensors (fp16)
ADD https://huggingface.co/xinsir/controlnet-openpose-sdxl-1.0/resolve/main/diffusion_pytorch_model.safetensors /opt/ComfyUI/models/controlnet/controlnet-openpose-sdxl.safetensors
COPY --chmod=755 run.sh /run.sh
CMD ["/run.sh"]
