#!/usr/bin/env python3
"""Momo photoreal LoRA training server (Salad Job Queue worker backend).

Single POST endpoint (path from queue_connection, default /train) that
multiplexes commands via the JSON body's "cmd" field, per training-plan.md s.5:

  upload_dataset : receive the dataset zip in base64 chunks, verify sha256,
                   extract, and sort images into kohya subsets
                   (n* -> 20_canonical, g* -> 8_generated)
  start_train    : download the base model if needed, then launch
                   kohya sd-scripts sdxl_train_network.py in the background
  status         : training state, log tail, list of output files
  fetch_chunk    : return a byte range of an output file, base64 encoded
                   (queue responses are capped at 10MB, so the trained LoRA
                   is recovered in ~5MB raw chunks)

Privacy: the dataset and the trained LoRA are NEVER baked into the image.
They only ever exist in the container's ephemeral work dir.

Stdlib only, so the server runs on the bare runtime image.
"""

import base64
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

WORK = Path(os.environ.get("TRAIN_WORK_DIR", "/workspace/train"))
SD_SCRIPTS = Path(os.environ.get("SD_SCRIPTS_DIR", "/opt/sd-scripts"))
DATASET_CONFIG = Path(
    os.environ.get("TRAIN_DATASET_CONFIG", "/opt/train-server/dataset_config.toml")
)
MODEL_URL = os.environ.get(
    "BASE_MODEL_URL",
    "https://huggingface.co/SG161222/RealVisXL_V5.0/resolve/main/RealVisXL_V5.0_fp16.safetensors",
)
MODEL_PATH = WORK / "models" / "RealVisXL_V5.0_fp16.safetensors"
PORT = int(os.environ.get("PORT", "3000"))

CHUNKS_DIR = WORK / "chunks"
DATASET_DIR = WORK / "dataset"
OUTPUT_DIR = WORK / "output"
LOG_PATH = WORK / "train.log"
STATE_PATH = WORK / "state.json"

MAX_FETCH_RAW = 5 * 1024 * 1024  # raw bytes per fetch_chunk response
LOG_TAIL_CHARS = 6000


def ensure_dirs():
    for d in (CHUNKS_DIR, DATASET_DIR, OUTPUT_DIR, MODEL_PATH.parent):
        d.mkdir(parents=True, exist_ok=True)


def load_state():
    try:
        return json.loads(STATE_PATH.read_text())
    except Exception:
        return {"phase": "idle"}


def save_state(state):
    ensure_dirs()
    STATE_PATH.write_text(json.dumps(state, indent=1))


def sha256_file(p: Path):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def log_tail():
    try:
        data = LOG_PATH.read_bytes()[-20000:]
        return data.decode("utf-8", errors="replace")[-LOG_TAIL_CHARS:]
    except Exception:
        return ""


def list_outputs():
    out = []
    if OUTPUT_DIR.exists():
        for p in sorted(OUTPUT_DIR.iterdir()):
            if p.is_file():
                out.append({"name": p.name, "size": p.stat().st_size})
    return out


# ---------------------------------------------------------------- upload
def cmd_upload_dataset(body):
    index = int(body["index"])
    total = int(body["total"])
    expected_sha = body.get("sha256")
    data = base64.b64decode(body["data"])
    ensure_dirs()
    (CHUNKS_DIR / f"chunk-{index:03d}.bin").write_bytes(data)
    have = sorted(p.name for p in CHUNKS_DIR.glob("chunk-*.bin"))
    resp = {"ok": True, "received": index, "have": len(have), "total": total}
    if len(have) < total:
        resp["complete"] = False
        return resp

    zip_path = WORK / "dataset.zip"
    with open(zip_path, "wb") as out:
        for i in range(total):
            out.write((CHUNKS_DIR / f"chunk-{i:03d}.bin").read_bytes())
    digest = sha256_file(zip_path)
    resp["sha256"] = digest
    if expected_sha and digest != expected_sha:
        resp.update(ok=False, complete=False, error="sha256 mismatch")
        return resp

    # Extract flat, guarding against path traversal, then sort by prefix:
    # n* (canonical / official) -> 20_canonical, g* (generated) -> 8_generated
    canon = DATASET_DIR / "20_canonical"
    gen = DATASET_DIR / "8_generated"
    for d in (canon, gen):
        d.mkdir(parents=True, exist_ok=True)
    counts = {"canonical": 0, "generated": 0, "skipped": 0}
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            name = Path(info.filename).name
            if not name or info.is_dir():
                continue
            if name.startswith("n"):
                dest = canon / name
            elif name.startswith("g"):
                dest = gen / name
            else:
                counts["skipped"] += 1
                continue
            dest.write_bytes(zf.read(info.filename))
            if name.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                if name.startswith("n"):
                    counts["canonical"] += 1
                else:
                    counts["generated"] += 1
    resp.update(complete=True, counts=counts)
    return resp


# ---------------------------------------------------------------- train
def download_model():
    tmp = MODEL_PATH.with_suffix(".part")
    req = urllib.request.Request(MODEL_URL, headers={"User-Agent": "train-server"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            block = r.read(8 * 1024 * 1024)
            if not block:
                break
            f.write(block)
    tmp.rename(MODEL_PATH)


def cmd_start_train(body):
    state = load_state()
    if state.get("phase") in ("downloading_model", "training"):
        return {"ok": False, "error": f"already {state['phase']}", "state": state}
    n_canon = len(list((DATASET_DIR / "20_canonical").glob("*")))
    n_gen = len(list((DATASET_DIR / "8_generated").glob("*")))
    if n_canon == 0 or n_gen == 0:
        return {
            "ok": False,
            "error": "dataset not uploaded (upload_dataset first)",
            "files": {"canonical_dir": n_canon, "generated_dir": n_gen},
        }
    state = {"phase": "downloading_model", "started_at": time.time()}
    save_state(state)

    def run():
        try:
            if not MODEL_PATH.exists() or MODEL_PATH.stat().st_size < 6_000_000_000:
                download_model()
            st = load_state()
            st["phase"] = "training"
            st["model_size"] = MODEL_PATH.stat().st_size
            save_state(st)
            cmd = [
                "accelerate", "launch",
                "--num_cpu_threads_per_process", "4",
                str(SD_SCRIPTS / "sdxl_train_network.py"),
                f"--pretrained_model_name_or_path={MODEL_PATH}",
                f"--dataset_config={DATASET_CONFIG}",
                f"--output_dir={OUTPUT_DIR}",
                "--output_name=momo_photoreal",
                "--resolution=1024,1024",
                "--enable_bucket",
                "--min_bucket_reso=512",
                "--max_bucket_reso=1024",
                "--network_module=networks.lora",
                "--network_dim=32",
                "--network_alpha=16",
                "--network_train_unet_only",
                "--cache_text_encoder_outputs",
                "--cache_latents",
                "--cache_latents_to_disk",
                "--learning_rate=1e-4",
                "--optimizer_type=adamw8bit",
                "--lr_scheduler=cosine_with_restarts",
                "--lr_scheduler_num_cycles=2",
                "--max_train_epochs=10",
                "--train_batch_size=1",
                "--gradient_accumulation_steps=2",
                "--gradient_checkpointing",
                "--mixed_precision=bf16",
                "--save_precision=bf16",
                "--sdpa",
                "--shuffle_caption",
                "--keep_tokens=1",
                "--caption_dropout_rate=0.05",
                "--save_every_n_epochs=1",
                "--seed=42",
                "--max_data_loader_n_workers=2",
            ]
            with open(LOG_PATH, "wb") as log:
                proc = subprocess.run(
                    cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(SD_SCRIPTS)
                )
            st = load_state()
            st["phase"] = "done" if proc.returncode == 0 else "failed"
            st["returncode"] = proc.returncode
            st["finished_at"] = time.time()
            save_state(st)
        except Exception as e:  # model download or launch failure
            st = load_state()
            st["phase"] = "failed"
            st["error"] = f"{type(e).__name__}: {e}"
            st["finished_at"] = time.time()
            save_state(st)

    import threading

    threading.Thread(target=run, daemon=True).start()
    return {"ok": True, "phase": "downloading_model", "started_at": state["started_at"]}


# ---------------------------------------------------------------- status / fetch
def cmd_status(body):
    state = load_state()
    resp = {"ok": True, "state": state, "outputs": list_outputs()}
    if state.get("started_at"):
        resp["elapsed_sec"] = int(time.time() - state["started_at"])
    resp["log_tail"] = log_tail()
    return resp


def cmd_fetch_chunk(body):
    name = Path(str(body["name"])).name  # basename only, no traversal
    p = OUTPUT_DIR / name
    if not p.exists():
        return {"ok": False, "error": f"no such output: {name}", "outputs": list_outputs()}
    offset = int(body.get("offset", 0))
    length = min(int(body.get("length", MAX_FETCH_RAW)), MAX_FETCH_RAW)
    size = p.stat().st_size
    with open(p, "rb") as f:
        f.seek(offset)
        data = f.read(length)
    return {
        "ok": True,
        "name": name,
        "size": size,
        "offset": offset,
        "bytes": len(data),
        "eof": offset + len(data) >= size,
        "sha256": sha256_file(p),
        "data": base64.b64encode(data).decode(),
    }


COMMANDS = {
    "upload_dataset": cmd_upload_dataset,
    "start_train": cmd_start_train,
    "status": cmd_status,
    "fetch_chunk": cmd_fetch_chunk,
}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code, obj):
        payload = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path.startswith("/health"):
            self._send(200, {"ok": True})
        else:
            self._send(404, {"ok": False, "error": "not found"})

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n) or b"{}")
        except Exception as e:
            self._send(400, {"ok": False, "error": f"bad json: {e}"})
            return
        cmd = body.get("cmd")
        fn = COMMANDS.get(cmd)
        if fn is None:
            self._send(400, {"ok": False, "error": f"unknown cmd: {cmd}"})
            return
        try:
            self._send(200, fn(body))
        except Exception as e:
            self._send(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})


def main():
    ensure_dirs()
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    print(f"train-server listening on :{PORT}, work dir {WORK}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    sys.exit(main())
