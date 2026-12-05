#!/bin/bash
/usr/local/bin/salad-http-job-queue-worker &
BIN=$(find / -maxdepth 4 -name comfyui-api -type f 2>/dev/null | head -1)
echo "comfyui-api binary: $BIN"
cd "$(dirname "$BIN")"
./comfyui-api &
wait -n
exit $?
