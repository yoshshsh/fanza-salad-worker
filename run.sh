#!/bin/bash
BIN=$(find / -maxdepth 4 -name comfyui-api -type f 2>/dev/null | head -1)
echo "comfyui-api binary: $BIN"
cd "$(dirname "$BIN")" || exit 1
./comfyui-api &
API_PID=$!
echo "waiting for api to listen on :3000 ..."
READY=0
for i in $(seq 1 120); do
  if (exec 3<>/dev/tcp/127.0.0.1/3000) 2>/dev/null; then
    exec 3>&- 3<&-
    echo "api listening after about $((i*5))s"
    READY=1
    break
  fi
  if ! kill -0 $API_PID 2>/dev/null; then
    echo "api process died before listening"
    exit 1
  fi
  sleep 5
done
if [ "$READY" != "1" ]; then
  echo "api did not start listening in time"
  exit 1
fi
/usr/local/bin/salad-http-job-queue-worker &
wait -n
exit $?
