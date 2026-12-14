#!/bin/bash
# Start the training command server first, wait until it listens on :3000,
# and only then start the Salad job queue worker (same ordering rule as the
# generation worker's run.sh v3: the worker must not pick up jobs before the
# backend is accepting connections).
python3 /opt/train-server/train_server.py &
SERVER_PID=$!
echo "waiting for train-server to listen on :3000 ..."
READY=0
for i in $(seq 1 60); do
  if (exec 3<>/dev/tcp/127.0.0.1/3000) 2>/dev/null; then
    exec 3>&- 3<&-
    echo "train-server listening after about $((i*2))s"
    READY=1
    break
  fi
  if ! kill -0 $SERVER_PID 2>/dev/null; then
    echo "train-server died before listening"
    exit 1
  fi
  sleep 2
done
if [ "$READY" != "1" ]; then
  echo "train-server did not start listening in time"
  exit 1
fi
/usr/local/bin/salad-http-job-queue-worker &
wait -n
exit $?
