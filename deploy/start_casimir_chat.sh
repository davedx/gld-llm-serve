#!/bin/zsh
# Launch gld-serve + Cloudflare Tunnel for https://chat.casimirlab.nl
# Refuses to start while gld-llm holds runs/.gpu.lock (one GPU job at a time).
set -euo pipefail

SERVE_DIR="/Volumes/ExternalSSD/gld-serve"
BUNDLE="${1:-$SERVE_DIR/bundles/gld-350m-rlvr-v6b}"
NAME="${GLD_NAME:-GLD-350M}"
PORT="${GLD_PORT:-8080}"
KV_POOL_MB="${GLD_KV_POOL_MB:-4096}"
KV_DTYPE="${GLD_KV_DTYPE:-bfloat16}"
RPM="${GLD_RATE_LIMIT_RPM:-20}"
CONC="${GLD_RATE_LIMIT_CONC:-2}"
GPU_LOCK="/Volumes/ExternalSSD/gld-llm/runs/.gpu.lock"

if [[ -f "$GPU_LOCK" ]]; then
  LOCK_PID=$(awk '{print $2}' "$GPU_LOCK" | tr -d ':' || true)
  if [[ -n "$LOCK_PID" ]] && kill -0 "$LOCK_PID" 2>/dev/null; then
    echo "Refusing to start: GPU lock held by live PID $LOCK_PID ($(cat "$GPU_LOCK"))" >&2
    exit 1
  fi
fi

mkdir -p "$SERVE_DIR/logs"
cd "$SERVE_DIR"

cleanup() {
  echo "Stopping gld-serve and cloudflared..."
  [[ -n "${TUNNEL_PID:-}" ]] && kill "$TUNNEL_PID" 2>/dev/null || true
  [[ -n "${SERVER_PID:-}" ]] && kill "$SERVER_PID" 2>/dev/null || true
  wait 2>/dev/null || true
}
trap cleanup INT TERM EXIT

~/.local/bin/uv run gld-serve "$BUNDLE" \
  --name "$NAME" \
  --host 127.0.0.1 --port "$PORT" \
  --kv-pool-mb "$KV_POOL_MB" --kv-dtype "$KV_DTYPE" \
  --trust-proxy --rate-limit-rpm "$RPM" --rate-limit-concurrency "$CONC" \
  --log-requests "$SERVE_DIR/logs/requests.jsonl" \
  2>&1 | tee "$SERVE_DIR/logs/gld-serve.log" &
SERVER_PID=$!

# Wait for local health check before opening the public tunnel
for _ in {1..60}; do
  if curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    break
  fi
  sleep 0.5
done

~/.local/bin/cloudflared tunnel run casimir-chat \
  2>&1 | tee "$SERVE_DIR/logs/cloudflared.log" &
TUNNEL_PID=$!

echo "chat.casimirlab.nl live (gld-serve PID=$SERVER_PID, cloudflared PID=$TUNNEL_PID)"
wait "$SERVER_PID" "$TUNNEL_PID"
