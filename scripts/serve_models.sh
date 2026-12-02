#!/bin/zsh
# Start the local model servers (mlx-lm, OpenAI-compatible). Thinking is disabled via the chat template.
#   planner   Qwen3-8B-MLX-4bit   -> http://127.0.0.1:8080/v1
#   predictor Qwen3-1.7B-MLX-4bit -> http://127.0.0.1:8081/v1   (B3 only)
# Usage: scripts/serve_models.sh [planner|predictor|both]
# PRED_LEAN=1 runs the predictor lean so it fits beside the 8B on long conversations: 8-bit KV cache, one cached
# prompt, MLX buffer cache capped at 1 GB. The planner is never changed, so its outputs stay as recorded.
HERE=${0:A:h}/..; M=${SPEC_MODEL_DIR:-$HOME/.lmstudio/models/lmstudio-community}; LOG=$HERE/../04_实验结果/_server_logs
mkdir -p $LOG
serve() { nohup $HERE/.venv_server/bin/mlx_lm.server --model "$1" --port $2 --chat-template-args '{"enable_thinking": false}' \
  --max-tokens 512 --prompt-cache-size 2 --log-level WARNING > $LOG/server_$2.log 2>&1 & echo "port $2 pid $! <- $1"; }
lean() { nohup $HERE/.venv_server/bin/python $HERE/scripts/serve_capped.py --cache-gb 1 --model "$1" --port $2 \
  --chat-template-args '{"enable_thinking": false}' --max-tokens 512 --prompt-cache-size 1 --kv-bits 8 --quantized-kv-start 0 \
  --log-level WARNING > $LOG/server_$2.log 2>&1 & echo "port $2 pid $! <- $1 (lean)"; }
pred() { if [[ -n $PRED_LEAN ]]; then lean "$@"; else serve "$@"; fi; }
case ${1:-planner} in
  planner) serve $HOME/.lmstudio/models/Qwen/Qwen3-8B-MLX-4bit 8080 ;;
  predictor) pred $M/Qwen3-1.7B-MLX-4bit 8081 ;;
  both) serve $HOME/.lmstudio/models/Qwen/Qwen3-8B-MLX-4bit 8080; pred $M/Qwen3-1.7B-MLX-4bit 8081 ;;
esac
