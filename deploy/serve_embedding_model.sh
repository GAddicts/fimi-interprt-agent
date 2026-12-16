#!/usr/bin/env bash
# Serves an embedding model with vLLM in Docker at /v1/embeddings, the route the
# `openai_compatible` embedder calls, on the GPU machine (Docker and the NVIDIA
# Container Toolkit installed), in a container named after the model
# (embedding-bge-m3) that restarts with the machine. The port is published on
# loopback only: reach it from elsewhere through an SSH tunnel. The first start
# downloads the weights into ~/.cache/huggingface; the container runs as root, so
# the model's folder there is root-owned and a non-root process can read it but
# not add files to it (sudo chown -R "$USER" ~/.cache/huggingface fixes that).
#
#   bash deploy/serve_embedding_model.sh [MODEL] [REVISION] [PORT] [GPU_SHARE]
#
# GPU_SHARE is vLLM's --gpu-memory-utilization, the share of GPU memory the server
# takes; the default 0.10 leaves room for the decision model at 0.30:
#   bash deploy/serve_decision_model.sh baselabs/elephant-1 2e80345f1e41b2c1eaff8ae2538c0ac657210c44 8000 0.30
#   bash deploy/serve_embedding_model.sh BAAI/bge-m3 5617a9f61b028005a4858fdac845db406aefb181 8001 0.10
#
# Stop: sudo docker stop embedding-bge-m3 (start again: sudo docker start ...);
# remove: sudo docker rm -f embedding-bge-m3. Logs: sudo docker logs -f embedding-bge-m3.
set -euo pipefail

model="${1:-BAAI/bge-m3}"
revision="${2:-5617a9f61b028005a4858fdac845db406aefb181}"
port="${3:-8001}"
gpu_share="${4:-0.10}"
# vllm/vllm-openai:v0.35.0, the image of deploy/serve_decision_model.sh.
image="vllm/vllm-openai@sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56"

# --runner pooling selects the embedding runner, vLLM 0.35.0's flag for what older
# releases called --task embed. BGE-M3 reads up to 8192 tokens; a narrative's
# sentence needs few, and 512 keeps the server's cache small.
sudo docker run -d --name "embedding-${model##*/}" \
  --gpus all --ipc=host --restart unless-stopped \
  -p "127.0.0.1:${port}:8000" \
  -v "${HOME}/.cache/huggingface:/root/.cache/huggingface" \
  "${image}" \
  "${model}" --revision "${revision}" --runner pooling \
  --dtype float16 --max-model-len 512 \
  --gpu-memory-utilization "${gpu_share}"
