#!/usr/bin/env bash
# Serves a decision model with vLLM in Docker at /v1/systemone, on the GPU machine
# (Docker and the NVIDIA Container Toolkit installed), in a container named after
# the model (decision-elephant-1) that restarts with the machine. The port is
# published on loopback only: reach it from elsewhere through an SSH tunnel. The first start
# downloads the weights into ~/.cache/huggingface; the container runs as root, so
# the model's folder there is root-owned and a non-root process can read it but
# not add files to it (sudo chown -R "$USER" ~/.cache/huggingface fixes that).
#
#   bash deploy/serve_decision_model.sh [MODEL] [REVISION] [PORT] [GPU_SHARE]
#
# GPU_SHARE is vLLM's --gpu-memory-utilization, the share of GPU memory the server
# takes (vLLM's default when omitted); lower it to serve two models side by side:
#   bash deploy/serve_decision_model.sh baselabs/elephant-1 2e80345f1e41b2c1eaff8ae2538c0ac657210c44 8000 0.30
#   bash deploy/serve_decision_model.sh baselabs/mammoth-1 858aab610d4d124315ebf72d2f36c5e7341f758f 8001 0.62
#
# Stop: sudo docker stop decision-elephant-1 (start again: sudo docker start ...);
# remove: sudo docker rm -f decision-elephant-1. Logs: sudo docker logs -f decision-elephant-1.
set -euo pipefail

model="${1:-baselabs/elephant-1}"
revision="${2:-2e80345f1e41b2c1eaff8ae2538c0ac657210c44}"
port="${3:-8000}"
gpu_share="${4:-}"
# vllm/vllm-openai:v0.35.0, the first release that serves Qwen3_5ForSlotDecision.
image="vllm/vllm-openai@sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56"

# No VLLM_BATCH_INVARIANT=1: vLLM 0.35.0 refuses it for this model's GDN attention backend, so identical requests can return slightly different probabilities.
sudo docker run -d --name "decision-${model##*/}" \
  --gpus all --ipc=host --restart unless-stopped \
  -p "127.0.0.1:${port}:8000" \
  -v "${HOME}/.cache/huggingface:/root/.cache/huggingface" \
  "${image}" \
  "${model}" --revision "${revision}" --logprobs-mode raw_logprobs \
  ${gpu_share:+--gpu-memory-utilization "${gpu_share}"}
