#!/usr/bin/env bash
set -e
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"

export CURRENT_IP=${CURRENT_IP:-80.48.7.57}
export MASTER_ADDR=${MASTER_ADDR:-80.48.5.56}
# 本镜像 PyTorch 使用 C++11 ABI，跳过 ATB 的两次 import torch 探测。
export VIME_ATB_CXX_ABI=${VIME_ATB_CXX_ABI:-1}
if [ "$CURRENT_IP" = "$MASTER_ADDR" ]; then
   echo "[FATAL] start_pd_worker.sh must run on a worker, not the master" >&2
   exit 1
fi

# 按本机 IP 选网卡，避免继承 56 的网卡名或误走 Ray head 分支。
SOCKET_IFNAME=$(/workspace/vllm/.venv/bin/python - "$CURRENT_IP" "${SOCKET_IFNAME:-}" <<'PY'
import socket
import sys

import psutil

address, requested = sys.argv[1:]
matches = [name for name, values in psutil.net_if_addrs().items()
           if any(item.family == socket.AF_INET and item.address == address for item in values)]
if requested:
    matches = [name for name in matches if name == requested]
if len(matches) != 1:
    raise SystemExit(f"[FATAL] Cannot select a local interface for {address}; matches={matches}, requested={requested!r}")
print(matches[0])
PY
)
export SOCKET_IFNAME
export VLLM_HOST_IP="$CURRENT_IP" VIME_HOST_IP="$CURRENT_IP"

# 共用主节点配置；CURRENT_IP 不同使公共入口只加入 Ray，不启动训练 driver。
exec bash "${SCRIPT_DIR}/start_sync_hybrid.sh"
