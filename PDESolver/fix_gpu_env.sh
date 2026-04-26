#!/usr/bin/env bash
set -euo pipefail

echo "[1/4] Checking NVIDIA kernel modules..."
lsmod | grep -i '^nvidia' >/dev/null

echo "[2/4] Recreating missing /dev/nvidia* nodes if needed..."
sudo bash -lc '
[ -e /dev/nvidia0 ] || mknod -m 666 /dev/nvidia0 c 195 0
[ -e /dev/nvidiactl ] || mknod -m 666 /dev/nvidiactl c 195 255
[ -e /dev/nvidia-modeset ] || mknod -m 666 /dev/nvidia-modeset c 195 254
[ -e /dev/nvidia-uvm ] || mknod -m 666 /dev/nvidia-uvm c 511 0
[ -e /dev/nvidia-uvm-tools ] || mknod -m 666 /dev/nvidia-uvm-tools c 511 1
ls -l /dev/nvidia*
'

echo "[3/4] Verifying system-level GPU access..."
nvidia-smi

echo "[4/4] Verifying PyTorch CUDA inside fhh-env..."
conda run -n fhh-env python -c "import torch; print('cuda_available', torch.cuda.is_available()); print('device_count', torch.cuda.device_count()); print('device_name', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"

echo "GPU environment looks healthy."
