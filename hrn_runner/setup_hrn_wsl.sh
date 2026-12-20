#!/usr/bin/env bash
set -euo pipefail

# WSL2 (Ubuntu) setup script for youngLBW/HRN on RTX 3090 (sm_86, CUDA 11.8)
# Uses /opt/hrn_venv (native Linux ext4) for fast PyTorch imports and clean isolation.

VENV_DIR="/opt/hrn_venv"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
HRN_DIR="${1:-$PROJECT_ROOT/third_party/HRN}"

echo "[1/6] Checking GPU..."
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader

echo "[2/6] Installing Linux build & OpenGL/EGL deps..."
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq \
  curl git build-essential cmake ninja-build \
  freeglut3-dev libglew-dev libglm-dev mesa-common-dev libegl1-mesa-dev libgles2-mesa-dev

echo "[3/6] Installing uv and creating Python 3.10 venv at $VENV_DIR..."
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
export PATH="$HOME/.local/bin:$PATH"
uv venv --python 3.10 "$VENV_DIR"
source "$VENV_DIR/bin/activate"
uv pip install --upgrade pip wheel "setuptools==69.5.1"

echo "[4/6] Installing PyTorch 2.0.1+cu118 (RTX 3090 sm_86) & core deps..."
uv pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
uv pip install \
  numpy==1.23.5 \
  opencv-python-headless==4.7.0.72 \
  protobuf==3.20.3 \
  tqdm kornia pillow scipy tensorboard scikit-image albumentations \
  torchsummary numba einops trimesh face-alignment ninja imageio \
  tensorflow-cpu

echo "[5/6] Installing pytorch3d (prebuilt cu118 wheel) & nvdiffrast..."
uv pip install pytorch3d --no-deps --find-links https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu118_pyt201/download.html || \
  pip install --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git@stable"
uv pip install iopath fvcore

# Pin v0.3.1 so pip installs cleanly without requiring nvcc at wheel-build time
pip install --no-build-isolation git+https://github.com/NVlabs/nvdiffrast.git@v0.3.1

echo "[6/6] Verifying environment..."
python -c "
import torch, torchvision, cv2, tensorflow as tf, pytorch3d, nvdiffrast.torch as dr
print('torch:', torch.__version__, 'cuda:', torch.version.cuda, 'available:', torch.cuda.is_available())
print('device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')
print('pytorch3d:', pytorch3d.__version__)
print('tensorflow (CPU):', tf.__version__, 'gpus:', tf.config.list_physical_devices('GPU'))
"
echo "HRN WSL2 setup complete! venv: $VENV_DIR | repo: $HRN_DIR"
