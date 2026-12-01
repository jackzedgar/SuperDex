# Source on pro5000-1 (bash). 8x RTX PRO 5000 72GB (Blackwell); GPU 0 runs another user's job, so SuperDex uses GPUs 1-7,
# one run per GPU: every run is solo on its GPU and its logged training time is solo GPU time.
export SUPERDEX_ROOT=$HOME/superdex
source "$SUPERDEX_ROOT/.venv-mjw/bin/activate"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export SUPERDEX_GPU_INDEX="${SUPERDEX_GPU_INDEX:-1}"
export CUDA_VISIBLE_DEVICES="$SUPERDEX_GPU_INDEX"
export WARP_CACHE_PATH="$SUPERDEX_ROOT/cache/warp_gpu$SUPERDEX_GPU_INDEX"
export TORCHINDUCTOR_CACHE_DIR="$SUPERDEX_ROOT/cache/inductor_gpu$SUPERDEX_GPU_INDEX"
export TRITON_CACHE_DIR="$SUPERDEX_ROOT/cache/triton_gpu$SUPERDEX_GPU_INDEX"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONPATH="$SUPERDEX_ROOT/scripts"
export SUPERDEX_WORKSTATION=pro5000-1
# Compiled models rebuilt and checked on pro5000 (pro_rebuild.py): original 1202a binaries where their sha256 checks.
export A1_PORTABLE_MODEL_MANIFEST=runs/a1_full_20261028/portable_models_pro/manifest.json
export HF_ENDPOINT=https://hf-mirror.com
export XDG_CACHE_HOME="$SUPERDEX_ROOT/cache/xdg"
export MPLCONFIGDIR="$SUPERDEX_ROOT/cache/mpl"
export TORCH_EXTENSIONS_DIR="$SUPERDEX_ROOT/cache/torch_extensions"
