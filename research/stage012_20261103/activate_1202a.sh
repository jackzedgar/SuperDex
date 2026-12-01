# Source on 1202a (bash). Local disk workspace; the AFS home has a 5 GB quota.
export SUPERDEX_ROOT=/export/sun1245/superdex
source "$SUPERDEX_ROOT/.venv-mjw/bin/activate"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export SUPERDEX_GPU_INDEX="${SUPERDEX_GPU_INDEX:-0}"
export CUDA_VISIBLE_DEVICES="$SUPERDEX_GPU_INDEX"
export WARP_CACHE_PATH="$SUPERDEX_ROOT/cache/warp"
export TORCHINDUCTOR_CACHE_DIR="$SUPERDEX_ROOT/cache/inductor"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONPATH="$SUPERDEX_ROOT/scripts"
export SUPERDEX_WORKSTATION=1202a
export A1_PORTABLE_MODEL_MANIFEST=runs/a1_full_20261028/portable_models_20261030_001/manifest.json
# Non-interactive ssh sessions have no AFS token: keep every cache on the local disk.
export TRITON_CACHE_DIR="$SUPERDEX_ROOT/cache/triton"
export XDG_CACHE_HOME="$SUPERDEX_ROOT/cache/xdg"
export MPLCONFIGDIR="$SUPERDEX_ROOT/cache/mpl"
export TORCH_EXTENSIONS_DIR="$SUPERDEX_ROOT/cache/torch_extensions"
export PIP_CACHE_DIR="$SUPERDEX_ROOT/cache/pip"
# MPS: concurrent kernels from several SuperDex processes (started by mps_start.sh; harmless when no daemon runs).
export CUDA_MPS_PIPE_DIRECTORY="$SUPERDEX_ROOT/cache/mps_pipe"
export CUDA_MPS_LOG_DIRECTORY="$SUPERDEX_ROOT/cache/mps_log"
