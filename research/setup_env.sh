#!/usr/bin/env bash
# pro5000-1 environment for SuperDex stages 0-2 (session 751a803c): uv-managed Python 3.12 (ships Python.h for Triton),
# torch 2.7.1+cu128 (first line with Blackwell sm_120 kernels), the rest pinned to 1202a's .venv-mjw.
set -e
exec > ~/superdex/setup_env.log 2>&1
cd ~/superdex
python3 -m venv --without-pip .bootstrap
curl -sSL https://bootstrap.pypa.io/get-pip.py -o .bootstrap/get-pip.py
.bootstrap/bin/python .bootstrap/get-pip.py
.bootstrap/bin/pip install uv
export UV_CACHE_DIR=~/superdex/cache/uv UV_PYTHON_INSTALL_DIR=~/superdex/py
.bootstrap/bin/uv python install 3.12
.bootstrap/bin/uv venv .venv-mjw --python 3.12
source .venv-mjw/bin/activate
../superdex/.bootstrap/bin/uv pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
../superdex/.bootstrap/bin/uv pip install warp-lang==1.18.0 -r pro_reqs.txt
python -c "import torch, warp, mujoco, mujoco_warp, numpy; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_capability(0), warp.__version__, mujoco.__version__, numpy.__version__)"
python -c "import sysconfig, os; p = os.path.join(sysconfig.get_paths()['include'], 'Python.h'); print('Python.h', os.path.exists(p), p)"
echo SETUP_DONE
