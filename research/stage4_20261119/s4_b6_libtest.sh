# B6 library-compatibility check (2026-11-20 11:25): which way of loading torch (CUDA 12.8 libraries) and JAX (12.9) in one
# process works on this GPU. Configurations: A = PYTHONPATH mjx first, torch then JAX; B = A with LD_PRELOAD of the mjx
# venv's cuBLAS / cuBLASLt / cuSPARSE / cuSOLVER / nvJitLink; C = JAX first then torch. -> runs/stage4_20261119/b6/libtest.txt
cd ~/superdex
source stage012_20261103/activate_pro.sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false
X=$SUPERDEX_ROOT/.venv-mjx/lib/python3.12/site-packages
export PYTHONPATH=$X:$PYTHONPATH
O=runs/stage4_20261119/b6/libtest.txt; : > $O
B6_CFG=A timeout 300 python stage4_20261119/b6_libtest.py torch_first 2>&1 | grep "^torch_first\|^jax_first" >> $O
PRE=$X/nvidia/nvjitlink/lib/libnvJitLink.so.12:$X/nvidia/cublas/lib/libcublasLt.so.12:$X/nvidia/cublas/lib/libcublas.so.12:$X/nvidia/cusparse/lib/libcusparse.so.12:$X/nvidia/cusolver/lib/libcusolver.so.11
B6_CFG=B LD_PRELOAD=$PRE timeout 300 python stage4_20261119/b6_libtest.py torch_first 2>&1 | grep "^torch_first\|^jax_first" >> $O
B6_CFG=C timeout 300 python stage4_20261119/b6_libtest.py jax_first 2>&1 | grep "^torch_first\|^jax_first" >> $O
cat $O
grep -q "'ok': True" $O
