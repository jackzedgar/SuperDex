# B6 cuSolver bisection (2026-11-20 12:35). -> runs/stage4_20261119/b6/bisect.txt
cd ~/superdex
source stage012_20261103/activate_pro.sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=$SUPERDEX_ROOT/.venv-mjx/lib/python3.12/site-packages:$PYTHONPATH
O=runs/stage4_20261119/b6/bisect.txt; : > $O
for s in none torch torch,bigmm torch,torchchol torch,warp torch,warp,paths torch,warp,paths,patches torch,bigmm,warp,paths,patches; do
  timeout 300 python stage4_20261119/b6_bisect.py $s 2>&1 | grep BISECT >> $O
done
cat $O
