exec > ~/superdex/runs/stage012_20261103/pro_rebuild.log 2>&1
cd ~/superdex
export SUPERDEX_GPU_INDEX=1
source stage012_20261103/activate_pro.sh
python -u stage012_20261103/pro_rebuild.py stage012_20261103/pro_sources.json
echo "exit $?"
