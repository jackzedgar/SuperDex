exec > /export/sun1245/superdex/runs/stage3_20261107/fetch.log 2>&1
cd /export/sun1245/superdex
.venv-mjw/bin/python -u stage3_20261107/s3_fetch.py stage3_20261107/s3_oak_entries.json
