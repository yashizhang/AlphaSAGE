#!/usr/bin/env bash
set -euo pipefail
if [[ ! -f configs/extension_study.json ]]; then
    cd "$(dirname "$0")/.."
fi
market=${1:?specify a market}
method=${2:?specify a method}
shift 2
export PYTHONPATH=".:src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONUNBUFFERED=1
data=${ALPHASAGE_DATA:-../market-data}
stage=extensions
if [[ "${1:-}" == --continuation ]]; then
    stage=extensions-10000
fi
mkdir -p "logs/$stage/$market"
log="logs/$stage/$market/$method"
if [[ $stage == extensions ]]; then
    .venv/bin/python scripts/mine_extensions.py "$market" "$method" --data "$data" --smoke "$@" >> "$log.smoke.log" 2>&1
fi
exec .venv/bin/python scripts/mine_extensions.py "$market" "$method" --data "$data" "$@" >> "$log.train.log" 2>&1
