#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
stage=${1:?use train, eval or eval-checked}
market=${2:?specify an instrument}
gpu=${3:?specify a GPU index}
year=${4:-2020}
root=${ALPHASAGE_DATA:-../market-data}
start=2010-01-01
case "$market" in
    csi300|csi500) provider="$root/cn" ;;
    csi1000) provider="$root/cn-study"; start=2015-03-31 ;;
    sp500) provider="$root/us" ;;
    *) echo "Unknown instrument $market" >&2; exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TF_CPP_MIN_LOG_LEVEL=3 PYTHONUNBUFFERED=1
case "$stage" in
    train)
        exec .venv/bin/python train_gfn.py --seed 0 --instrument "$market" \
            --qlib_path "$provider" --start_time "$start" --pool_capacity 50 \
            --log_freq 500 --update_freq 64 --n_episodes 1000 --encoder_type gnn \
            --entropy_coef 0.01 --entropy_temperature 1.0 --mask_dropout_prob 1.0 \
            --ssl_weight 1.0 --nov_weight 0.3 --weight_decay_type linear --final_weight_ratio 0.0
        ;;
    eval|eval-checked)
        pool="data/gfn_logs/pool_50/gfn_gnn_${market}_50_0-0.01-1.0-1.0-1.0-0.3-linear-0.0/pool_999.json"
        out=results
        solver=()
        if [[ "$stage" == eval-checked ]]; then
            out=results/checked
            solver=(--stable_lstsq)
        fi
        exec .venv/bin/python run_adaptive_combination.py --expressions_file "$pool" \
            --instruments "$market" --qlib_path "$provider" --start_time "$start" \
            --threshold_ric 0.015 --threshold_ricir 0.15 --chunk_size 400 \
            --window inf --n_factors 20 --cuda "$gpu" --train_end_year "$year" \
            --label_days 20 --seed 0 --output_dir "$out/${market}-${year}" "${solver[@]}"
        ;;
    *) echo "Unknown stage $stage" >&2; exit 2 ;;
esac
