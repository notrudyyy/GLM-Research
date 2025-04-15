#!/bin/bash

DATASETS=("cora" "pubmed" "expla-graphs" "clegr-facts" "clegr-reasoning")
METHODS=("tea-glm" "g-retriever" "node-g-retriever" "glm-lite")
SEEDS=(0 42 1918 2004 2024)
NUM_GPUS="1"

log_dir="./logs"
mkdir -p $log_dir

for method in "${METHODS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        for dataset in "${DATASETS[@]}"; do
            if [[ "$dataset" == "clegr-facts" || "$dataset" == "clegr-reasoning" ]]; then
                batch_size=32
            else
                batch_size=4
            fi
            echo "Running: dataset=$dataset, method=$method, seed=$seed, batch_size=$batch_size"
            python pretrain.py --dataset "$dataset" --method "$method" --seed "$seed" --num_gpus "$NUM_GPUS" 2>&1 > $log_dir/pretrain_${dataset}_${method}_${seed}_${batch_size}.txt
            python TEST_gret.py --dataset "$dataset" --method "$method" --seed "$seed" --num_gpus "$NUM_GPUS" --epochs 50 --batch_size "$batch_size" 2>&1 > $log_dir/train_${dataset}_${method}_${seed}_${batch_size}.txt
        done
    done
done