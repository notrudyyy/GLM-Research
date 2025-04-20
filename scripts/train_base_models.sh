#!/bin/bash

export CUDA_VISIBLE_DEVICES=2

DATASETS=("computers")
METHODS=("g-retriever")
SEEDS=(0)
NUM_GPUS="1"

log_dir=./logs
mkdir -p $log_dir

for dataset in "${DATASETS[@]}"; do
    for method in "${METHODS[@]}"; do
        for seed in "${SEEDS[@]}"; do
            if [[ "$dataset" == "clegr-facts" || "$dataset" == "clegr-reasoning" ]]; then
                batch_size=32
            else
                batch_size=1
            fi
            echo "Running: dataset=$dataset, method=$method, seed=$seed, batch_size=$batch_size"
            if [[ "$method" == "tea-glm" ]]; then
                python pretrain.py --llm_model_name "phi-3.5" --save_dir /scratch/$USER/models --root ./datasets --dataset "$dataset" --method "$method" --seed "$seed" 2>&1 > $log_dir/pretrain_${dataset}_${method}_${seed}_${batch_size}.txt
            fi    

            python training.py --llm_model_name "phi-3.5" --save_dir /scratch/$USER/models --root ./datasets --num_gpus "$NUM_GPUS" --dataset "$dataset" --method "$method" --seed "$seed" --epochs 30 --batch_size "$batch_size" 2>&1

            python training.py --evaluate --llm_model_name "phi-3.5" --save_dir /scratch/$USER/models --root ./datasets --num_gpus "$NUM_GPUS" --dataset "$dataset" --method "$method" --seed "$seed" --epochs 1 --batch_size "$batch_size" 2>&1 > $log_dir/train_${dataset}_${method}_${seed}_${batch_size}.txt

            # python projector_probe_multi_class.py --save_dir /scratch/$USER/models 
        done
    done
done