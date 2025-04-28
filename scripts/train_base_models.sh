#!/bin/bash

export CUDA_VISIBLE_DEVICES=0

DATASETS=("clegr-facts")
METHODS=("node-g-retriever")
LLMS=("phi-3.5")
SEEDS=(0)
NUM_GPUS="1"

log_dir=./logs
mkdir -p $log_dir

for dataset in "${DATASETS[@]}"; do
    for method in "${METHODS[@]}"; do
        for seed in "${SEEDS[@]}"; do
            for llm in "${LLMS[@]}"; do
                if [[ "$dataset" == "clegr-facts" || "$dataset" == "clegr-reasoning" ]]; then
                    batch_size=2
                else
                    batch_size=2
                fi
                echo "Running: dataset=$dataset, method=$method, seed=$seed, batch_size=$batch_size"
                # if [[ "$method" == "tea-glm" ]]; then
                #     python pretrain.py --llm_model_name "$llm" --save_dir /scratch/$USER/models --root ~/datasets --dataset "$dataset" --method "$method" --seed "$seed" 2>&1 > $log_dir/pretrain_${dataset}_${method}_${seed}_${batch_size}.txt
                # fi    

                python training.py --wandb_mode disabled --logging_level DEBUG --llm_model_name "$llm" --save_dir /scratch/$USER/models --root ./datasets --num_gpus "$NUM_GPUS" --dataset "$dataset" --method "$method" --seed "$seed" --epochs 1 --batch_size "$batch_size" 2>&1 > $log_dir/train_${dataset}_${method}_${llm}_${seed}_${batch_size}.txt

                # python training.py --evaluate --llm_model_name "$llm" --save_dir /scratch/$USER/models --root ~/datasets --num_gpus "$NUM_GPUS" --dataset "$dataset" --method "$method" --seed "$seed" --epochs 1 --batch_size "$batch_size" 2>&1 > $log_dir/eval_${dataset}_${method}_${llm}_${seed}_${batch_size}.txt

            done
        done
    done
done