#!/bin/bash

# Exit on any error
set -e

# List of methods, LLM models, and datasets
METHODS=("tea-glm")
# LLM_MODELS=("phi-3.5" "llama-3-8b")
LLM_MODELS=("phi-3.5")
# DATASETS=("computers" "cora" "history" "photo")
DATASETS=("clegr-facts" "web-qsp")
SEEDS=(0 42 1918 2004 2024)

# Loop over all combinations
for METHOD in "${METHODS[@]}"; do
  for MODEL in "${LLM_MODELS[@]}"; do
    for DATASET in "${DATASETS[@]}"; do
      for SEED in "${SEEDS[@]}"; do
        echo "Running with method: $METHOD, LLM model: $MODEL, dataset: $DATASET, seed: $SEED"

        python3 run_explanations_tglm.py \
          --method "$METHOD" \
          --dataset "$DATASET" \
          --llm_model_name "$MODEL" \
          --seed "$SEED" \
          --save_dir /scratch/$USER/models \
          --datasets_root "/scratch/$USER/datasets" \
          --llm_params_file src/llm_params.json \
          --lr 1e-4 \
          --scheduler_step_size 3 \
          --scheduler_gamma 0.1 \
          --gnn_hidden_channels 64 \
          --gnn_num_layers 2 \
          --n_gnn_toks 10 \
          --hf_cache ./hf_cache/ \
          --gpu 0 \
          --num_examples 2 \
          --start_example 0 \
          --use_wandb False \
          --wandb_project glm-explanations \
          --wandb_entity "" \
          --wandb_mode disabled \
          --trial 1 \
          --modifier default \
          --modify_fraction 1.0

        echo "Finished: Method=$METHOD, LLM=$MODEL, Dataset=$DATASET, Seed=$SEED"
        echo "-------------------------------------------------------------------"
      done
    done
  done
done
