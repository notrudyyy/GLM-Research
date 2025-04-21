#!/bin/bash

MODIFIERS=("graph" "context")
FRACTIONS=(0.25 0.5 0.75 1.0)
TRIALS=$(seq 0 4)
DATASETS=("cora" "computers")
METHODS=("tea-glm")
LLMS=("phi-3.5" "llama-3-8b")

log_dir=./logs
mkdir -p $log_dir


for modifier in "${MODIFIERS[@]}"; do
  for fraction in "${FRACTIONS[@]}"; do
    for trial in $TRIALS; do
      for dataset in "${DATASETS[@]}"; do
        for method in "${METHODS[@]}"; do
            for seed in "${SEEDS[@]}"; do
              for llm in "${LLMS[@]}"; do
                echo "Running: modifier=$modifier, fraction=$fraction, trial=$trial"
                python filler_tok_exp.py --modifier "$modifier" --modify_fraction "$fraction" --trial "$trial" --llm_model_name "$llm" --save_dir /scratch/$USER/models --root ~/datasets --dataset "$dataset" --method "$method" --seed "$seed" 2>&1 > $log_dir/filler_tok_${dataset}_${method}_${llm}_${seed}_${batch_size}_${modifier}_${fraction}_${trial}.txt
              done
            done
          done
        done
      done
    done
  done
done
