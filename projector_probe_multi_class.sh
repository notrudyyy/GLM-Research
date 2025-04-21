#!/bin/bash

python3 projector_probe_multi_class.py \
    --hf_cache="./hf_cache/" \
    --datasets_root="./datasets/" \
    --batch_size=1 \
    --dataset="cora" \
    --seed=0 \
    --save_dir="models" \
    --method="tea-glm" \
    --model_variant="Phi-3.5-mini-instruct" \
    --use_wandb=False \
    --wandb_project="projector_probing" \
    --wandb_entity=None \
    --wandb_mode="online" \
    --trial=1 \
    --probe_save_dir="models/probes" \
    --gret_config_path="src/g_ret_params.json" \
    --n_gnn_toks=10 \
    --projector_out_channels=3072 \
    --gpu=0 \
    --lr=1e-3 \
    --epochs=10
