#!/bin/bash
# run_all_classes.sh

# Set the list of classes (comma-separated)
CLASS_LIST_CORA="theory,reinforcement learning,genetic algorithms,neural networks,probabilistic methods,case based,rule learning"
CLASS_LIST_PUBMED="Diabetes Mellitus Experimental,Diabetes Mellitus Type 1,Diabetes Mellitus Type 2"

            

# Call the Python script with desired flags.
python run_explanations.py \
  --llm_model_name "microsoft/Phi-3.5-mini-instruct" \
  --dataset "pubmed" \
  --class_list "$CLASS_LIST_PUBMED" \
  --num_examples 2 \
  --start_example 0 \
  --method "tea-glm" \
  --seed 0 \
  --gpu 0 \
  --use_wandb True \
  --wandb_mode "online" \
  --wandb_project "wandb_Explanations_lens&attention_pubmed_50" \
  --trial 1 \
  --modifier "default" \
  --modify_fraction 1.0\
  --save_dir /scratch/anirudh.vempati/glm_models/models
