#!/bin/bash
# run_all_classes.sh

# Set the list of classes (comma-separated)
# CLASS_LIST="theory,reinforcement learning,genetic algorithms,neural networks,probabilistic methods,case based,rule learning"
CLASS_LIST="probabilistic methods"
# TODO - Class list for Pubmed, also add dataset for the same, projector for that has to be trained. 
#prbailistic 25, genetic 10,
# Call the Python script with desired flags.
python run_explanations.py \
  --llm_model_name "microsoft/Phi-3.5-mini-instruct" \
  --dataset "cora" \
  --class_list "$CLASS_LIST" \
  --num_examples 25 \
  --start_example 26 \
  --method "tea-glm" \
  --seed 0 \
  --gpu 0 \
  --use_wandb True \
  --wandb_mode "online" \
  --wandb_project "wandb_Explanations_lens&attention" \
  --trial 1 \
  --modifier "default" \
  --modify_fraction 1.0
