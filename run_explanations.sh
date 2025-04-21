#!/bin/bash
# run_all_classes.sh
CUDA_VISIBLE_DEVICES=0

# Set the list of classes (comma-separated)
CLASS_LIST_CORA="theory,reinforcement learning,genetic algorithms,neural networks,probabilistic methods,case based,rule learning"
CLASS_LIST_PUBMED="Diabetes Mellitus Experimental,Diabetes Mellitus Type 1,Diabetes Mellitus Type 2"
CLASS_LIST_COMPUTERS="computer accessories and peripherals,tablet accessories,laptop accessories,computers and tablets,computer components,data storage,networking products,monitors,servers,tablet replacement parts"
            

# Call the Python script with desired flags.
python run_explanations.py \
  --llm_model_name "phi-3.5" \
  --dataset "computers" \
  --class_list "$CLASS_LIST_COMPUTERS" \
  --save_dir /scratch/$USER/models \
  --num_examples 51 \
  --start_example 0 \
  --method "tea-glm" \
  --datasets_root ~/datasets \
  --seed 0 \
  --gpu 0 \
  --use_wandb True \
  --wandb_mode "online" \
  --wandb_project "wandb_Explanations_lens&attention_computers_50" \
  --trial 1 \
  --modifier "default" \
  --modify_fraction 1.0\
