#!/bin/bash
# submit_jobs_by_combination.sh
# This script submits one SBATCH job per combination of dataset, LLM model, and method.
# Each SBATCH job will run the experiments for all 5 seeds (0, 42, 1918, 2004, 2024)
# For "g-retriever", pretrain.py is skipped.
#
# Usage: bash submit_jobs_by_combination.sh

# Define combinations
# DATASETS=("computers" "clegr-facts" "clegr-reasoning" "cora")
# LLMS=("llama-3-8b" "phi-3.5")
# METHODS=("tea-glm" "g-retriever")
DATASETS=("computers")
LLMS=("llama-3-8b")
METHODS=("g-retriever")

# Create directories for logs and models if they don't exist
log_dir=~/logs
mkdir -p "${log_dir}"
model_dir="/scratch/$USER/models"
mkdir -p "${model_dir}"

# Loop over dataset, LLM model, and method combinations
for dataset in "${DATASETS[@]}"; do
    # Set batch size based on dataset type.
    if [[ "$dataset" == "clegr-facts" || "$dataset" == "clegr-reasoning" ]]; then
        batch_size=64
    else
        batch_size=8
    fi

    if [[ "$dataset" == "computers" ]]; then
        batch_size=2
    fi

    for llm in "${LLMS[@]}"; do
        for method in "${METHODS[@]}"; do
            # Create a unique job name for the combination.
            job_name="${dataset}_${llm}_${method}"
            
            # Submit one SBATCH job per combination that loops through all seeds.
            sbatch <<EOF
#!/bin/bash
#SBATCH --time=72:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2       # keep 2 tasks so Lightning sees 2 GPUs
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:h200:2
#SBATCH --constraint=h200
#SBATCH --partition=dedicated
#SBATCH -J ${job_name}
#SBATCH --mail-user=anirudh.vempati@students.iiit.ac.in
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --account=sds-rcnode-1
#SBATCH --reservation=sds-rcnode-1

# Load required modules
module load cuda/12.2.2
module load ninja/1.11.1
module load gcc/11.4.0
module load tmux/3.4
module load openmpi/4.1.4
module load python/3.11.4

# Create local library link for libbz2 if required
if [ ! -f \$HOME/local_libs/libbz2.so.1.0 ]; then
    mkdir -p \$HOME/local_libs
    ln -s /lib64/libbz2.so.1 \$HOME/local_libs/libbz2.so.1.0
fi
export LD_LIBRARY_PATH=\$HOME/local_libs:\$LD_LIBRARY_PATH

# Activate virtual environment and change to main pipeline directory
source ~/glm/bin/activate
cd ~/main_pipeline

# Loop over all seeds
SEEDS=(0 42 1918 2004 2024)
for seed in "\${SEEDS[@]}"; do
    echo "Running: dataset=${dataset}, llm_model=${llm}, method=${method}, seed=\${seed}, batch_size=${batch_size}"
    
    if [[ "${method}" == "g-retriever" ]]; then
        # ---- g-retriever: only training ----
        srun --exclusive \
             --ntasks=2 --cpus-per-task=20 --gres=gpu:h200:2 \
             python training.py \
               --num_workers 20 \
               --llm_model_name "${llm}" \
               --save_dir "${model_dir}" \
               --root ~/datasets \
               --dataset "${dataset}" \
               --method "${method}" \
               --seed "\${seed}" \
               --num_gpus 2 \
               --epochs 50 \
               --batch_size ${batch_size} \
          > "${log_dir}/train_${dataset}_${llm}_${method}_\${seed}_${batch_size}.txt" 2>&1
    else
        # ---- tea-glm: pretrain ----
        srun --exclusive \
             --ntasks=1 --cpus-per-task=20 --gres=gpu:h200:1 \
             python pretrain.py \
               --llm_model_name "${llm}" \
               --save_dir "${model_dir}" \
               --root ~/datasets \
               --dataset "${dataset}" \
               --method "${method}" \
               --seed "\${seed}" \
          > "${log_dir}/pretrain_${dataset}_${llm}_${method}_\${seed}_${batch_size}.txt" 2>&1

        # ---- tea-glm: training ----
        srun --exclusive \
             --ntasks=2 --cpus-per-task=20 --gres=gpu:h200:2 \
             python training.py \
               --num_workers 20 \
               --llm_model_name "${llm}" \
               --save_dir "${model_dir}" \
               --root ~/datasets \
               --dataset "${dataset}" \
               --method "${method}" \
               --seed "\${seed}" \
               --num_gpus 2 \
               --epochs 50 \
               --batch_size ${batch_size} \
          > "${log_dir}/train_${dataset}_${llm}_${method}_\${seed}_${batch_size}.txt" 2>&1
    fi

    # ---- evaluation ----
    srun --exclusive \
         --ntasks=1 --cpus-per-task=20 --gres=gpu:h200:1 \
         python training.py --evaluate \
           --num_workers 20 \
           --llm_model_name "${llm}" \
           --save_dir "${model_dir}" \
           --root ~/datasets \
           --dataset "${dataset}" \
           --method "${method}" \
           --seed "\${seed}" \
      > "${log_dir}/evaluate_${dataset}_${llm}_${method}_\${seed}_${batch_size}.txt" 2>&1

    # ---- filler_tok (graph) ----
    # srun --exclusive \
    #      --ntasks=1 --cpus-per-task=20 --gres=gpu:h200:1 \
    #      python filler_tok_exp.py \
    #        --num_workers 20 \
    #        --llm_model_name "${llm}" \
    #        --save_dir "${model_dir}" \
    #        --root ~/datasets \
    #        --dataset "${dataset}" \
    #        --method "${method}" \
    #        --seed "\${seed}" \
    #        --modifier graph \
    #   > "${log_dir}/fillertokgraph_${dataset}_${llm}_${method}_\${seed}_${batch_size}.txt" 2>&1

    # ---- filler_tok (context) ----
    # srun --exclusive \
    #      --ntasks=1 --cpus-per-task=20 --gres=gpu:h200:1 \
    #      python filler_tok_exp.py \
    #        --num_workers 20 \
    #        --llm_model_name "${llm}" \
    #        --save_dir "${model_dir}" \
    #        --root ~/datasets \
    #        --dataset "${dataset}" \
    #        --method "${method}" \
    #        --seed "\${seed}" \
    #        --modifier context \
    #   > "${log_dir}/fillertoktext_${dataset}_${llm}_${method}_\${seed}_${batch_size}.txt" 2>&1

    # ---- mutual info ----
    # srun --exclusive \
    #      --ntasks=1 --cpus-per-task=20 --gres=gpu:h200:1 \
    #      python mutual_info_conflict.py \
    #        --num_workers 20 \
    #        --llm_model_name "${llm}" \
    #        --save_dir "${model_dir}" \
    #        --root ~/datasets \
    #        --dataset "${dataset}" \
    #        --method "${method}" \
    #        --seed "\${seed}" \
    #   > "${log_dir}/mutualinfo_${dataset}_${llm}_${method}_\${seed}_${batch_size}.txt" 2>&1

done

echo "Job ${job_name} completed."
EOF

        done
    done
done

echo "All job submissions complete."
