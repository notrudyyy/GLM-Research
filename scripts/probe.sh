#!/bin/bash
# submit_jobs_by_combination.sh
# This script submits one SBATCH job per combination of dataset, LLM model, and method.
# Each SBATCH job will run the experiments for all 5 seeds (0, 42, 1918, 2004, 2024)
# For "g-retriever", pretrain.py is skipped.
#
# Usage: bash submit_jobs_by_combination.sh

# Define combinations
DATASETS=("computers" "history" "photo" "cora")
LLMS=("llama-3-8b" "phi-3.5")
METHODS=("tea-glm" "g-retriever")

# Create directories for logs and models if they don't exist
log_dir=~/logs
mkdir -p "${log_dir}"
model_dir="/scratch/$USER/models"
mkdir -p "${model_dir}"

# Loop over dataset, LLM model, and method combinations
for dataset in "${DATASETS[@]}"; do
    batch_size=128
    for llm in "${LLMS[@]}"; do
        for method in "${METHODS[@]}"; do
            # Create a unique job name for the combination.
            job_name="${dataset}_${llm}_${method}"
            
            # Submit one SBATCH job per combination that loops through all seeds.
            sbatch <<EOF
#!/bin/bash
#SBATCH --time=72:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:h200:1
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
cd ~/main_pipeline_interactive

# Loop over all seeds
SEEDS=(0 42 1918 2004 2024)
for seed in "\${SEEDS[@]}"; do
    echo "Running combination: dataset=${dataset}, llm_model=${llm}, method=${method}, seed=\${seed}, batch_size=${batch_size}"

    python probing.py --num_workers 20 --llm_model_name "${llm}" --save_dir "${model_dir}" --root ~/datasets --dataset "${dataset}" --method "${method}" --seed "\${seed}" --num_gpus 1 \
        > "${log_dir}/probing_${dataset}_${llm}_${method}_\${seed}_${batch_size}.txt" 2>&1
done

echo "Job ${job_name} completed."
EOF

        done
    done
done

echo "All job submissions complete."
    