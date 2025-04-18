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
    elif [[ "$dataset" == "computers" ]]; then
        batch_size=2
    else
        batch_size=8
    fi

    echo "Dataset: ${dataset}, Batch Size: ${batch_size}"

    for llm in "${LLMS[@]}"; do
        for method in "${METHODS[@]}"; do
            # Create a unique job name for the combination.
            job_name="${dataset}_${llm}_${method}"

            # Submit one SBATCH job per combination that loops through all seeds.
            sbatch <<EOF
#!/bin/bash
#SBATCH --time=72:00:00
#SBATCH --nodes=1                 # Request 1 node
#SBATCH --ntasks-per-node=2       # Request 2 tasks (processes) for DDP training
#SBATCH --cpus-per-task=10        # CPUs per process
#SBATCH --gpus-per-task=1         # Request 1 GPU per process (total 2 GPUs for the job step)
#SBATCH --constraint=h200         # Specify GPU type
#SBATCH --partition=dedicated
#SBATCH -J ${job_name}
#SBATCH --output=${log_dir}/${job_name}_%j.out # Combined output/error log file
#SBATCH --error=${log_dir}/${job_name}_%j.err
#SBATCH --mail-user=anirudh.vempati@students.iiit.ac.in
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --account=sds-rcnode-1
#SBATCH --reservation=sds-rcnode-1

echo "Starting Job: ${job_name}"
echo "Node: \$(hostname)"
echo "GPUs: \$CUDA_VISIBLE_DEVICES" # Check assigned GPUs

# Load required modules
echo "Loading modules..."
module load cuda/12.2.2 || exit 1
module load ninja/1.11.1 || exit 1
module load gcc/11.4.0 || exit 1
module load tmux/3.4 || exit 1
module load openmpi/4.1.4 || exit 1
module load python/3.11.4 || exit 1
echo "Modules loaded."

# Environment setup (optional, but good practice)
export NCCL_DEBUG=INFO # For debugging NCCL/DDP issues (set to WARN or remove for less verbose logs)
export PYTHONFAULTHANDLER=1 # Catches segmentation faults, etc.

# Create local library link for libbz2 if required
if [ ! -f \$HOME/local_libs/libbz2.so.1.0 ]; then
    mkdir -p \$HOME/local_libs
    ln -s /lib64/libbz2.so.1 \$HOME/local_libs/libbz2.so.1.0
fi
export LD_LIBRARY_PATH=\$HOME/local_libs:\$LD_LIBRARY_PATH

# Activate virtual environment and change to main pipeline directory
echo "Activating venv and changing directory..."
source ~/glm/bin/activate || exit 1
cd ~/main_pipeline || exit 1
echo "Setup complete. Starting experiments..."

# Loop over all seeds
SEEDS=(0 42 1918 2004 2024)
for seed in "\${SEEDS[@]}"; do
    echo "------------------------------------------------------"
    echo "Running Combination: dataset=${dataset}, llm_model=${llm}, method=${method}, seed=\${seed}, batch_size=${batch_size}"
    echo "------------------------------------------------------"

    # Define log file paths for this specific run
    train_log="${log_dir}/train_${dataset}_${llm}_${method}_\${seed}_${batch_size}.txt"
    pretrain_log="${log_dir}/pretrain_${dataset}_${llm}_${method}_\${seed}_${batch_size}.txt"
    eval_log="${log_dir}/evaluate_${dataset}_${llm}_${method}_\${seed}_${batch_size}.txt"

    if [[ "${method}" == "g-retriever" ]]; then
        # ---- g-retriever: only training ----
        echo "Starting g-retriever DDP training (Seed: \${seed})..."
        # Use srun to launch 2 tasks (processes) for DDP training.
        # Lightning's DDP strategy will automatically use SLURM env vars (SLURM_PROCID, SLURM_LOCALID)
        # --num_gpus 2 tells the script how many GPUs are involved *on this node*
        srun --export=ALL --nodes=1 --ntasks=2 --cpus-per-task=\${SLURM_CPUS_PER_TASK} --gpus-per-task=1 python slurm_training.py \
               --strategy ddp \
               --accelerator gpu \
               --num_workers 10 \
               --llm_model_name "${llm}" \
               --save_dir "${model_dir}" \
               --root ~/datasets \
               --dataset "${dataset}" \
               --method "${method}" \
               --seed "\${seed}" \
               --num_gpus 2 \
               --epochs 50 \
               --batch_size ${batch_size} \
               --use_wandb true \
               --wandb_project "training-glms" \
               > "\${train_log}" 2>&1
        train_exit_code=\$?
        echo "Finished g-retriever training (Seed: \${seed}). Exit code: \${train_exit_code}"
        if [ \${train_exit_code} -ne 0 ]; then echo "ERROR during g-retriever training. Check \${train_log}"; fi

    else
        # ---- tea-glm: pretrain ----
        echo "Starting tea-glm pretraining (Seed: \${seed})..."
        # Pretrain runs on 1 GPU, so request 1 task and 1 GPU via gres
        srun --export=ALL --exclusive \
             --nodes=1 --ntasks=1 --cpus-per-task=\${SLURM_CPUS_PER_TASK} --gpus-per-task=1 python pretrain.py \
               --llm_model_name "${llm}" \
               --save_dir "${model_dir}" \
               --root ~/datasets \
               --dataset "${dataset}" \
               --method "${method}" \
               --seed "\${seed}" \
          > "\${pretrain_log}" 2>&1
        pretrain_exit_code=\$?
        echo "Finished tea-glm pretraining (Seed: \${seed}). Exit code: \${pretrain_exit_code}"
        if [ \${pretrain_exit_code} -ne 0 ]; then echo "ERROR during tea-glm pretraining. Check \${pretrain_log}"; fi


        # ---- tea-glm: training ----
        echo "Starting tea-glm DDP training (Seed: \${seed})..."
        # Use srun to launch 2 tasks for DDP training
        srun --export=ALL --nodes=1 --ntasks=2 --cpus-per-task=\${SLURM_CPUS_PER_TASK} --gpus-per-task=1 python slurm_training.py \
               --strategy ddp \
               --accelerator gpu \
               --num_workers 10 \
               --llm_model_name "${llm}" \
               --save_dir "${model_dir}" \
               --root ~/datasets \
               --dataset "${dataset}" \
               --method "${method}" \
               --seed "\${seed}" \
               --num_gpus 2 \
               --epochs 50 \
               --batch_size ${batch_size} \
               --use_wandb true \
               --wandb_project "training-glms" \
               # --wandb_entity your_entity \
          > "\${train_log}" 2>&1
        train_exit_code=\$?
        echo "Finished tea-glm training (Seed: \${seed}). Exit code: \${train_exit_code}"
        if [ \${train_exit_code} -ne 0 ]; then echo "ERROR during tea-glm training. Check \${train_log}"; fi
    fi

    # ---- evaluation ----
    # Always run evaluation after training (or if training was skipped for g-retriever)
    echo "Starting evaluation (Seed: \${seed})..."
    # Evaluation runs on 1 GPU, so request 1 task and 1 GPU via gres
    srun --export=ALL --exclusive \
         --nodes=1 --ntasks=1 --cpus-per-task=\${SLURM_CPUS_PER_TASK} --gpus-per-task=1 python slurm_training.py --evaluate \
           --accelerator gpu \
           --num_workers 10 \
           --llm_model_name "${llm}" \
           --save_dir "${model_dir}" \
           --root ~/datasets \
           --dataset "${dataset}" \
           --method "${method}" \
           --seed "\${seed}" \
           --batch_size ${batch_size} \
           --num_gpus 1 \ # Explicitly set num_gpus to 1 for eval consistency
           --use_wandb true \
           --wandb_project "training-glms" \
           # --wandb_entity your_entity \
      > "\${eval_log}" 2>&1
    eval_exit_code=\$?
    echo "Finished evaluation (Seed: \${seed}). Exit code: \${eval_exit_code}"
    if [ \${eval_exit_code} -ne 0 ]; then echo "ERROR during evaluation. Check \${eval_log}"; fi


    # ---- filler_tok (graph) ----
    # echo "Starting filler_tok (graph) (Seed: \${seed})..."
    # srun --export=ALL --exclusive \
    #      --nodes=1 --ntasks=1 --cpus-per-task=\${SLURM_CPUS_PER_TASK} --gpus-per-task=1 \
    #      python filler_tok_exp.py \
    #        --num_workers 10 \
    #        --llm_model_name "${llm}" \
    #        --save_dir "${model_dir}" \
    #        --root ~/datasets \
    #        --dataset "${dataset}" \
    #        --method "${method}" \
    #        --seed "\${seed}" \
    #        --modifier graph \
    #   > "${log_dir}/fillertokgraph_${dataset}_${llm}_${method}_\${seed}_${batch_size}.txt" 2>&1

    # ---- filler_tok (context) ----
    # echo "Starting filler_tok (context) (Seed: \${seed})..."
    # srun --export=ALL --exclusive \
    #      --nodes=1 --ntasks=1 --cpus-per-task=\${SLURM_CPUS_PER_TASK} --gpus-per-task=1 \
    #      python filler_tok_exp.py \
    #        --num_workers 10 \
    #        --llm_model_name "${llm}" \
    #        --save_dir "${model_dir}" \
    #        --root ~/datasets \
    #        --dataset "${dataset}" \
    #        --method "${method}" \
    #        --seed "\${seed}" \
    #        --modifier context \
    #   > "${log_dir}/fillertoktext_${dataset}_${llm}_${method}_\${seed}_${batch_size}.txt" 2>&1

    # ---- mutual info ----
    # echo "Starting mutual info (Seed: \${seed})..."
    # srun --export=ALL --exclusive \
    #      --nodes=1 --ntasks=1 --cpus-per-task=\${SLURM_CPUS_PER_TASK} --gpus-per-task=1 \
    #      python mutual_info_conflict.py \
    #        --num_workers 10 \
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
            echo "Submitted SBATCH job ${job_name} for dataset=${dataset}, llm=${llm}, method=${method}"
        done
    done
done

echo "All job submissions complete."