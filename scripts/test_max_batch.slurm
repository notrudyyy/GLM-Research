#!/bin/bash
#
#Submit this script with: sbatch test_max_batch.slurm
#
#SBATCH --time=72:00:00            # job time limit
#SBATCH --nodes=1                  # number of nodes
#SBATCH --ntasks-per-node=1        # number of tasks per node
#SBATCH --cpus-per-task=40         # number of CPU cores per task
#SBATCH --gres=gpu:a100:1          # gpu devices per node
#SBATCH --constraint=a100_80gb
#SBATCH --partition=gpu            # partition
#SBATCH -J "GLM Llama BatchTest"   # job name
#SBATCH --mail-user=anirudh.vempati@students.iiit.ac.in   # email address
#SBATCH --mail-type=BEGIN
#SBATCH --mail-type=END
#SBATCH --mail-type=FAIL
#SBATCH --account=sds-rcnode-1     # allocation name

# LOAD MODULES
module load cuda/12.2.2
module load ninja/1.11.1
module load gcc/11.4.0
module load tmux/3.4
module load openmpi/4.1.4
module load python/3.11.4

mkdir -p /scratch/$USER/models

# Set up library path for libbz2 if needed
if [ ! -f $HOME/local_libs/libbz2.so.1.0 ]; then
    mkdir -p $HOME/local_libs
    ln -s /lib64/libbz2.so.1 $HOME/local_libs/libbz2.so.1.0
fi
export LD_LIBRARY_PATH=$HOME/local_libs:$LD_LIBRARY_PATH

# Activate virtual environment and change to project directory
source ~/glm/bin/activate
cd ~/main_pipeline

# File where final results will be logged
RESULTS_LOG="max_batch_results.txt"
echo "Dataset,LLM,Method,MaxStableBatchSize" > ${RESULTS_LOG}

# Function to remove the checkpoint file (adjust naming as needed)
function cleanup_checkpoint() {
    local dataset="$1"
    local llm="$2"
    local method="$3"
    local ckpt_path="/scratch/$USER/models/${method}/projector_${llm}_${dataset}_seed_0.ckpt"
    if [ -f "${ckpt_path}" ]; then
        rm -f "${ckpt_path}"
    fi
}

# Function that tests a given batch size.
# Returns 0 if run succeeds, nonzero if it fails.
function test_batch_size() {
    local dataset="$1"
    local llm="$2"
    local method="$3"
    local batch_size="$4"

    # Remove any existing checkpoint to prevent early exit.
    cleanup_checkpoint "$dataset" "$llm" "$method"

    echo "Testing: dataset=${dataset}, llm=${llm}, method=${method}, batch_size=${batch_size}"
    # Run training for one epoch only so that we check batch size stability.
    # Adjust flags (e.g., --epochs 1) as needed for a quick test run.
    python pretrain.py \
        --llm_model_name "${llm}" \
        --save_dir "/scratch/$USER/models" \
        --root ~/datasets \
        --dataset "${dataset}" \
        --method "${method}" \
        --seed 0 \
        > /dev/null 2>&1
    python training.py \
        --llm_model_name "${llm}" \
        --save_dir "/scratch/$USER/models" \
        --root ~/datasets \
        --dataset "${dataset}" \
        --method "${method}" \
        --seed 0 \
        --num_gpus 1 \
        --batch_size "${batch_size}" \
        --epochs 1 \
        > /dev/null 2>&1

    return $?
}

# Run binary search for maximum stable batch size for a given configuration
function find_max_batch_size() {
    local dataset="$1"
    local llm="$2"
    local method="$3"

    # Starting parameters: adjust these if desired
    local low=1
    local bs=${low}
    local ret

    echo "Starting exponential search for dataset=${dataset}, llm=${llm}, method=${method}"

    # Exponential phase: double batch size until test_batch_size fails.
    while true; do
        test_batch_size "$dataset" "$llm" "$method" "$bs"
        ret=$?
        if [ $ret -ne 0 ]; then
            break
        fi
        low=$bs
        bs=$(( bs * 2 ))
    done
    local high=$bs

    echo "Exponential search complete: success at batch_size=${low}, failure at batch_size=${high}"

    # Now perform binary search between low (working) and high (failing)
    while [ $(( high - low )) -gt 1 ]; do
        local mid=$(( (low + high) / 2 ))
        test_batch_size "$dataset" "$llm" "$method" "$mid"
        ret=$?
        if [ $ret -eq 0 ]; then
            low=$mid
        else
            high=$mid
        fi
    done

    echo "Final maximum stable batch size for dataset=${dataset}, llm=${llm}, method=${method} is ${low}"
    echo "${dataset},${llm},${method},${low}" >> ${RESULTS_LOG}
}

# Define the test combinations
DATASETS=("cora" "pubmed" "clegr-facts")
LLMS=("phi-3.5" "llama-3-8b")
METHODS=("tea-glm" "g-retriever")

# Loop over all combinations and test maximum batch size
for dataset in "${DATASETS[@]}"; do
    for llm in "${LLMS[@]}"; do
        for method in "${METHODS[@]}"; do
            find_max_batch_size "$dataset" "$llm" "$method"
        done
    done
done

echo "All tests complete. Results stored in ${RESULTS_LOG}"
