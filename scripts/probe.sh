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
if [ ! -f $HOME/local_libs/libbz2.so.1.0 ]; then
    mkdir -p $HOME/local_libs
    ln -s /lib64/libbz2.so.1 $HOME/local_libs/libbz2.so.1.0
fi
export LD_LIBRARY_PATH=$HOME/local_libs:$LD_LIBRARY_PATH

# Activate virtual environment and change to main pipeline directory
source ~/glm/bin/activate
cd ~/main_pipeline_interactive


python probing.py --num_workers 20 --llm_model_name "${llm}" --save_dir "${model_dir}" --root ~/datasets --dataset "${dataset}" --method "${method}" --seed "${seed}" --num_gpus 1 \
        > "${log_dir}/evaluate_${dataset}_${llm}_${method}_${seed}_${batch_size}.txt" 2>&1
    