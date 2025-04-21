export CUDA_VISIBLE_DEVICES=0

DATASETS=("cora")
METHODS=("tea-glm")
LLMS=("phi-3.5")
SEEDS=(0)

log_dir=./logs
mkdir -p $log_dir

for dataset in "${DATASETS[@]}"; do
    for method in "${METHODS[@]}"; do
        for seed in "${SEEDS[@]}"; do
            for llm in "${LLMS[@]}"; do
                python mutual_info_conflict.py --llm_model_name "$llm" --save_dir ./models --root ./datasets --dataset "$dataset" --method "$method" --seed "$seed" 2>&1 > $log_dir/info_conflict_${dataset}_${method}_${llm}_${seed}_${batch_size}.txt
            done
        done
    done
done