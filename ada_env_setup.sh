#!/bin/bash

export UV_CACHE_DIR=/scratch/$USER/.uvcache
export PATH=/opt/cuda-12.1/bin:$PATH
export CPATH=/opt/cuda-12.1/include:$CPATH
export LD_LIBRARY_PATH=/opt/cuda-12.1/lib64:$LD_LIBRARY_PATH

module load u18/cuda/12.1
module load u18/cmake/3.23.3

rm -rf /scratch/$USER/
mkdir -p /scratch/$USER/
cd /scratch/$USER/

if scp ada:/share1/$USER/glmvenv.tar.gz ./ >&/dev/null ; then
    echo "Env already exists"
    tar -xf glmvenv.tar.gz
else
    echo "Creating env..."

    mkdir bin/
    ln -s /usr/bin/gcc-10 ./bin/gcc
    export PATH=/scratch/$USER/bin:$PATH

    uv venv glm --python 3.11
    source glm/bin/activate
    uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
    uv pip install transformers accelerate lightning wandb pandas scikit-learn matplotlib ninja packaging sentencepiece
    uv pip install flash-attn --no-build-isolation
    uv pip install torch_geometric --no-build-isolation
    uv pip install git+https://github.com/pyg-team/pyg-lib.git --no-build-isolation
    uv pip install torch_scatter --no-build-isolation
    uv pip install torch_sparse --no-build-isolation
    uv pip install torch_cluster --no-build-isolation
    uv pip install torch_spline_conv --no-build-isolation

    tar -cf glmvenv.tar.gz ./.uvcache ./glm
    scp glmvenv.tar.gz ada:/share1/$USER/
fi

curl -L \
        -H "Accept: application/vnd.github+json" \
        -H "Authorization: Bearer $GITHUB_PAT" \
        -H "X-GitHub-Api-Version: 2022-11-28" \
        https://api.github.com/repos/notrudyyy/multimodal_explainability/tarball/main_pipeline > main_pipeline.tar.gz
tar -xvf main_pipeline.tar.gz
mv notrudyyy-multimodal_explainability-* ./main_pipeline
uv run gdown 1t7eB2D9X7zhyAVljnVgmIemcWQYLo_Mk
tar -xvf datasets.tar.gz
mv datasets ./main_pipeline