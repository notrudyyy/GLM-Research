#!/bin/bash
if test -f /opt/google/cuda-installer
then
  exit
fi

mkdir -p /opt/google/cuda-installer
cd /opt/google/cuda-installer/ || exit

curl -fSsL -O https://storage.googleapis.com/compute-gpu-installation-us/installer/latest/cuda_installer.pyz
python3 cuda_installer.pyz install_cuda

sudo -i -u jupyter
cd $HOME

if [ ! -f $HOME/.local/bin/uv ]
then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    source $HOME/.local/bin/env
fi

echo "Downloading latest code..."
rm -rf main_pipeline

curl -L \
        -H "Accept: application/vnd.github+json" \
        -H "Authorization: Bearer $GITHUB_PAT" \
        -H "X-GitHub-Api-Version: 2022-11-28" \
        https://api.github.com/repos/notrudyyy/multimodal_explainability/tarball/main_pipeline > main_pipeline.tar.gz
tar -xvf main_pipeline.tar.gz
mv notrudyyy-multimodal_explainability-* ./main_pipeline

echo "Creating env..."
rm -rf glm

uv venv glm --python 3.12
source glm/bin/activate
uv pip install -r ./main_pipeline/requirements.txt
uv pip install flash-attn --no-build-isolation
uv pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-2.6.0+cu124.html
uv pip install gdown

if [ ! -f ./datasets.tar.gz ]
then
    echo "Downloading datasets..."
    uv run gdown $DATASET_KEY
fi

tar -xvf datasets.tar.gz
mv datasets ./main_pipeline

cd ./main_pipeline