#!/bin/bash

#SBATCH --job-name=finetune_pythia
#SBATCH --time=00:59:00
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --gpus-per-node=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --output=/home/PATH//pythia-6.9b-deduped%j.out

module purge
module load 2022
module load Python/3.10.4-GCCcore-11.3.0
module load CUDA/11.7.0
module load Boost/1.79.0-GCC-11.3.0

source $HOME/venvs/llm/bin/activate

# --- Recommended runtime env vars ---
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG=INFO
export NCCL_IB_DISABLE=0
export NCCL_NET_GDR_LEVEL=2
export NCCL_P2P_LEVEL=NVL
export CUDA_LAUNCH_BLOCKING=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# If your cluster uses a proxy for NCCL or you see comms issues, also try:
# export NCCL_SOCKET_NTHREADS=2
# export NCCL_MIN_NCHANNELS=4

# --- Paths & knobs you can tweak ---
export PYTHIA_NAME="EleutherAI/pythia-6.9b-deduped"   # or EleutherAI/pythia-6.9b
export OUT_DIR="/home/PATH/pythia-6.9b-ddp_smoketest"
export MAX_STEPS=40     # very short run to verify DDP
export BATCH_SIZE=1     # per GPU
export GRAD_ACCUM=4     # effective batch size = 2 * 1 * 4 = 8
export BLOCK_SIZE=256

# --- Launch: 2 processes on this node (1 per GPU) ---
# NOTE: master_port must be free; randomize to reduce clashes.
MASTER_PORT=$((10000 + RANDOM % 20000))

# Make sure the training script is available in the CWD
cd /home/PATH

torchrun --nnodes=1 --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=$MASTER_PORT \
  training.py
