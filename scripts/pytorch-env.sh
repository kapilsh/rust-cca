# Environment for building the PyTorch fork against rust-cca.
# Usage: source scripts/pytorch-env.sh
RCCA_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-${(%):-%x}}")/.." && pwd)"
export CUDA_HOME="$RCCA_ROOT/.toolchains/cuda-12.9"
export CUDACXX="$CUDA_HOME/bin/nvcc"
export PATH="$RCCA_ROOT/.venv/bin:$CUDA_HOME/bin:$HOME/.cargo/bin:$PATH"
export VIRTUAL_ENV="$RCCA_ROOT/.venv"
export CC=gcc-13 CXX=g++-13 CUDAHOSTCXX=g++-13
export TORCH_CUDA_ARCH_LIST=8.9
export MAX_JOBS=${MAX_JOBS:-20}
export USE_CUDA=1 BUILD_TEST=1
export USE_CUDNN=0 USE_CUSPARSELT=0 USE_CUDSS=0 USE_NCCL=0 USE_DISTRIBUTED=0
export USE_FLASH_ATTENTION=0 USE_MEM_EFF_ATTENTION=0 USE_FBGEMM=0 USE_FBGEMM_GENAI=0
export USE_MKLDNN=0 USE_XNNPACK=0 USE_ROCM=0 USE_XPU=0 BUILD_CAFFE2=0
