# Target profile: NVIDIA Pascal GP102 (SM61)
# Supported SKUs: Tesla P40 24GB, Tesla P4 8GB (GP102-family; SM61).
# Mode: Linux Static ELF (zero libc, zero libcuda.so, NVIDIA 580.x NVRM/UVM).

TARGET_NAME       := nvidia-p40
GPU_VENDOR        := nvidia
GPU_ISA           := sm61
GPU_DRIVER        := nvidia_p40
BAREMETAL_DEFINES :=

# Pascal P40 Linux Static ELF core binaries (UEFI bare-metal excluded: P40 lacks GSP-RM)
UNPORTED_BINS     := qwen35 multi-arch asm-llm-gpu-os
SASS_DEPS          = $(BIN)/asm-llm-gpu
SASS_OBJECTS      := kernels/sm61/dense/build/kernels_sm61.o