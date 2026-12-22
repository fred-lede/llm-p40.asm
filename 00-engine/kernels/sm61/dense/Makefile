# Pascal SM61 (GP102 / Tesla P40): Pure x86-64 NASM + Hand-Assembled SM61 SASS
# Zero libcuda.so. Zero libc. Zero nvcc. Built ONLY with nasm + ld.
# Task 2 (M1a) smoke-sized subset of the sm70 Makefile: nvrm + k_smoke only;
# the full engine (main/gguf/q4k/...) lands in Tasks 3-4.

NASM      := nasm
LD        := ld
BASE      := ../../sm86/dense
SHARED    := ../../../../shared
BUILD     := build
NASMFLAGS := -Werror -f elf64 -I. -I$(BASE) -I../../../runtime/http-server -I$(SHARED)
LDFLAGS   := -static -nostdlib --gc-sections -s -z noexecstack

.PHONY: all clean test-hello test-core

all: $(BUILD)/kernels_sm61.o


$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/nvrm.o: nvrm.asm nvrm_consts.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/kernels_sm61.o: kernels_sm61.asm sass_sm61.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/test_hello.o: test_hello.asm sass_sm61.inc nvrm_consts.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ test_hello.asm

$(BUILD)/test_hello: $(BUILD)/test_hello.o $(BUILD)/nvrm.o
	$(LD) $(LDFLAGS) -o $@ $(BUILD)/nvrm.o $(BUILD)/test_hello.o

test-hello: $(BUILD)/test_hello
	$(BUILD)/test_hello

# Offline core gate (task 3): build the kernel pack, audit every stream
# through the SM61 toolchain (textual round trip; no GPU, no nvdisasm), then
# run the reference tests. The GPU-compare tests inside skip with the
# "hardware gate deferred" message unless SM61_GPU_GATE_OK=1.
# NOTE: `sass.py verify --nvdisasm` (the full differential) is NOT wired here:
# pascal.py has two open toolchain bugs on CUDA 12.0 (hex-prefix regex at
# pascal.py:401; incomplete nvdisasm-text FORMS) — see task-3-report.md.
test-core: all
	python3 ../../../tools/sass-toolchain/sass.py verify --arch SM61 $(BUILD)/kernels_sm61.o
	python3 -B -m unittest -v test_kernels_sm61

clean:
	rm -rf $(BUILD)
