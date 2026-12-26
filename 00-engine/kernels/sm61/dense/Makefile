# Pascal SM61 (GP102 / Tesla P40): Pure x86-64 NASM + Hand-Assembled SM61 SASS
# Zero libcuda.so. Zero libc. Zero nvcc at build time (ptxas/nvdisasm are the
# OFFLINE provenance oracle for the SASS streams, run separately - see
# task-3-report.md / task-4-report.md). Built ONLY with nasm + ld.
# Task 2 (M1a): nvrm + k_smoke. Task 3: 8-kernel decode core. Task 4: full
# engine (prefill batch kernels + stubs, q4k family, decode extras, host port).

NASM      := nasm
LD        := ld
BASE      := ../../sm86/dense
SM70      := ../../sm70/dense
SHARED    := ../../../../shared
BUILD     := build
NASMFLAGS := -Werror -f elf64 -I. -Iq4k -I$(BASE) -I$(SM70) -I../../../runtime/http-server -I$(SHARED)
LDFLAGS   := -static -nostdlib --gc-sections -s -z noexecstack

OBJS := \
	$(BUILD)/sampling.o \
	$(BUILD)/nvrm.o \
	$(BUILD)/kernels_sm61.o \
	$(BUILD)/gguf_loader.o $(BUILD)/tokenizer_gguf.o \
	$(BUILD)/gpu_model.o \
	$(BUILD)/main.o \
	$(BUILD)/syscalls.o \
	$(BUILD)/tokenizer.o \
	$(BUILD)/pretok.o \
	$(BUILD)/math.o

.PHONY: all clean audit test-hello test-core test-toolchain test-gguf-cpu test-sampling

all: $(BUILD)/asm-llm-gpu

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/nvrm.o: nvrm_theirs.asm nvrm_consts_sm61.inc $(SM70)/nvrm_consts_theirs.inc $(SM70)/nvrm_defs.inc $(SM70)/nvrm_rm.inc $(SM70)/nvrm_card.inc $(SM70)/nvrm_dma.inc $(BASE)/nvrm_print.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -I$(SM70) -o $@ nvrm_theirs.asm

$(BUILD)/sampling.o: $(BASE)/sampling.asm | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

# One kernel object for the whole pack (sm70 pattern): kernels_sm61.asm
# %includes the prefill/decode-extra/q4k stream files.
$(BUILD)/kernels_sm61.o: kernels_sm61.asm sass_sm61.inc kernels_prefill_sm61.asm sass_prefill_sm61.inc kernels_decode_sm61.asm sass_decode_sm61.inc q4k/kernels_q4k_sm61.asm q4k/sass_q4k_sm61.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

# Static SASS audit (sm70 audit pattern, SM61 adaptation): linked-image
# containment, full-image nvdisasm -b SM61 (NOP-run quirks word-verified),
# pascal.py opcode oracle, stub/alias classification.
audit: $(BUILD)/kernels_sm61.o $(BUILD)/asm-llm-gpu
	python3 audit_sass_sm61.py $(BUILD)/kernels_sm61.o $(BUILD)/asm-llm-gpu
	python3 -B provenance_sm61.py $(BUILD)/kernels_sm61.o

$(BUILD)/gguf_loader.o: $(BASE)/gguf_loader.asm $(BASE)/gguf_consts.inc $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/tokenizer_gguf.o: $(BASE)/tokenizer_gguf.asm $(BASE)/pretokenizer.inc $(BASE)/unicode_categories.inc $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/gpu_model.o: gpu_model.asm $(BASE)/gguf_consts.inc nvrm_consts_sm61.inc $(SM70)/nvrm_consts_theirs.inc $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/main.o: main.asm $(BASE)/chat_io.inc $(BASE)/serve_abi.inc $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/syscalls.o: $(SHARED)/syscalls.asm $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/tokenizer.o: $(SHARED)/tokenizer.asm $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/pretok.o: $(SHARED)/pretok.asm $(SHARED)/unicode.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/math.o: $(SHARED)/math.asm $(SHARED)/isa.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/asm-llm-gpu: $(OBJS)
	$(LD) $(LDFLAGS) -o $@ $(OBJS)
	ls -lh $@

$(BUILD)/test_hello.o: test_hello.asm sass_sm61.inc nvrm_consts_sm61.inc $(SM70)/nvrm_consts_theirs.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ test_hello.asm

$(BUILD)/test_hello: $(BUILD)/test_hello.o $(BUILD)/nvrm.o
	$(LD) $(LDFLAGS) -o $@ $(BUILD)/nvrm.o $(BUILD)/test_hello.o

test-hello: $(BUILD)/test_hello
	$(BUILD)/test_hello

# Offline core gate (task 3, extended task 4): build the kernel pack, audit
# every stream through the SM61 toolchain (pascal.py textual round trip; no
# GPU, no nvdisasm), then run the reference tests. The GPU-compare tests
# inside skip with the "hardware gate deferred" message unless
# SM61_GPU_GATE_OK=1.
# NOTE: `sass.py verify --nvdisasm` (the full differential) is NOT wired
# here: pascal.py has two open toolchain bugs on CUDA 12.0 (hex-prefix regex
# at pascal.py:401; incomplete nvdisasm-text FORMS) - see task-3-report.md.
# nvdisasm provenance for Task-4 streams: `nvdisasm --print-instruction-
# encoding` WITHOUT -b (forced `-b SM61` misdecodes ctrl words on CUDA
# 12.0.140; auto-detection from the cubin header is clean, 0 errors).
test-core: all
	python3 ../../../tools/sass-toolchain/sass.py verify --arch SM61 $(BUILD)/kernels_sm61.o
	python3 -B -m unittest -v test_kernels_sm61

# Repo toolchain suite (must stay green: 77 tests).
test-toolchain:
	python3 -B -m unittest discover -s ../../../tools/sass-toolchain

$(BUILD)/test_gguf_loader.o: $(BASE)/test_gguf_loader.asm $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(NASMFLAGS) -o $@ $<

$(BUILD)/test_gguf_loader: $(BUILD)/test_gguf_loader.o $(BUILD)/math.o $(BUILD)/gguf_loader.o $(BUILD)/tokenizer_gguf.o $(BUILD)/tokenizer.o $(BUILD)/pretok.o $(BUILD)/syscalls.o
	$(LD) $(LDFLAGS) -o $@ $^

test-gguf-cpu: $(BUILD)/test_gguf_loader
	python3 $(BASE)/test_gguf_loader.py $<

test-sampling: $(BUILD)/sampling.o $(BUILD)/math.o $(BUILD)/syscalls.o
	$(LD) -shared -Bsymbolic -z noexecstack -o $(BUILD)/test-sampling.so $^
	python3 $(BASE)/test_sampling.py $(BUILD)/test-sampling.so

clean:
	rm -rf $(BUILD)