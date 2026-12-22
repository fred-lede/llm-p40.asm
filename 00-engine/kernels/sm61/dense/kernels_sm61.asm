; ============================================================================
; kernels_sm61.asm - SM61 (GP102 / Tesla P40) kernel pack.
; Task 2 (M1a) carried k_smoke; Task 3 Step 3 adds the first 4 kernels of the
; decode core (brief §4): k_embed_dequant, k_rmsnorm, k_matvec_q8_0,
; k_matvec_q8_0_4w. The remaining 4 land in the Step 7 commit.
; The .rodata image between sass_kernels_start/end is what verify-sass audits
; (tools/sass-toolchain/images.py picks up k_* symbols + bound pairs).
; Every stream is 1:1 with nvdisasm -b SM61 --print-instruction-encoding
; (0 errors per kernel; see task-3-report.md).
; ============================================================================

%include "sass_sm61.inc"

bits 64
default rel

section .rodata

global sass_kernels_start
global sass_kernels_end
global k_smoke

global k_embed_dequant
global k_rmsnorm
global k_matvec_q8_0
global k_matvec_q8_0_4w

sass_kernels_start:
k_embed_dequant:
    K_EMBED_DEQUANT_SASS
k_rmsnorm:
    K_RMSNORM_SASS
k_matvec_q8_0:
    K_MATVEC_Q8_0_SASS
k_matvec_q8_0_4w:
    K_MATVEC_Q8_0_4W_SASS
k_smoke:
    K_SMOKE_SASS
sass_kernels_end: