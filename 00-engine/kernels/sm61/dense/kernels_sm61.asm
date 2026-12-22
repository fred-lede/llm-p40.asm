; ============================================================================
; kernels_sm61.asm - SM61 (GP102 / Tesla P40) kernel pack.
; Task 2 (M1a) carried k_smoke; Task 3 adds the 8-kernel decode core (brief
; §4): k_embed_dequant, k_rmsnorm, k_matvec_q8_0, k_matvec_q8_0_4w,
; k_argmax_p1, k_argmax_p2, k_matvec_swiglu_q8_0, k_fused_qk_rope_gqa.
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
global k_argmax_p1
global k_argmax_p2
global k_matvec_swiglu_q8_0

sass_kernels_start:
k_embed_dequant:
    K_EMBED_DEQUANT_SASS
k_rmsnorm:
    K_RMSNORM_SASS
k_matvec_q8_0:
    K_MATVEC_Q8_0_SASS
k_matvec_q8_0_4w:
    K_MATVEC_Q8_0_4W_SASS
k_argmax_p1:
    K_ARGMAX_P1_SASS
k_argmax_p2:
    K_ARGMAX_P2_SASS
k_matvec_swiglu_q8_0:
    K_MATVEC_SWIGLU_Q8_0_SASS
k_smoke:
    K_SMOKE_SASS

; Task 4 (brief Step 2): batched-prefill kernels + stubs, one object pack
%include "kernels_prefill_sm61.asm"

; Task 4 (brief Step 2): decode-extra kernels (matvec_128, swiglu_128,
; rmsnorm_matvec*, sample_candidates; fused qk variants land here too)
%include "kernels_decode_sm61.asm"

; Task 4 (brief Step 3): Q4_K/Q6_K family (18 PTX-derived kernels)
%include "q4k/kernels_q4k_sm61.asm"

sass_kernels_end: