; ============================================================================
; kernels_decode_sm61.asm - SM61 decode-extra kernels (Task 4, brief Step 2).
; Mirrors sm70/dense/matvec_128.inc + kernels_sample_sm70.inc roles;
; %included from kernels_sm61.asm so the whole pack stays ONE kernel object
; (sm70 pattern).
;
; Real kernels: PTX-derived streams (dense/ptx/<name>.ptx ->
; ptxas -arch=sm_61 -O0 -> .text.* extract -> sass_decode_sm61.inc macros;
; nvdisasm --print-instruction-encoding auto-arch: 0 errors each).
; ============================================================================

%include "sass_decode_sm61.inc"

; Pad current position up to the next 256-byte boundary with NOP words
; (same pattern as kernels_prefill_sm61.asm; sass_kernels_start in scope).
%macro S_PAD_256_DEC_SM61 0
    %rep 40
        %if (($ - sass_kernels_start) & 255) != 0
            dq 0x50b0000000070f00
        %endif
    %endrep
%endmacro

global k_rmsnorm_matvec_q8_0
global k_rmsnorm_matvec_swiglu_q8_0
global k_matvec_128
global k_swiglu_128
global k_sample_candidates
global k_fused_qk_rope_gqa
global k_fused_qk_rope_gqa_f16
global k_fused_qk_rope_gqa_bias
global k_fused_qk_rope_gqa_bias_f16

S_PAD_256_DEC_SM61
k_rmsnorm_matvec_q8_0:
    K_RMSNORM_MATVEC_Q8_0_SASS
    S_PAD_256_DEC_SM61
k_rmsnorm_matvec_swiglu_q8_0:
    K_RMSNORM_MATVEC_SWIGLU_Q8_0_SASS
    S_PAD_256_DEC_SM61
k_matvec_128:
    K_MATVEC_128_SASS
    S_PAD_256_DEC_SM61
k_swiglu_128:
    K_SWIGLU_128_SASS
    S_PAD_256_DEC_SM61
k_sample_candidates:
    K_SAMPLE_CANDIDATES_SASS
    S_PAD_256_DEC_SM61
; Fused QK+RoPE+GQA family (task-3 base, moved here in task-4 with the
; Q8_1 fused-output path + f16/bias variants; 20-param ABI incl. p_px_q8/
; p_px_sc at 0x1d0/0x1d8).
k_fused_qk_rope_gqa:
    K_FUSED_QK_ROPE_GQA_SASS
    S_PAD_256_DEC_SM61
k_fused_qk_rope_gqa_f16:
    K_FUSED_QK_ROPE_GQA_F16_SASS
    S_PAD_256_DEC_SM61
k_fused_qk_rope_gqa_bias:
    K_FUSED_QK_ROPE_GQA_BIAS_SASS
    S_PAD_256_DEC_SM61
k_fused_qk_rope_gqa_bias_f16:
    K_FUSED_QK_ROPE_GQA_BIAS_F16_SASS
    S_PAD_256_DEC_SM61
