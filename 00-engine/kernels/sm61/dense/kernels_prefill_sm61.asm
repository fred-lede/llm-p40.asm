; ============================================================================
; kernels_prefill_sm61.asm - SM61 batched-prefill kernels (Task 4, brief Step 2).
; Mirrors sm70/dense/kernels_prefill_sm70.asm's role; %included from
; kernels_sm61.asm so the whole pack stays ONE kernel object (sm70 pattern).
;
; Real kernels: PTX-derived streams (dense/ptx/<name>.ptx ->
; ptxas -arch=sm_61 -O0 -> .text.* extract -> sass_prefill_sm61.inc macros;
; nvdisasm --print-instruction-encoding auto-arch: 0 errors each).
;
; Stubs: the EXIT-only oracle streams for the IMMA/HMMA GEMM family, the
; Q8_0 quantizer trio, and the HMMA-only GQA variants (Pascal has no HMMA;
; these stay unlaunchable). The LIVE prefill GEMM path is the DP4A family
; below (task-4 fix round C1b): k_gemm_{q8_0,q4_k,q6_k}_dp4a, baked by
; gpu_model.asm .kquant/.p_gemm_kq for Qwen3-4B Q4_K_M and friends.
; ============================================================================

%include "sass_prefill_sm61.inc"

; Pad current position up to the next 256-byte boundary with NOP words
; (same pattern as sm70 S_PAD_256; sass_kernels_start is in scope from
; kernels_sm61.asm).
%macro S_PAD_256_SM61 0
    %rep 16
        %if (($ - sass_kernels_start) & 255) != 0
            dq 0x50b0000000070f00
        %endif
    %endrep
%endmacro

; --- real (implemented) prefill kernels -------------------------------------
global k_embed_batch
global k_swiglu_vec
global k_copy_last_x
global k_swiglu_batch_f32
global k_swiglu_batch_outf16
global k_rmsnorm_batch_outf16
global k_qk_norm_rope_kv_batch
global k_qk_norm_rope_kv_batch_f16
global k_qk_norm_rope_kv_batch_bias
global k_qk_norm_rope_kv_batch_bias_f16
global k_causal_gqa_batch
global k_causal_gqa_batch_f16
global k_causal_gqa_batch_outf16
global k_causal_gqa_batch_f16_outf16
global k_gemm_q8_0_dp4a
global k_gemm_q4_k_dp4a
global k_gemm_q6_k_dp4a

; --- stubs (unused-in-sm70 + HMMA-only; dispatch never reaches them) --------
global k_rmsnorm_quant_q8_batch
global k_quant_q8_batch
global k_swiglu_quant_q8_batch
global k_gemm_imma_q8_0
global k_gemm_imma_64x128_q8_0
global k_gemm_imma_16x16_sk4_q8_0
global k_causal_gqa_hmma_batch
global k_causal_gqa_hmma_batch_f16
global k_causal_gqa_hmma_batch_outf16
global k_causal_gqa_hmma_batch_f16_outf16
global k_gemm_q8_0_hmma_sm70
global k_gemm_q4_k_hmma_sm86
global k_gemm_q4_k_hmma_64x128
global k_gemm_q6_k_hmma_sm86
global k_gemm_q6_k_hmma_64x128

align 256
k_embed_batch:
    K_EMBED_BATCH_SASS
    S_PAD_256_SM61

align 256
k_swiglu_vec:
    K_SWIGLU_VEC_SASS
    S_PAD_256_SM61

align 256
k_copy_last_x:
    K_COPY_LAST_X_SASS
    S_PAD_256_SM61

align 256
k_swiglu_batch_f32:
    K_SWIGLU_BATCH_F32_SASS
    S_PAD_256_SM61

align 256
k_swiglu_batch_outf16:
    K_SWIGLU_BATCH_OUTF16_SASS
    S_PAD_256_SM61

align 256
k_rmsnorm_batch_outf16:
    K_RMSNORM_BATCH_OUTF16_SASS
    S_PAD_256_SM61

align 256
k_qk_norm_rope_kv_batch:
    K_QK_NORM_ROPE_KV_BATCH_SASS
    S_PAD_256_SM61

align 256
k_qk_norm_rope_kv_batch_f16:
    K_QK_NORM_ROPE_KV_BATCH_F16_SASS
    S_PAD_256_SM61

align 256
k_qk_norm_rope_kv_batch_bias:
    K_QK_NORM_ROPE_KV_BATCH_BIAS_SASS
    S_PAD_256_SM61

align 256
k_qk_norm_rope_kv_batch_bias_f16:
    K_QK_NORM_ROPE_KV_BATCH_BIAS_F16_SASS
    S_PAD_256_SM61

align 256
k_causal_gqa_batch:
    K_CAUSAL_GQA_BATCH_SASS
    S_PAD_256_SM61

align 256
k_causal_gqa_batch_f16:
    K_CAUSAL_GQA_BATCH_F16_SASS
    S_PAD_256_SM61

align 256
k_causal_gqa_batch_outf16:
    K_CAUSAL_GQA_BATCH_OUTF16_SASS
    S_PAD_256_SM61

align 256
k_causal_gqa_batch_f16_outf16:
    K_CAUSAL_GQA_BATCH_F16_OUTF16_SASS
    S_PAD_256_SM61

; --- DP4A prefill GEMMs (task-4 fix round C1b: the live Qwen3-4B Q4_K_M
; prefill path; X = packed_f16 row-major [B_pad,K], quantized in-kernel per
; the Q8_1 contract; grid (ceil(B_pad/64), ceil(M/64)), block 256) ---------
align 256
k_gemm_q8_0_dp4a:
    K_GEMM_Q8_0_DP4A_SASS
    S_PAD_256_SM61

align 256
k_gemm_q4_k_dp4a:
    K_GEMM_Q4_K_DP4A_SASS
    S_PAD_256_SM61

align 256
k_gemm_q6_k_dp4a:
    K_GEMM_Q6_K_DP4A_SASS
    S_PAD_256_SM61

; --- stub kernels: EXIT-only oracle streams ---------------------------------
%macro STUB_SM61_UNUSED 1
    align 256
%1:
    K_STUB_SASS
    S_PAD_256_SM61
%endmacro

; Two labels sharing one stub stream (alias pairs, sm70 pattern).
%macro STUB_ALIAS 2
    align 256
%1:
%2:
    K_STUB_SASS
    S_PAD_256_SM61
%endmacro

STUB_SM61_UNUSED k_rmsnorm_quant_q8_batch
STUB_SM61_UNUSED k_quant_q8_batch
STUB_SM61_UNUSED k_swiglu_quant_q8_batch
STUB_SM61_UNUSED k_gemm_imma_q8_0
STUB_SM61_UNUSED k_gemm_imma_64x128_q8_0
STUB_SM61_UNUSED k_gemm_imma_16x16_sk4_q8_0
STUB_SM61_UNUSED k_causal_gqa_hmma_batch
STUB_SM61_UNUSED k_causal_gqa_hmma_batch_f16
STUB_SM61_UNUSED k_causal_gqa_hmma_batch_outf16
STUB_SM61_UNUSED k_causal_gqa_hmma_batch_f16_outf16
STUB_SM61_UNUSED k_gemm_q8_0_hmma_sm70
; alias pairs share one stream (sm70 pattern: adjacent labels)
STUB_ALIAS k_gemm_q4_k_hmma_sm86, k_gemm_q4_k_hmma_64x128
STUB_ALIAS k_gemm_q6_k_hmma_sm86, k_gemm_q6_k_hmma_64x128