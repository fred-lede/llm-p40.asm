; ============================================================================
; kernels_q4k_sm61.asm - SM61 Q4_K/Q6_K family (Task 4, brief Step 3).
; PTX-derived streams (dense/ptx/<name>.ptx), one object pack (sm70 pattern).
; 18 kernels: decode q4k/q6k (+4w, +indexed MoE, +swiglu), Q8_1 quant/rmsnorm/
; dp4a matvec family, batched embed. hmma gemm variants stay EXIT stubs in
; kernels_prefill_sm61.asm (SM61 has no HMMA).
; ============================================================================

%include "sass_q4k_sm61.inc"

; Pad current position up to the next 256-byte boundary with NOP words
; (same pattern as kernels_prefill_sm61.asm / kernels_decode_sm61.asm).
%macro S_PAD_256_Q4K_SM61 0
    %rep 40
        %if (($ - sass_kernels_start) & 255) != 0
            dq 0x50b0000000070f00
        %endif
    %endrep
%endmacro

global k_embed_q4_k

global k_embed_q6_k

global k_matvec_q4_k

global k_matvec_q4_k_4w

global k_matvec_q6_k

global k_matvec_q6_k_4w

global k_matvec_swiglu_q4_k

global k_matvec_q4_k_indexed

global k_matvec_q6_k_indexed

global k_quant_q8_1_vec

global k_rmsnorm_q8_1

global k_matvec_q4_k_q8_1

global k_matvec_q4_k_q8_1_4w

global k_matvec_swiglu_q4_k_q8_1

global k_matvec_q6_k_q8_1

global k_matvec_q6_k_q8_1_4w

global k_embed_batch_q4_k

global k_embed_batch_q6_k


S_PAD_256_Q4K_SM61
k_embed_q4_k:
    K_EMBED_Q4_K_SASS
    S_PAD_256_Q4K_SM61
S_PAD_256_Q4K_SM61
k_embed_q6_k:
    K_EMBED_Q6_K_SASS
    S_PAD_256_Q4K_SM61
S_PAD_256_Q4K_SM61
k_matvec_q4_k:
    K_MATVEC_Q4_K_SASS
    S_PAD_256_Q4K_SM61
S_PAD_256_Q4K_SM61
k_matvec_q4_k_4w:
    K_MATVEC_Q4_K_4W_SASS
    S_PAD_256_Q4K_SM61
S_PAD_256_Q4K_SM61
k_matvec_q6_k:
    K_MATVEC_Q6_K_SASS
    S_PAD_256_Q4K_SM61
S_PAD_256_Q4K_SM61
k_matvec_q6_k_4w:
    K_MATVEC_Q6_K_4W_SASS
    S_PAD_256_Q4K_SM61
S_PAD_256_Q4K_SM61
k_matvec_swiglu_q4_k:
    K_MATVEC_SWIGLU_Q4_K_SASS
    S_PAD_256_Q4K_SM61
S_PAD_256_Q4K_SM61
k_matvec_q4_k_indexed:
    K_MATVEC_Q4_K_INDEXED_SASS
    S_PAD_256_Q4K_SM61
S_PAD_256_Q4K_SM61
k_matvec_q6_k_indexed:
    K_MATVEC_Q6_K_INDEXED_SASS
    S_PAD_256_Q4K_SM61
S_PAD_256_Q4K_SM61
k_quant_q8_1_vec:
    K_QUANT_Q8_1_VEC_SASS
    S_PAD_256_Q4K_SM61
S_PAD_256_Q4K_SM61
k_rmsnorm_q8_1:
    K_RMSNORM_Q8_1_SASS
    S_PAD_256_Q4K_SM61
S_PAD_256_Q4K_SM61
k_matvec_q4_k_q8_1:
    K_MATVEC_Q4_K_Q8_1_SASS
    S_PAD_256_Q4K_SM61
S_PAD_256_Q4K_SM61
k_matvec_q4_k_q8_1_4w:
    K_MATVEC_Q4_K_Q8_1_4W_SASS
    S_PAD_256_Q4K_SM61
S_PAD_256_Q4K_SM61
k_matvec_swiglu_q4_k_q8_1:
    K_MATVEC_SWIGLU_Q4_K_Q8_1_SASS
    S_PAD_256_Q4K_SM61
S_PAD_256_Q4K_SM61
k_matvec_q6_k_q8_1:
    K_MATVEC_Q6_K_Q8_1_SASS
    S_PAD_256_Q4K_SM61
S_PAD_256_Q4K_SM61
k_matvec_q6_k_q8_1_4w:
    K_MATVEC_Q6_K_Q8_1_4W_SASS
    S_PAD_256_Q4K_SM61
S_PAD_256_Q4K_SM61
k_embed_batch_q4_k:
    K_EMBED_BATCH_Q4_K_SASS
    S_PAD_256_Q4K_SM61
S_PAD_256_Q4K_SM61
k_embed_batch_q6_k:
    K_EMBED_BATCH_Q6_K_SASS
    S_PAD_256_Q4K_SM61
