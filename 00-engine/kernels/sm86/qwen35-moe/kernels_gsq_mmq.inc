; ============================================================================
; kernels_gsq_mmq.inc - Tiled SM86 IMMA MMQ prefill kernels for B >= 32.
;
; Tile: BM = 64, BN = 64, BK = 64 (2 sub-blocks of 32 per double-buffered SMEM
; stage), CTA = 256 threads (8 warps = 2x4 warp grid, each warp owns 32x16 =
; 16 FP32 outputs), regs = 128 (max <= R123 -> 2 CTAs/SM), smem_cfg = 17 (64K).
;
; Consumes the exact same 256-element Stream-K plan (args[4]) and J_best / ntj
; column partition as k_gsq_stream_*, preserving bit-exact 0-ULP FP32 scale-group
; and partial-sum accumulation order with llama.cpp-glimmer15 mmq.cuh.
;
; ABI (cbuf0):
;   0x160 (arg  0) u64 Y        ([B, N] f32)
;   0x168 (arg  1) u64 W        (GGUF K-quant blocks or planar Q8 / IQ4_XS)
;   0x170 (arg  2) u64 Q        ([B, K] s8)
;   0x178 (arg  3) u64 D4/DS4   ([B, K/32] f32 or half2)
;   0x180 (arg  4) u64 plan     (Stream-K u32 chunk table)
;   0x188 (arg  5) u32 N        (output rows, multiple of 64)
;   0x190 (arg  6) u32 K        (inner dim, multiple of 256)
;   0x198 (arg  7) u32 pitch    (weight row stride in bytes)
;   0x1a0 (arg  8) u64 gate_va  ([B] f32, used by Q8_0 when flags == 3)
;   0x1a8 (arg  9) u32 flags    (0, or 3 = shared_down sigmoid + residual)
;   0x1b0 (arg 10) u32 J_best   ({80, 96, 112, 128})
;   0x1b8 (arg 11) u32 ntj      (0 = shared sequential plan, else 1..4)
;   0x1c0 (arg 12) u32 B        (batch size >= 32)
;
; Grid: grid_x = (B <= 64 ? 1 : ntj_real * 2), grid_y = N / 64, grid_z = 1.
; ============================================================================

%define MMQ_STG     0x4000
%define MMQ_BOFF    0x1000
%define MMQ_WSC     0x2000
%define MMQ_DX45    0x2400
%define MMQ_SS45    0x2600
%define MMQ_DX8     0x2200
%define MMQ_DX6     0x2800

; Common CTA prologue: compute Stream-K tile (ti, tj), token slice [tok_start, tok_end),
; plan_ptr (R102:R103), persistent scale-loader predicates P2 (tid<64) and P3 (64<=tid<128),
; base pointers (R96:R97 A, R98:R99 B, R100:R101 scales), and stage-0 SMEM offsets (R104..R112).
; Param %1 = format: 13=Q5_K, 12=Q4_K, 14=Q6_K, 2=Q8_0, 4=IQ4_XS.
%macro MMQ_SETUP 1
    S_S2R               R0,   SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R1,   SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R123, SR_CTAID_Y, CTRL_WR(2, 1)     ; bm = ctaid.y
    S_S2R               R3,   SR_LANEID,  CTRL_WR(3, 1)

    ; Zero acc_partial (R64..R79) and acc_total (R80..R95) while S2Rs complete
    %assign _z 64
    %rep 32
        S_MOV_I         _z, F32_ZERO, CTRL_ALU(1)
        %assign _z _z + 1
    %endrep
%if %1 == 14
    ; Q6_K also zeroes 128-elem inner accumulator tmp (R48..R63)
    %assign _z 48
    %rep 16
        S_MOV_I         _z, F32_ZERO, CTRL_ALU(1)
        %assign _z _z + 1
    %endrep
%else
    S_MOV_I             R116, 0x4b400000, CTRL_ALU(1)       ; Magic-Float +1.5*2^23
    S_MOV_I             R117, 0x4b400000, CTRL_ALU(1)
    S_MOV_I             R118, 0x4b400000, CTRL_ALU(1)
    S_MOV_I             R119, 0x4b400000, CTRL_ALU(1)
%endif

    S_MOV_C0            R4, 0x190, CTRL_ALU(1)              ; K
    S_MOV_C0            R5, 0x198, CTRL_ALU(1)              ; pitch
    S_MOV_C0            R6, 0x1b0, CTRL_ALU(1)              ; J_best
    S_MOV_C0            R7, 0x1c0, CTRL_ALU(1)              ; B
    S_SHF_R_U32_I       R114, R4, 6, CTRL_ALU(1)            ; total_steps = K >> 6
    S_MOV_I             R113, 0, CTRL_ALU(4)                ; step_idx = 0

    ; Wait S2R bars 0..3 (mask 15)
    S_SHF_R_U32_I       R8, R1, 1, CTRL_WAIT(15, 1)         ; tj = ctaid.x >> 1
    S_LOP3_I            R9, R1, 1, LOP3_AND, CTRL_ALU(6)    ; sub = ctaid.x & 1
    S_SHL_I             R10, R9, 6, CTRL_ALU(6)             ; sub * 64
    S_IMAD_R            R121, R8, R6, R10, CTRL_ALU(6)      ; tok_start = tj*J_best + sub*64
    S_IADD3_I           R10, R8, 1, RZ, CTRL_ALU(6)         ; tj + 1
    S_IMAD_R            R10, R10, R6, RZ, CTRL_ALU(6)       ; (tj + 1) * J_best
    S_IMIN_U32_R        R10, R10, R7, CTRL_ALU(6)           ; tj_end = min((tj+1)*J_best, B)
    S_IADD3_I           R11, R121, 64, RZ, CTRL_ALU(6)      ; tok_start + 64
    S_IMIN_U32_R        R122, R11, R10, CTRL_ALU(6)         ; tok_end = min(tok_start+64, tj_end)
    S_ISETP_U32_R       CMP_GE, P0, R121, R122, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)

    ; plan_ptr (R102:R103)
    S_MOV_C0            R102, 0x180, CTRL_ALU(1)
    S_MOV_C0            R103, 0x184, CTRL_ALU(1)
    S_MOV_C0            R10,  0x1b8, CTRL_ALU(6)            ; ntj (0 = shared)
    S_ISETP_U32_I       CMP_EQ, P0, R10, 0, CTRL_YLD(13)
    S_BRA               %%plan_ok, PRED_P0, CTRL_ALU(5)
    S_SHF_R_U32_I       R11, R123, 1, CTRL_ALU(6)           ; ti = bm >> 1
    S_IMAD_R            R11, R11, R10, R8, CTRL_ALU(6)      ; ti * ntj + tj
    S_SHF_R_U32_I       R12, R4, 8, CTRL_ALU(6)             ; K / 256
    S_IMAD_R            R11, R11, R12, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R102, R11, 4, R102, CTRL_ALU(6)
%%plan_ok:

    ; Persistent predicates: P2 = (tid < 64), P3 = (64 <= tid < 128)
    S_IADD3_I           R10, R0, -64, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P2, R0,  64, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P3, R10, 64, CTRL_ALU(6)

    ; Cooperative 256-thread load coords: row_ld = tid>>2 (0..63), c = tid&3 (0..3)
    S_SHF_R_U32_I       R8, R0, 2, CTRL_ALU(1)              ; row_ld
    S_LOP3_I            R9, R0, 3, LOP3_AND, CTRL_ALU(6)    ; c
    S_SHF_R_U32_I       R10, R8, 1, CTRL_ALU(6)
    S_LOP3_I            R10, R10, 3, LOP3_AND, CTRL_ALU(6)  ; swiz = (row_ld >> 1) & 3
    S_LOP3_R            R11, R9, R10, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R11, R11, 4, CTRL_ALU(6)
    S_IMAD_I            R105, R8, 64, R11, CTRL_ALU(6)      ; row_ld*64 + c_swiz*16
%if %1 < 12
    ; Planar Q8_0 / IQ4_XS: 16-byte STS.128 for A (same swizzle as B)
    S_MOV_R             R104, R105, CTRL_ALU(1)
    S_IADD3_I           R105, R105, MMQ_BOFF, RZ, CTRL_ALU(6)
%else
    ; K-quants: 8-byte low/high STS.64 for A (high = R104 ^ 0x20)
    S_IADD3_I           R105, R105, MMQ_BOFF, RZ, CTRL_ALU(1)
    S_SHF_R_U32_I       R11, R9, 1, CTRL_ALU(6)
    S_LOP3_R            R11, R11, R10, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R12, R9, 1, LOP3_AND, CTRL_ALU(5)
    S_SHL_I             R11, R11, 4, CTRL_ALU(6)
    S_IMAD_I            R11, R12, 8, R11, CTRL_ALU(6)
    S_IMAD_I            R104, R8, 64, R11, CTRL_ALU(6)
%endif

    ; Global A base (R96:R97) = W + min(bm*64 + row_ld, N - 1)*pitch + c*(16 if planar else 8)
    S_MOV_C0            R96, 0x168, CTRL_ALU(1)
    S_MOV_C0            R97, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R12, 0x188, CTRL_ALU(6)             ; N
    S_IADD3_I           R12, R12, -1, RZ, CTRL_ALU(6)       ; N - 1
    S_IMAD_I            R11, R123, 64, R8, CTRL_ALU(6)
    S_IMIN_U32_R        R11, R11, R12, CTRL_ALU(6)          ; clamp row_ld < N
    S_IMAD_WIDE_U32_R   R96, R11, R5, R96, CTRL_ALU(6)
%if %1 < 12
    S_IMAD_WIDE_U32_I   R96, R9, 16, R96, CTRL_ALU(6)
%else
    S_IMAD_WIDE_U32_I   R96, R9, 8, R96, CTRL_ALU(6)
%endif

    ; Global B base (R98:R99) = Q + min(tok_start + row_ld, tok_end - 1)*K + c*16
    S_MOV_C0            R98, 0x170, CTRL_ALU(1)
    S_MOV_C0            R99, 0x174, CTRL_ALU(1)
    S_IADD3_I           R10, R122, -1, RZ, CTRL_ALU(6)      ; tok_max = tok_end - 1
    S_IADD3_R           R11, R121, R8, RZ, CTRL_ALU(6)      ; tok_start + row_ld
    S_IMIN_U32_R        R11, R11, R10, CTRL_ALU(6)          ; clamped tok_ld
    S_IMAD_WIDE_U32_R   R98, R11, R4, R98, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R98, R9, 16, R98, CTRL_ALU(6)

    ; Global Scale base (R100:R101) & s_st_sc (R106)
    S_BRA               %%sc_p3, PRED_P3, CTRL_ALU(5)
    ; P2 (tid < 64): weight scales/headers
    S_MOV_C0            R100, 0x168, CTRL_ALU(1)
    S_MOV_C0            R101, 0x16c, CTRL_ALU(1)
    S_IMAD_I            R11, R123, 64, R0, CTRL_ALU(6)
    S_IMIN_U32_R        R11, R11, R12, CTRL_ALU(6)          ; clamp row < N (R12 = N - 1)
    S_IMAD_WIDE_U32_R   R100, R11, R5, R100, CTRL_ALU(6)
%if %1 < 12
    S_IMAD_WIDE_U32_I   R100, R4, 1, R100, CTRL_ALU(6)      ; + K (scale plane)
    S_SHL_I             R106, R0, 2, CTRL_ALU(6)            ; tid * 4
%elif %1 == 14
    S_SHL_I             R106, R0, 5, CTRL_ALU(6)            ; tid * 32
%else
    S_SHL_I             R106, R0, 4, CTRL_ALU(6)            ; tid * 16
%endif
    S_IADD3_I           R106, R106, MMQ_WSC, RZ, CTRL_ALU(6)
    S_BRA               %%sc_done, PRED_PT, CTRL_ALU(5)
%%sc_p3:
    ; P3 (64 <= tid < 128): activation scales D4/DS4
    S_MOV_C0            R100, 0x178, CTRL_ALU(1)
    S_MOV_C0            R101, 0x17c, CTRL_ALU(1)
    S_IADD3_I           R11, R0, -64, RZ, CTRL_ALU(6)       ; t_b (0..63)
    S_IADD3_R           R12, R121, R11, RZ, CTRL_ALU(6)     ; tok_start + t_b
    S_IMIN_U32_R        R12, R12, R10, CTRL_ALU(6)          ; clamped tok_sc (R10 = tok_max)
    S_SHF_R_U32_I       R13, R4, 5, CTRL_ALU(6)             ; K / 32
    S_IMAD_R            R12, R12, R13, RZ, CTRL_ALU(6)      ; tok_sc * (K / 32)
    S_IMAD_WIDE_U32_I   R100, R12, 4, R100, CTRL_ALU(6)
    S_SHL_I             R106, R11, 2, CTRL_ALU(6)           ; t_b * 4
%if %1 < 12
    S_IADD3_I           R106, R106, MMQ_DX8, RZ, CTRL_ALU(6)
%elif %1 == 14
    S_IADD3_I           R106, R106, MMQ_DX6, RZ, CTRL_ALU(6)
%else
    S_IADD3_I           R106, R106, MMQ_DX45, RZ, CTRL_ALU(6)
%endif
%%sc_done:

    ; Warp coords (2x4 grid): warp_m = warp>>2 (0..1), warp_n = warp&3 (0..3)
    S_SHF_R_U32_I       R14, R0, 5, CTRL_ALU(6)
    S_SHF_R_U32_I       R15, R14, 2, CTRL_ALU(1)            ; warp_m (0..1)
    S_LOP3_I            R16, R14, 3, LOP3_AND, CTRL_ALU(6)  ; warp_n (0..3)

    ; LDSM A offsets (Stage 0): r_a = lane&15, h_a = lane>>4
    S_LOP3_I            R17, R3, 15, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R18, R3, 4, CTRL_ALU(6)
    S_SHF_R_U32_I       R19, R17, 1, CTRL_ALU(6)
    S_LOP3_I            R19, R19, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R19, R18, R19, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R19, R19, 4, CTRL_ALU(6)
    S_IMAD_I            R19, R17, 64, R19, CTRL_ALU(6)
    S_IMAD_I            R107, R15, 0x800, R19, CTRL_ALU(6)  ; s_ldsm_a_k0
    S_LOP3_I            R108, R107, 0x20, LOP3_XOR, CTRL_ALU(2)

    ; LDSM B offsets (Stage 0): r_b = (lane&7) + (lane>>4)*8, h_b = (lane>>3)&1
    ; Each warp_n owns 16 tokens = 16 * 64 B = 0x400 B
    S_LOP3_I            R17, R3, 7, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R3, 3, CTRL_ALU(6)
    S_IMAD_I            R17, R18, 8, R17, CTRL_ALU(1)
    S_LOP3_I            R19, R19, 1, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R20, R17, 1, CTRL_ALU(6)
    S_LOP3_I            R20, R20, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R20, R19, R20, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R20, R20, 4, CTRL_ALU(6)
    S_IMAD_I            R20, R17, 64, R20, CTRL_ALU(6)
    S_IMAD_I            R109, R16, 0x400, R20, CTRL_ALU(6)
    S_IADD3_I           R109, R109, MMQ_BOFF, RZ, CTRL_ALU(6)
    S_LOP3_I            R110, R109, 0x20, LOP3_XOR, CTRL_ALU(2)

    ; Scale LDS offsets: g = lane>>2 (0..7), t = lane&3 (0..3)
    S_SHF_R_U32_I       R17, R3, 2, CTRL_ALU(1)             ; g
    S_LOP3_I            R18, R3, 3, LOP3_AND, CTRL_ALU(6)   ; t
    S_IMAD_I            R111, R15, 32, R17, CTRL_ALU(6)     ; warp_m*32 + g
%if %1 < 12
    S_SHL_I             R111, R111, 2, CTRL_ALU(6)          ; * 4 B
%elif %1 == 14
    S_SHL_I             R111, R111, 5, CTRL_ALU(6)          ; * 32 B
%else
    S_SHL_I             R111, R111, 4, CTRL_ALU(6)          ; * 16 B
%endif
    S_IADD3_I           R111, R111, MMQ_WSC, RZ, CTRL_ALU(6)
    S_SHL_I             R18, R18, 1, CTRL_ALU(6)            ; 2 * t
    S_IMAD_I            R112, R16, 16, R18, CTRL_ALU(6)     ; warp_n*16 + 2*t
    S_SHL_I             R112, R112, 2, CTRL_ALU(6)          ; * 4 B
%if %1 < 12
    S_IADD3_I           R112, R112, MMQ_DX8, RZ, CTRL_ALU(6)
%elif %1 == 14
    S_IADD3_I           R112, R112, MMQ_DX6, RZ, CTRL_ALU(6)
%else
    S_IADD3_I           R112, R112, MMQ_DX45, RZ, CTRL_ALU(6)
%endif
%endmacro

; Shared P3 (DS4 half2) + P2 (Q4_K / Q5_K 6-bit scales -> half2 round) store.
; Assumes bar 0/1/4 already waited, P0 = (j>=2), P1 = (j odd), R40..R43 loaded.
; Ends by waiting RD bar 5 for all STS in the caller + this macro.
%macro MMQ_Q45_SCALES_STORE 0
    ; P3: unpack DS4 half2(dx, ss) for sub-blocks 0 and 1 -> smem_dx, smem_ss
    S_F16_TO_F32_H0     R4, R40, CTRL_ALU(1), PRED_P3       ; dx0
    S_F16_TO_F32_H1     R5, R40, CTRL_ALU(1), PRED_P3       ; ss0
    S_F16_TO_F32_H0     R6, R41, CTRL_ALU(1), PRED_P3       ; dx1
    S_F16_TO_F32_H1     R7, R41, CTRL_ALU(6), PRED_P3       ; ss1
    S_STS               R106, 0x000, R4, CTRL_RD(5, 1), PRED_P3
    S_STS               R106, 0x100, R6, CTRL_RD(5, 1), PRED_P3
    S_STS               R106, 0x200, R5, CTRL_RD(5, 1), PRED_P3
    S_STS               R106, 0x300, R7, CTRL_RD(5, 1), PRED_P3

    ; P2: unpack 6-bit (sc0, m0, sc1, m1) from R41..R43 and round through half2
    S_SHF_R_U32_I       R12, R41, 2, CTRL_ALU(1), PRED_P2
    S_SHF_R_U32_I       R13, R42, 2, CTRL_ALU(1), PRED_P2
    S_SHF_R_U32_I       R8,  R43, 4, CTRL_ALU(1), PRED_P2
    S_LOP3_I            R15, R41, 0x3f3f3f3f, LOP3_AND, CTRL_ALU(1), PRED_P2
    S_LOP3_I            R9,  R42, 0x3f3f3f3f, LOP3_AND, CTRL_ALU(2), PRED_P2
    S_LOP3_I            R12, R12, 0x30303030, LOP3_AND, CTRL_ALU(1), PRED_P2
    S_LOP3_I            R13, R13, 0x30303030, LOP3_AND, CTRL_ALU(5), PRED_P2
    S_LOP3_3I           R12, R43, 0x0f0f0f0f, R12, LOP3_AB_OR_C, CTRL_ALU(1), PRED_P2
    S_LOP3_3I           R13, R8,  0x0f0f0f0f, R13, LOP3_AB_OR_C, CTRL_ALU(5), PRED_P2
    S_MOV_R             R15, R12, CTRL_ALU(1), PRED_P0
    S_MOV_R             R9,  R13, CTRL_ALU(6), PRED_P0
    S_PRMT_I            R10, R15, 0x5410, R9, CTRL_ALU(1), PRED_NP1
    S_PRMT_I            R10, R15, 0x7632, R9, CTRL_ALU(6), PRED_P1
    ; R10 bytes: b0=sc0, b1=sc1, b2=m0, b3=m1
    S_F16_TO_F32_H0     R6, R40, CTRL_ALU(1), PRED_P2       ; d
    S_F16_TO_F32_H1     R7, R40, CTRL_ALU(1), PRED_P2       ; dmin
    S_PRMT_I            R8,  R10, 0x4440, RZ, CTRL_ALU(1), PRED_P2  ; sc0
    S_PRMT_I            R9,  R10, 0x4442, RZ, CTRL_ALU(1), PRED_P2  ; m0
    S_PRMT_I            R11, R10, 0x4443, RZ, CTRL_ALU(1), PRED_P2  ; m1
    S_PRMT_I            R10, R10, 0x4441, RZ, CTRL_ALU(6), PRED_P2  ; sc1
    S_I2F_S32           R8,  R8,  CTRL_ALU(1), PRED_P2
    S_I2F_S32           R9,  R9,  CTRL_ALU(1), PRED_P2
    S_I2F_S32           R10, R10, CTRL_ALU(1), PRED_P2
    S_I2F_S32           R11, R11, CTRL_ALU(6), PRED_P2
    S_FMUL_R            R8,  R8,  R6, CTRL_ALU(1), PRED_P2  ; d * sc0
    S_FMUL_R            R9,  R9,  R7, CTRL_ALU(1), PRED_P2  ; dmin * m0
    S_FMUL_R            R10, R10, R6, CTRL_ALU(1), PRED_P2  ; d * sc1
    S_FMUL_R            R11, R11, R7, CTRL_ALU(6), PRED_P2  ; dmin * m1
    S_F32_TO_F16_PACK   R12, R9,  R8,  CTRL_ALU(1), PRED_P2
    S_F32_TO_F16_PACK   R13, R11, R10, CTRL_ALU(6), PRED_P2
    S_F16_TO_F32_H0     R8,  R12, CTRL_ALU(1), PRED_P2      ; sw0
    S_F16_TO_F32_H1     R9,  R12, CTRL_ALU(1), PRED_P2      ; mw0
    S_F16_TO_F32_H0     R10, R13, CTRL_ALU(1), PRED_P2      ; sw1
    S_F16_TO_F32_H1     R11, R13, CTRL_ALU(6), PRED_P2      ; mw1
    S_LOP3_I            R9,  R9,  0x80000000, LOP3_XOR, CTRL_ALU(1), PRED_P2  ; -mw0
    S_LOP3_I            R11, R11, 0x80000000, LOP3_XOR, CTRL_ALU(6), PRED_P2  ; -mw1
    S_STS_128           R106, 0, R8, CTRL_RD(5, 2), PRED_P2 ; {sw0, -mw0, sw1, -mw1}
    S_NOP               CTRL_WAIT(32, 1)                    ; wait all STS RD bar 5
%endmacro

; ----------------------------------------------------------------------------
; Q5_K Prefetch / Store
; ----------------------------------------------------------------------------
; Prefetch step (R18 = target_chunk, R19 = target_j in 0..3) into R32..R43.
; Clobbers R17, R20..R31 (RD bar 4 protects R22..R31 until LDG issues complete).
%macro MMQ_Q5K_PREFETCH 0
    S_SHL_I             R17, R18, 2, CTRL_ALU(6)
    S_IADD3_R           R17, R17, R19, RZ, CTRL_ALU(1)      ; s_64 = 4*chunk + j
    S_IMAD_I            R20, R18, 176, RZ, CTRL_ALU(6)      ; blk_off = chunk * 176
    S_IMAD_I            R21, R19, 32, R20, CTRL_ALU(6)      ; qs_off = blk_off + 32*j
    S_IMAD_WIDE_U32_I   R22, R21, 1, R96,  CTRL_ALU(1)      ; qs ptr
    S_IMAD_WIDE_U32_I   R24, R20, 1, R96,  CTRL_ALU(1)      ; qh ptr
    S_IMAD_WIDE_U32_I   R26, R17, 64, R98, CTRL_ALU(1)      ; B ptr
    S_IMAD_WIDE_U32_I   R28, R20, 1, R100, CTRL_ALU(1)      ; P2 header ptr
    S_IMAD_WIDE_U32_I   R30, R17, 8, R100, CTRL_ALU(6)      ; P3 DS4 ptr
    S_LDG_E_64          R32, R22, 48, CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_64          R34, R24, 16, CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_128         R36, R26, 0,  CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_128         R40, R28, 0,  CTRL_WR_RD_WAIT(1, 4, 0, 1), PRED_P2
    S_LDG_E_64          R40, R30, 0,  CTRL_WR_RD_WAIT(1, 4, 0, 2), PRED_P3
%endmacro

; Unpack prefetched R32..R43 for step j = (R113 & 3) into write SMEM stage.
; Preserves P2, P3, R64..R123. Clobbers R0..R15, P0, P1.
%macro MMQ_Q5K_STORE 0
    S_LOP3_I            R10, R113, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R11, R113, 2, LOP3_AND, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P1, R10, 0, CTRL_ALU(1)     ; P1 = j odd
    S_ISETP_U32_I       CMP_NE, P0, R11, 0, CTRL_YLD(13)    ; P0 = j >= 2 (>=13c pred latency)
    S_NOP               CTRL_WAIT(19, 1)                    ; wait bar 0, 1, 4
    S_STS_128           R105, 0, R36, CTRL_RD(5, 1)
    S_SHF_R_U32_I       R34, R34, 4, CTRL_ALU(1), PRED_P0
    S_SHF_R_U32_I       R35, R35, 4, CTRL_ALU(1), PRED_P0
    S_LOP3_I            R4, R32, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R5, R33, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R6, R32, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R7, R33, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R34, R34, 2, CTRL_ALU(1), PRED_P1
    S_SHF_R_U32_I       R35, R35, 2, CTRL_ALU(1), PRED_P1
    S_LOP3_I            R14, R104, 0x20, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R6, R6, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R7, R7, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R0, R34, 0x01010101, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R1, R35, 0x01010101, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R2, R34, 0x02020202, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R3, R35, 0x02020202, LOP3_AND, CTRL_ALU(4)
    S_IMAD_I            R0, R0, 16, R4, CTRL_ALU(1)
    S_IMAD_I            R1, R1, 16, R5, CTRL_ALU(1)
    S_IMAD_I            R2, R2, 8,  R6, CTRL_ALU(1)
    S_IMAD_I            R3, R3, 8,  R7, CTRL_ALU(6)
    S_STS_64            R104, 0, R0, CTRL_RD(5, 1)
    S_STS_64            R14,  0, R2, CTRL_RD(5, 1)
    MMQ_Q45_SCALES_STORE
%endmacro

; ----------------------------------------------------------------------------
; Q4_K Prefetch / Store (144-byte GGUF blocks, shares MMQ_Q45_SUBSTEP)
; ----------------------------------------------------------------------------
%macro MMQ_Q4K_PREFETCH 0
    S_SHL_I             R17, R18, 2, CTRL_ALU(6)
    S_IADD3_R           R17, R17, R19, RZ, CTRL_ALU(1)      ; s_64 = 4*chunk + j
    S_IMAD_I            R20, R18, 144, RZ, CTRL_ALU(6)      ; blk_off = chunk * 144
    S_IMAD_I            R21, R19, 32, R20, CTRL_ALU(6)      ; qs_off = blk_off + 32*j
    S_IMAD_WIDE_U32_I   R22, R21, 1, R96,  CTRL_ALU(1)      ; qs ptr
    S_IMAD_WIDE_U32_I   R26, R17, 64, R98, CTRL_ALU(1)      ; B ptr
    S_IMAD_WIDE_U32_I   R28, R20, 1, R100, CTRL_ALU(1)      ; P2 header ptr
    S_IMAD_WIDE_U32_I   R30, R17, 8, R100, CTRL_ALU(6)      ; P3 DS4 ptr
    S_LDG_E_64          R32, R22, 16, CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_128         R36, R26, 0,  CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_128         R40, R28, 0,  CTRL_WR_RD_WAIT(1, 4, 0, 1), PRED_P2
    S_LDG_E_64          R40, R30, 0,  CTRL_WR_RD_WAIT(1, 4, 0, 2), PRED_P3
%endmacro

%macro MMQ_Q4K_STORE 0
    S_LOP3_I            R10, R113, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R11, R113, 2, LOP3_AND, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P1, R10, 0, CTRL_ALU(1)     ; P1 = j odd
    S_ISETP_U32_I       CMP_NE, P0, R11, 0, CTRL_YLD(13)    ; P0 = j >= 2
    S_NOP               CTRL_WAIT(19, 1)                    ; wait bar 0, 1, 4
    S_STS_128           R105, 0, R36, CTRL_RD(5, 1)
    S_LOP3_I            R0, R32, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R1, R33, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R2, R32, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R3, R33, 4, CTRL_ALU(1)
    S_LOP3_I            R14, R104, 0x20, LOP3_XOR, CTRL_ALU(4)
    S_LOP3_I            R2, R2, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R3, R3, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(6)
    S_STS_64            R104, 0, R0, CTRL_RD(5, 1)
    S_STS_64            R14,  0, R2, CTRL_RD(5, 1)
    MMQ_Q45_SCALES_STORE
%endmacro

; ----------------------------------------------------------------------------
; Q8_0 & IQ4_XS Prefetch / Store / Substep (planar s8 weights + D4 f32 scales)
; ----------------------------------------------------------------------------
%macro MMQ_Q8_PREFETCH 0
    S_SHL_I             R17, R18, 2, CTRL_ALU(6)
    S_IADD3_R           R17, R17, R19, RZ, CTRL_ALU(6)      ; s_64 = 4*chunk + j
    S_IMAD_WIDE_U32_I   R22, R17, 64, R96,  CTRL_ALU(1)     ; A s8 ptr
    S_IMAD_WIDE_U32_I   R26, R17, 64, R98,  CTRL_ALU(1)     ; B s8 ptr
    S_IMAD_WIDE_U32_I   R28, R17, 4,  R100, CTRL_ALU(1)     ; P2 fp16x2 ptr
    S_IMAD_WIDE_U32_I   R30, R17, 8,  R100, CTRL_ALU(6)     ; P3 D4 f32x2 ptr
    S_LDG_E_128         R32, R22, 0, CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_128         R36, R26, 0, CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E             R40, R28, 0, CTRL_WR_RD_WAIT(1, 4, 0, 1), PRED_P2
    S_LDG_E_64          R40, R30, 0, CTRL_WR_RD_WAIT(1, 4, 0, 2), PRED_P3
%endmacro

%macro MMQ_Q8_STORE 0
    S_NOP               CTRL_WAIT(19, 1)                    ; wait bar 0, 1, 4
    S_STS_128           R104, 0, R32, CTRL_RD(5, 1)
    S_STS_128           R105, 0, R36, CTRL_RD(5, 1)
    S_F16_TO_F32_H0     R0, R40, CTRL_ALU(1), PRED_P2
    S_F16_TO_F32_H1     R1, R40, CTRL_ALU(6), PRED_P2
    S_STS               R106, 0x000, R0,  CTRL_RD(5, 1), PRED_P2
    S_STS               R106, 0x100, R1,  CTRL_RD(5, 1), PRED_P2
    S_STS               R106, 0x000, R40, CTRL_RD(5, 1), PRED_P3
    S_STS               R106, 0x100, R41, CTRL_RD(5, 2), PRED_P3
    S_NOP               CTRL_WAIT(32, 1)                    ; wait all STS RD bar 5
%endmacro

%macro MMQ_XS_PREFETCH 0
    S_SHL_I             R17, R18, 2, CTRL_ALU(6)
    S_IADD3_R           R17, R17, R19, RZ, CTRL_ALU(6)      ; s_64 = 4*chunk + j
    S_IMAD_WIDE_U32_I   R22, R17, 64, R96,  CTRL_ALU(1)     ; A s8 ptr
    S_IMAD_WIDE_U32_I   R26, R17, 64, R98,  CTRL_ALU(1)     ; B s8 ptr
    S_IMAD_WIDE_U32_I   R28, R17, 8,  R100, CTRL_ALU(1)     ; P2 half2(ls,d)x2 ptr
    S_IMAD_WIDE_U32_I   R30, R17, 8,  R100, CTRL_ALU(6)     ; P3 D4 f32x2 ptr
    S_LDG_E_128         R32, R22, 0, CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_128         R36, R26, 0, CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_64          R40, R28, 0, CTRL_WR_RD_WAIT(1, 4, 0, 1), PRED_P2
    S_LDG_E_64          R40, R30, 0, CTRL_WR_RD_WAIT(1, 4, 0, 2), PRED_P3
%endmacro

%macro MMQ_XS_STORE 0
    S_NOP               CTRL_WAIT(19, 1)                    ; wait bar 0, 1, 4
    S_STS_128           R104, 0, R32, CTRL_RD(5, 1)
    S_STS_128           R105, 0, R36, CTRL_RD(5, 1)
    S_F16_TO_F32_H0     R0, R40, CTRL_ALU(1), PRED_P2       ; ls0
    S_F16_TO_F32_H1     R1, R40, CTRL_ALU(1), PRED_P2       ; d_blk0
    S_F16_TO_F32_H0     R2, R41, CTRL_ALU(1), PRED_P2       ; ls1
    S_F16_TO_F32_H1     R3, R41, CTRL_ALU(6), PRED_P2       ; d_blk1
    S_FMUL_R            R0, R0, R1, CTRL_ALU(1), PRED_P2    ; sw0 = ls0 * d_blk0
    S_FMUL_R            R2, R2, R3, CTRL_ALU(6), PRED_P2    ; sw1 = ls1 * d_blk1
    S_STS               R106, 0x000, R0,  CTRL_RD(5, 1), PRED_P2
    S_STS               R106, 0x100, R2,  CTRL_RD(5, 1), PRED_P2
    S_STS               R106, 0x000, R40, CTRL_RD(5, 1), PRED_P3
    S_STS               R106, 0x100, R41, CTRL_RD(5, 2), PRED_P3
    S_NOP               CTRL_WAIT(32, 1)                    ; wait all STS RD bar 5
%endmacro

; Exact 0-ULP Q8_0 / IQ4_XS sub-step: acc = FFMA(FMUL(float(idot), sw), dx, acc)
%macro MMQ_Q8_SUBSTEP 1
%if %1 == 0
    S_LDSM_16_M88_4     R0, R107, 0x000, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R4, R107, 0x400, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R8, R109, 0x000, CTRL_WR(2, 1)
%endif
    S_LDS               R48, R111, (0x100*%1 + 0),  CTRL_WR(3, 1)
    S_LDS               R49, R111, (0x100*%1 + 32), CTRL_WR(3, 1)
    S_LDS               R50, R111, (0x100*%1 + 64), CTRL_WR(3, 1)
    S_LDS               R51, R111, (0x100*%1 + 96), CTRL_WR(3, 1)
    S_LDS_64            R56, R112, (0x100*%1 + 0),  CTRL_WR(3, 1)
    S_LDS_64            R58, R112, (0x100*%1 + 32), CTRL_WR(3, 2)

    S_IMMA_16832_S8     R16, R0, R8,  R116, CTRL_WAIT(20, 1)
    S_IMMA_16832_S8     R20, R0, R10, R116, CTRL_WR(5, 1)
    S_IMMA_16832_S8     R24, R4, R8,  R116, CTRL_ALU(1)
    S_IMMA_16832_S8     R28, R4, R10, R116, CTRL_WR(4, 2)

    ; Wait bar 3 (scales = 8) + bar 5 (IMMA 0, 1 = 32) = mask 40
    S_FADD_I            R16, R16, 0xcb400000, CTRL_WAIT(40, 1)
    %assign _k 1
    %rep 7
        S_FADD_I        (16 + _k), (16 + _k), 0xcb400000, CTRL_ALU(1)
        %assign _k _k + 1
    %endrep
    S_FMUL_R            R16, R16, R48, CTRL_ALU(1)
    S_FMUL_R            R17, R17, R48, CTRL_ALU(1)
    S_FMUL_R            R18, R18, R49, CTRL_ALU(1)
    S_FMUL_R            R19, R19, R49, CTRL_ALU(1)
    S_FMUL_R            R20, R20, R48, CTRL_ALU(1)
    S_FMUL_R            R21, R21, R48, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R49, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R49, CTRL_ALU(1)
    S_FFMA_R            R64, R16, R56, R64, CTRL_ALU(1)
    S_FFMA_R            R65, R17, R57, R65, CTRL_ALU(1)
    S_FFMA_R            R66, R18, R56, R66, CTRL_ALU(1)
    S_FFMA_R            R67, R19, R57, R67, CTRL_ALU(1)
    S_FFMA_R            R68, R20, R58, R68, CTRL_ALU(1)
    S_FFMA_R            R69, R21, R59, R69, CTRL_ALU(1)
    S_FFMA_R            R70, R22, R58, R70, CTRL_ALU(1)
    S_FFMA_R            R71, R23, R59, R71, CTRL_ALU(1)

%if %1 == 0
    S_LDSM_16_M88_4     R0, R108, 0x000, CTRL_WR_WAIT(2, 16, 1)
    S_LDSM_16_M88_4     R4, R108, 0x400, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R8, R110, 0x000, CTRL_WR(2, 1)
    S_FADD_I            R24, R24, 0xcb400000, CTRL_ALU(1)
%else
    S_FADD_I            R24, R24, 0xcb400000, CTRL_WAIT(16, 1)
%endif
    %assign _k 9
    %rep 7
        S_FADD_I        (16 + _k), (16 + _k), 0xcb400000, CTRL_ALU(1)
        %assign _k _k + 1
    %endrep
    S_FMUL_R            R24, R24, R50, CTRL_ALU(1)
    S_FMUL_R            R25, R25, R50, CTRL_ALU(1)
    S_FMUL_R            R26, R26, R51, CTRL_ALU(1)
    S_FMUL_R            R27, R27, R51, CTRL_ALU(1)
    S_FMUL_R            R28, R28, R50, CTRL_ALU(1)
    S_FMUL_R            R29, R29, R50, CTRL_ALU(1)
    S_FMUL_R            R30, R30, R51, CTRL_ALU(1)
    S_FMUL_R            R31, R31, R51, CTRL_ALU(1)
    S_FFMA_R            R72, R24, R56, R72, CTRL_ALU(1)
    S_FFMA_R            R73, R25, R57, R73, CTRL_ALU(1)
    S_FFMA_R            R74, R26, R56, R74, CTRL_ALU(1)
    S_FFMA_R            R75, R27, R57, R75, CTRL_ALU(1)
    S_FFMA_R            R76, R28, R58, R76, CTRL_ALU(1)
    S_FFMA_R            R77, R29, R59, R77, CTRL_ALU(1)
    S_FFMA_R            R78, R30, R58, R78, CTRL_ALU(1)
    S_FFMA_R            R79, R31, R59, R79, CTRL_ALU(1)
%endmacro

; ----------------------------------------------------------------------------
; Q6_K Prefetch / Store / Substep / Fold128 (210-byte blocks, IMMA.16816.S8)
; ----------------------------------------------------------------------------
; All 6 LDG address pairs (R20..R31) are disjoint and protected by RD bar 4.
; Prefetch payload uses R32..R47:
;   R32..R34 = ql_lo (3x aligned u32), R35 = P2 u16 d
;   R36..R39 = Q (LDG.E.128),          R40..R42 = ql_hi (3x aligned u32)
;   R43..R45 = qh (3x aligned u32),    R46..R47 = P2 2x u16 sc / P3 f32x2 dx
%macro MMQ_Q6K_PREFETCH 0
    S_SHL_I             R17, R18, 2, CTRL_ALU(6)
    S_IADD3_R           R17, R17, R19, RZ, CTRL_ALU(1)      ; s_64 = 4*chunk + j
    S_IMAD_I            R20, R18, 210, RZ, CTRL_ALU(6)      ; blk_off = chunk * 210
    S_SHF_R_U32_I       R21, R19, 1, CTRL_ALU(6)            ; half = j >> 1
    S_SHL_I             R16, R21, 6, CTRL_ALU(6)            ; half * 64
    S_IADD3_R           R16, R16, R20, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R24, R16, 1, R96, CTRL_ALU(6)       ; ql_lo ptr (2B aligned)
    S_LOP3_I            R24, R24, 0xfffffffc, LOP3_AND, CTRL_ALU(1)
    S_SHL_I             R16, R21, 5, CTRL_ALU(6)            ; half * 32
    S_IADD3_R           R16, R16, R20, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R22, R16, 1, R96, CTRL_ALU(6)       ; qh base ptr (2B aligned)
    S_LOP3_I            R22, R22, 0xfffffffc, LOP3_AND, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R26, R17, 64, R98,  CTRL_ALU(1)     ; B ptr
    S_IMAD_WIDE_U32_I   R28, R20, 1,  R100, CTRL_ALU(1)     ; P2 d base (+208)
    S_IMAD_WIDE_U32_I   R30, R17, 8,  R100, CTRL_ALU(1)     ; P3 D4 ptr
    S_IMAD_I            R16, R19, 4,  R20,  CTRL_ALU(6)     ; blk_off + 4*j
    S_IMAD_WIDE_U32_I   R20, R16, 1,  R100, CTRL_ALU(6)     ; P2 sc base (+192, +194)

    S_LDG_E             R32, R24, 0,   CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E             R33, R24, 4,   CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E             R34, R24, 8,   CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E             R40, R24, 32,  CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E             R41, R24, 36,  CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E             R42, R24, 40,  CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E             R43, R22, 128, CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E             R44, R22, 132, CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E             R45, R22, 136, CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_128         R36, R26, 0,   CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_U16         R35, R28, 208, CTRL_WR_RD_WAIT(1, 4, 0, 1), PRED_P2
    S_LDG_E_U16         R46, R20, 192, CTRL_WR_RD_WAIT(1, 4, 0, 1), PRED_P2
    S_LDG_E_U16         R47, R20, 194, CTRL_WR_RD_WAIT(1, 4, 0, 1), PRED_P2
    S_LDG_E_64          R46, R30, 0,   CTRL_WR_RD_WAIT(1, 4, 0, 2), PRED_P3
%endmacro

%macro MMQ_Q6K_STORE 0
    S_LOP3_I            R10, R115, 127, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R10, R10, 210, R96, CTRL_ALU(6)
    S_LOP3_I            R10, R10, 2, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R11, R113, 1, LOP3_AND, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_NE, P0, R10, 0, CTRL_ALU(1)     ; P0 = 2-byte misaligned
    S_ISETP_U32_I       CMP_NE, P1, R11, 0, CTRL_YLD(13)    ; P1 = j odd (shift 4)
    S_NOP               CTRL_WAIT(19, 1)                    ; wait bar 0, 1, 4

    S_STS_128           R105, 0, R36, CTRL_RD(5, 1)

    ; Align ql_lo (R32:R33), ql_hi (R40:R41), qh (R43:R44) if block address % 4 == 2
    S_PRMT_I            R32, R32, 0x5432, R33, CTRL_ALU(1), PRED_P0
    S_PRMT_I            R33, R33, 0x5432, R34, CTRL_ALU(1), PRED_P0
    S_PRMT_I            R40, R40, 0x5432, R41, CTRL_ALU(1), PRED_P0
    S_PRMT_I            R41, R41, 0x5432, R42, CTRL_ALU(1), PRED_P0
    S_PRMT_I            R43, R43, 0x5432, R44, CTRL_ALU(1), PRED_P0
    S_PRMT_I            R44, R44, 0x5432, R45, CTRL_ALU(6), PRED_P0

    ; Select upper nibbles / upper 4 bits of qh when j is odd (sub-blocks 2,3 or 6,7)
    S_SHF_R_U32_I       R32, R32, 4, CTRL_ALU(1), PRED_P1
    S_SHF_R_U32_I       R33, R33, 4, CTRL_ALU(1), PRED_P1
    S_SHF_R_U32_I       R40, R40, 4, CTRL_ALU(1), PRED_P1
    S_SHF_R_U32_I       R41, R41, 4, CTRL_ALU(1), PRED_P1
    S_SHF_R_U32_I       R43, R43, 4, CTRL_ALU(1), PRED_P1
    S_SHF_R_U32_I       R44, R44, 4, CTRL_ALU(6), PRED_P1

    ; Unpack sb_lo = (ql_lo & 0x0f) | ((qh & 0x03) << 4) - 32 -> R0:R1
    S_LOP3_I            R4, R32, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R5, R33, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R6, R43, 0x03030303, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R7, R44, 0x03030303, LOP3_AND, CTRL_ALU(5)
    S_IMAD_I            R0, R6, 16, R4, CTRL_ALU(1)
    S_IMAD_I            R1, R7, 16, R5, CTRL_ALU(6)
    S_LOP3_I            R0, R0, 0x80808080, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R1, R1, 0x80808080, LOP3_OR, CTRL_ALU(6)
    S_IADD3_I           R0, R0, -0x20202020, RZ, CTRL_ALU(1)
    S_IADD3_I           R1, R1, -0x20202020, RZ, CTRL_ALU(6)
    S_LOP3_I            R0, R0, 0x80808080, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R1, R1, 0x80808080, LOP3_XOR, CTRL_ALU(6)
    S_STS_64            R104, 0, R0, CTRL_RD(5, 1)

    ; Unpack sb_hi = (ql_hi & 0x0f) | (((qh >> 2) & 0x03) << 4) - 32 -> R2:R3
    S_LOP3_I            R4, R40, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R5, R41, 0x0f0f0f0f, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R6, R43, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R7, R44, 2, CTRL_ALU(1)
    S_LOP3_I            R14, R104, 0x20, LOP3_XOR, CTRL_ALU(4)
    S_LOP3_I            R6, R6, 0x03030303, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R7, R7, 0x03030303, LOP3_AND, CTRL_ALU(5)
    S_IMAD_I            R2, R6, 16, R4, CTRL_ALU(1)
    S_IMAD_I            R3, R7, 16, R5, CTRL_ALU(6)
    S_LOP3_I            R2, R2, 0x80808080, LOP3_OR, CTRL_ALU(1)
    S_LOP3_I            R3, R3, 0x80808080, LOP3_OR, CTRL_ALU(6)
    S_IADD3_I           R2, R2, -0x20202020, RZ, CTRL_ALU(1)
    S_IADD3_I           R3, R3, -0x20202020, RZ, CTRL_ALU(6)
    S_LOP3_I            R2, R2, 0x80808080, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R3, R3, 0x80808080, LOP3_XOR, CTRL_ALU(6)
    S_STS_64            R14, 0, R2, CTRL_RD(5, 1)

    ; P2: sign-extend 4x s8 scales -> R8..R11 + f32 d -> R12 (disjoint from R0..R3, R14!)
    S_PRMT_I            R8,  R46, 0x8880, RZ, CTRL_ALU(1), PRED_P2
    S_PRMT_I            R9,  R46, 0x9991, RZ, CTRL_ALU(1), PRED_P2
    S_PRMT_I            R10, R47, 0x8880, RZ, CTRL_ALU(1), PRED_P2
    S_PRMT_I            R11, R47, 0x9991, RZ, CTRL_ALU(1), PRED_P2
    S_F16_TO_F32_H0     R12, R35, CTRL_ALU(6), PRED_P2
    S_STS_128           R106, 0,  R8,  CTRL_RD(5, 1), PRED_P2
    S_STS               R106, 16, R12, CTRL_RD(5, 1), PRED_P2
    S_STS               R106, 0x000, R46, CTRL_RD(5, 1), PRED_P3
    S_STS               R106, 0x100, R47, CTRL_RD(5, 2), PRED_P3
    S_NOP               CTRL_WAIT(32, 1)                    ; wait all STS RD bar 5
%endmacro

; Safe Q6_K 16-elem half-block IMMA group: A (%1 = R0 or R4) x B (R8..R11) -> tmp (%2 = 48 or 56)
; %3 = wait mask on first IMMA (20 on substep 0 group 0, 4 on substep 1 group 0, 0 on group 1)
%macro MMQ_Q6K_GROUP_SAFE 3
    S_IMMA_16816_S8     R16, (%1 + 0), R8,  RZ, CTRL_WAIT(%3, 1)
    S_IMMA_16816_S8     R20, (%1 + 2), R9,  RZ, CTRL_WR(5, 1)
    S_IMMA_16816_S8     R24, (%1 + 0), R10, RZ, CTRL_ALU(1)
    S_IMMA_16816_S8     R28, (%1 + 2), R11, RZ, CTRL_WR(4, 2)

    ; Wait bar 3 (scales = 8) + bar 5 (IMMA 0,1 = 32) = 40
    S_IMAD_R            R16, R16, R12, RZ, CTRL_WAIT(40, 1)
    S_IMAD_R            R17, R17, R12, RZ, CTRL_ALU(1)
    S_IMAD_R            R18, R18, R14, RZ, CTRL_ALU(1)
    S_IMAD_R            R19, R19, R14, RZ, CTRL_ALU(1)
    ; Wait bar 4 (IMMA 2,3 = 16) before reading R24..R31 and before I2F reuses bars 2..5
    S_IMAD_R            R24, R24, R12, RZ, CTRL_WAIT(16, 1)
    S_IMAD_R            R25, R25, R12, RZ, CTRL_ALU(1)
    S_IMAD_R            R26, R26, R14, RZ, CTRL_ALU(1)
    S_IMAD_R            R27, R27, R14, RZ, CTRL_ALU(1)
    S_IMAD_R            R16, R20, R13, R16, CTRL_ALU(1)
    S_IMAD_R            R17, R21, R13, R17, CTRL_ALU(1)
    S_IMAD_R            R18, R22, R15, R18, CTRL_ALU(1)
    S_IMAD_R            R19, R23, R15, R19, CTRL_ALU(1)
    S_IMAD_R            R24, R28, R13, R24, CTRL_ALU(1)
    S_IMAD_R            R25, R29, R13, R25, CTRL_ALU(1)
    S_IMAD_R            R26, R30, R15, R26, CTRL_ALU(1)
    S_IMAD_R            R27, R31, R15, R27, CTRL_ALU(1)
    S_I2F_S32           R16, R16, CTRL_WR(2, 1)
    S_I2F_S32           R17, R17, CTRL_WR(3, 1)
    S_I2F_S32           R18, R18, CTRL_WR(4, 1)
    S_I2F_S32           R19, R19, CTRL_WR(5, 2)
    S_FFMA_R            (%2 + 0), R16, R116, (%2 + 0), CTRL_WAIT(60, 1)
    S_FFMA_R            (%2 + 1), R17, R117, (%2 + 1), CTRL_ALU(1)
    S_FFMA_R            (%2 + 2), R18, R116, (%2 + 2), CTRL_ALU(1)
    S_FFMA_R            (%2 + 3), R19, R117, (%2 + 3), CTRL_ALU(1)
    S_I2F_S32           R24, R24, CTRL_WR(2, 1)
    S_I2F_S32           R25, R25, CTRL_WR(3, 1)
    S_I2F_S32           R26, R26, CTRL_WR(4, 1)
    S_I2F_S32           R27, R27, CTRL_WR(5, 2)
    S_FFMA_R            (%2 + 4), R24, R118, (%2 + 4), CTRL_WAIT(60, 1)
    S_FFMA_R            (%2 + 5), R25, R119, (%2 + 5), CTRL_ALU(1)
    S_FFMA_R            (%2 + 6), R26, R118, (%2 + 6), CTRL_ALU(1)
    S_FFMA_R            (%2 + 7), R27, R119, (%2 + 7), CTRL_ALU(1)
%endmacro

%macro MMQ_Q6K_SUBSTEP 1
%if %1 == 0
    S_LDSM_16_M88_4     R0, R107, 0x000, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R4, R107, 0x400, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R8, R109, 0x000, CTRL_WR(2, 1)
%else
    S_LDSM_16_M88_4     R0, R108, 0x000, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R4, R108, 0x400, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R8, R110, 0x000, CTRL_WR(2, 1)
%endif
    S_LDS_64            R12,  R111, (8*%1 + 0),     CTRL_WR(3, 1)
    S_LDS_64            R14,  R111, (8*%1 + 256),   CTRL_WR(3, 1)
    S_LDS_64            R116, R112, (0x100*%1 + 0), CTRL_WR(3, 1)
    S_LDS_64            R118, R112, (0x100*%1 + 32), CTRL_WR(3, 2)
%if %1 == 0
    MMQ_Q6K_GROUP_SAFE R0, 48, 20
%else
    MMQ_Q6K_GROUP_SAFE R0, 48, 4
%endif
    S_LDS_64            R12,  R111, (8*%1 + 512),   CTRL_WR(3, 1)
    S_LDS_64            R14,  R111, (8*%1 + 768),   CTRL_WR(3, 2)
    MMQ_Q6K_GROUP_SAFE R4, 56, 0
%endmacro

; Fold 128-elem tmp (R48..R63) * d -> acc_partial (R64..R79) after j == 1 and j == 3
%macro MMQ_Q6K_FOLD128 0
    S_LOP3_I            R12, R113, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R12, 0, CTRL_YLD(13)
    S_BRA               %%q6_nofold, PRED_P0, CTRL_ALU(5)
    S_LDS               R12, R111, 16,       CTRL_WR(3, 1)
    S_LDS               R13, R111, 256 + 16, CTRL_WR(3, 1)
    S_LDS               R14, R111, 512 + 16, CTRL_WR(3, 1)
    S_LDS               R15, R111, 768 + 16, CTRL_WR(3, 2)
    S_FFMA_R            R64, R48, R12, R64, CTRL_WAIT(8, 1)
    S_FFMA_R            R65, R49, R12, R65, CTRL_ALU(1)
    S_FFMA_R            R66, R50, R13, R66, CTRL_ALU(1)
    S_FFMA_R            R67, R51, R13, R67, CTRL_ALU(1)
    S_FFMA_R            R68, R52, R12, R68, CTRL_ALU(1)
    S_FFMA_R            R69, R53, R12, R69, CTRL_ALU(1)
    S_FFMA_R            R70, R54, R13, R70, CTRL_ALU(1)
    S_FFMA_R            R71, R55, R13, R71, CTRL_ALU(1)
    S_FFMA_R            R72, R56, R14, R72, CTRL_ALU(1)
    S_FFMA_R            R73, R57, R14, R73, CTRL_ALU(1)
    S_FFMA_R            R74, R58, R15, R74, CTRL_ALU(1)
    S_FFMA_R            R75, R59, R15, R75, CTRL_ALU(1)
    S_FFMA_R            R76, R60, R14, R76, CTRL_ALU(1)
    S_FFMA_R            R77, R61, R14, R77, CTRL_ALU(1)
    S_FFMA_R            R78, R62, R15, R78, CTRL_ALU(1)
    S_FFMA_R            R79, R63, R15, R79, CTRL_ALU(1)
    %assign _z 48
    %rep 16
        S_MOV_I         _z, F32_ZERO, CTRL_ALU(1)
        %assign _z _z + 1
    %endrep
%%q6_nofold:
%endmacro

; Apply one 16x8 tile of Q4_K / Q5_K exact MMQ math:
;   sw_dx = sw * dx; acc = FFMA(idot_f, sw_dx, acc); acc = FFMA(-mw, ss, acc)
; Params: acc_base, idot_base, sw0, mw0, sw1, mw1, dx0, dx1, ss0, ss1
%macro MMQ_Q45_TILE 10
    S_FMUL_R            R12, %3, %7, CTRL_ALU(1)
    S_FMUL_R            R13, %3, %8, CTRL_ALU(1)
    S_FMUL_R            R14, %5, %7, CTRL_ALU(1)
    S_FMUL_R            R15, %5, %8, CTRL_ALU(3)
    S_FFMA_R            (%1 + 0), (%2 + 0), R12, (%1 + 0), CTRL_ALU(1)
    S_FFMA_R            (%1 + 1), (%2 + 1), R13, (%1 + 1), CTRL_ALU(1)
    S_FFMA_R            (%1 + 2), (%2 + 2), R14, (%1 + 2), CTRL_ALU(1)
    S_FFMA_R            (%1 + 3), (%2 + 3), R15, (%1 + 3), CTRL_ALU(3)
    S_FFMA_R            (%1 + 0), %4, %9,  (%1 + 0), CTRL_ALU(1)
    S_FFMA_R            (%1 + 1), %4, %10, (%1 + 1), CTRL_ALU(1)
    S_FFMA_R            (%1 + 2), %6, %9,  (%1 + 2), CTRL_ALU(1)
    S_FFMA_R            (%1 + 3), %6, %10, (%1 + 3), CTRL_ALU(1)
%endmacro

; One 32-deep sub-step for Q4_K / Q5_K (%1 = 0 or 1).
%macro MMQ_Q45_SUBSTEP 1
%if %1 == 0
    S_LDSM_16_M88_4     R0, R107, 0x000, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R4, R107, 0x400, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R8, R109, 0x000, CTRL_WR(2, 1)
%endif
    S_LDS_64            R48, R111, (8*%1 + 0),          CTRL_WR(3, 1)
    S_LDS_64            R50, R111, (8*%1 + 128),        CTRL_WR(3, 1)
    S_LDS_64            R52, R111, (8*%1 + 256),        CTRL_WR(3, 1)
    S_LDS_64            R54, R111, (8*%1 + 384),        CTRL_WR(3, 1)
    S_LDS_64            R56, R112, (0x100*%1 + 0),      CTRL_WR(3, 1)
    S_LDS_64            R58, R112, (0x100*%1 + 32),     CTRL_WR(3, 1)
    S_LDS_64            R60, R112, (0x100*%1 + 0x200),  CTRL_WR(3, 1)
    S_LDS_64            R62, R112, (0x100*%1 + 0x220),  CTRL_WR(3, 2)

    ; Wait bar 2 (LDSM) + bar 4 (prefetch address RD on R22..R31) = mask 20
    ; SM86 IMMA WR barriers are non-counting (1 per barrier); IMMA retires in-order
    ; per warp, so only the tail of each pair sets WR (bar 5 for 0..1, bar 4 for 2..3).
    S_IMMA_16832_S8     R16, R0, R8,  R116, CTRL_WAIT(20, 1)
    S_IMMA_16832_S8     R20, R0, R10, R116, CTRL_WR(5, 1)
    S_IMMA_16832_S8     R24, R4, R8,  R116, CTRL_ALU(1)
    S_IMMA_16832_S8     R28, R4, R10, R116, CTRL_WR(4, 2)

    ; Wait bar 3 (scales = 8) + bar 5 (IMMA 0, 1 = 32) = mask 40
    S_FADD_I            R16, R16, 0xcb400000, CTRL_WAIT(40, 1)
    %assign _k 1
    %rep 7
        S_FADD_I        (16 + _k), (16 + _k), 0xcb400000, CTRL_ALU(1)
        %assign _k _k + 1
    %endrep
    MMQ_Q45_TILE 64, 16, R48, R49, R50, R51, R56, R57, R60, R61
    MMQ_Q45_TILE 68, 20, R48, R49, R50, R51, R58, R59, R62, R63
%if %1 == 0
    ; Wait bar 4 (IMMA 2, 3 = 16) before LDSM overwrites R0..R11 and FADD reads R24..R31
    S_LDSM_16_M88_4     R0, R108, 0x000, CTRL_WR_WAIT(2, 16, 1)
    S_LDSM_16_M88_4     R4, R108, 0x400, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R8, R110, 0x000, CTRL_WR(2, 1)
    S_FADD_I            R24, R24, 0xcb400000, CTRL_ALU(1)
%else
    S_FADD_I            R24, R24, 0xcb400000, CTRL_WAIT(16, 1)
%endif
    %assign _k 9
    %rep 7
        S_FADD_I        (16 + _k), (16 + _k), 0xcb400000, CTRL_ALU(1)
        %assign _k _k + 1
    %endrep
    MMQ_Q45_TILE 72, 24, R52, R53, R54, R55, R56, R57, R60, R61
    MMQ_Q45_TILE 76, 28, R52, R53, R54, R55, R58, R59, R62, R63
%endmacro

; Flip all 9 SMEM stage pointers (R104..R112)
%macro MMQ_FLIP_ALL 0
    %assign _r 104
    %rep 9
        S_LOP3_I        _r, _r, MMQ_STG, LOP3_XOR, CTRL_ALU(1)
        %assign _r _r + 1
    %endrep
    S_NOP               CTRL_ALU(5)
%endmacro

; Single-pass 64x64 XOR-swizzled SMEM epilogue -> coalesced STG.E.128 to Y.
; Input: R80..R95 (acc_total), R121 (tok_start), R122 (tok_end), R123 (bm).
; Param %1 = 1 to support Q8_0 flags==3 (shared_down sigmoid + residual), else 0.
%macro MMQ_EPILOGUE 1
    S_NOP               CTRL_ALU(8)
    S_BAR_SYNC          CTRL_ALU(6)                         ; SMEM stages no longer needed

    S_S2R               R0, SR_TID_X,  CTRL_WR(0, 1)
    S_S2R               R3, SR_LANEID, CTRL_WR(1, 2)
    S_SHF_R_U32_I       R4, R0, 5, CTRL_WAIT(3, 6)          ; warp (0..7)
    S_SHF_R_U32_I       R5, R4, 2, CTRL_ALU(1)              ; warp_m (0..1)
    S_LOP3_I            R6, R4, 3, LOP3_AND, CTRL_ALU(1)    ; warp_n (0..3)
    S_SHF_R_U32_I       R7, R3, 2, CTRL_ALU(1)              ; g (0..7)
    S_LOP3_I            R8, R3, 3, LOP3_AND, CTRL_ALU(6)    ; t (0..3)

    S_IMAD_I            R9,  R5, 32, R7, CTRL_ALU(1)        ; row = warp_m*32 + g
    S_SHL_I             R10, R8, 1, CTRL_ALU(1)             ; 2*t
    S_SHL_I             R11, R8, 3, CTRL_ALU(6)             ; sw = 8*t
    S_IMAD_I            R10, R6, 16, R10, CTRL_ALU(1)       ; tok = warp_n*16 + 2*t
    S_LOP3_R            R9,  R9, R11, LOP3_XOR, CTRL_ALU(6) ; m0 = row ^ (8*t)
    S_SHL_I             R9,  R9, 2, CTRL_ALU(6)             ; m0 * 4
    S_IMAD_I            R48, R10, 256, R9, CTRL_ALU(6)      ; tok*256 + m0*4
    S_LOP3_I            R49, R48, 32, LOP3_XOR, CTRL_ALU(1) ; g+8
    S_LOP3_I            R50, R48, 64, LOP3_XOR, CTRL_ALU(1) ; g+16
    S_LOP3_I            R51, R48, 96, LOP3_XOR, CTRL_ALU(6) ; g+24

    ; Write all 16 accumulators into smem_ep[64 tok][64 row] f32
    S_STS               R48, 0,    R80, CTRL_ALU(1)
    S_STS               R48, 256,  R81, CTRL_ALU(1)
    S_STS               R49, 0,    R82, CTRL_ALU(1)
    S_STS               R49, 256,  R83, CTRL_ALU(1)
    S_STS               R48, 2048, R84, CTRL_ALU(1)
    S_STS               R48, 2304, R85, CTRL_ALU(1)
    S_STS               R49, 2048, R86, CTRL_ALU(1)
    S_STS               R49, 2304, R87, CTRL_ALU(1)
    S_STS               R50, 0,    R88, CTRL_ALU(1)
    S_STS               R50, 256,  R89, CTRL_ALU(1)
    S_STS               R51, 0,    R90, CTRL_ALU(1)
    S_STS               R51, 256,  R91, CTRL_ALU(1)
    S_STS               R50, 2048, R92, CTRL_ALU(1)
    S_STS               R50, 2304, R93, CTRL_ALU(1)
    S_STS               R51, 2048, R94, CTRL_ALU(1)
    S_STS               R51, 2304, R95, CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

    ; Blast 64x64 f32 -> Y[tok_start..tok_end-1, bm*64..bm*64+63] via STG.E.128
    S_MOV_C0            R12, 0x160, CTRL_ALU(1)             ; Y
    S_MOV_C0            R13, 0x164, CTRL_ALU(1)
    S_MOV_C0            R16, 0x188, CTRL_ALU(1)             ; N
%if %1
    S_MOV_C0            R17, 0x1a8, CTRL_ALU(1)             ; flags
    S_MOV_C0            R44, 0x1a0, CTRL_ALU(1)             ; gate_va
    S_MOV_C0            R45, 0x1a4, CTRL_ALU(1)
%endif
    S_LOP3_I            R19, R0, 15, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R19, R19, 2, CTRL_ALU(6)            ; m_loc (0, 4, .., 60)
    S_IMAD_I            R21, R123, 64, R19, CTRL_ALU(6)     ; m_glob
    S_IMAD_WIDE_U32_I   R12, R21, 4, R12, CTRL_ALU(6)       ; &Y[0, m_glob]
%if %1
    S_ISETP_U32_I       CMP_EQ, P5, R17, 3, CTRL_ALU(1)     ; P5 = (flags == 3)
%endif
    S_SHF_R_U32_I       R20, R0, 4, CTRL_ALU(1)             ; b_loc (0..15)
    S_MOV_I             R25, 0, CTRL_ALU(6)                 ; iter (0..3)
%%ep_lp:
    S_IADD3_R           R26, R121, R20, RZ, CTRL_ALU(6)     ; b_glob = tok_start + b_loc
    S_ISETP_U32_R       CMP_LT, P0, R26, R122, CTRL_YLD(13) ; b_glob < tok_end
    S_ISETP_U32_R       CMP_LT, P0, R21, R16, CTRL_YLD(13), PRED_P0 ; && m_glob < N (N%4==0)
    S_SHF_R_U32_I       R23, R20, 1, CTRL_ALU(6)
    S_LOP3_I            R23, R23, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R23, R23, 3, CTRL_ALU(6)            ; ((b_loc>>1)&3) * 8
    S_LOP3_R            R23, R19, R23, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R23, R23, 2, CTRL_ALU(6)
    S_IMAD_I            R23, R20, 256, R23, CTRL_ALU(6)
    S_LDS_128           R32, R23, 0, CTRL_WR_WAIT(0, 4, 4)  ; wait prev STG RD bar 2
    S_IMAD_R            R30, R26, R16, RZ, CTRL_ALU(6)      ; b_glob * N
    S_IMAD_WIDE_U32_I   R28, R30, 4, R12, CTRL_ALU(6)       ; &Y[b_glob, m_glob]
%if %1
    S_BRA               %%ep_st, PRED_NP5, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R46, R26, 4, R44, CTRL_ALU(6)       ; &gate[b_glob]
    S_LDG_E             R40, R46, 0, CTRL_WR(1, 1), PRED_P0
    S_LDG_E_128         R36, R28, 0, CTRL_WR(1, 2), PRED_P0
    S_NOP               CTRL_WAIT(3, 1)                     ; wait LDS (0) + LDG (1)
    S_FMUL_I            R41, R40, 0xbfb8aa3b, CTRL_ALU(6), PRED_P0
    S_MUFU              MUFU_EX2, R41, R41, CTRL_WR(3, 2), PRED_P0
    S_NOP               CTRL_WAIT(8, 1)
    S_FADD_I            R41, R41, 0x3f800000, CTRL_ALU(6), PRED_P0
    S_MUFU              MUFU_RCP, R41, R41, CTRL_WR(3, 2), PRED_P0
    S_NOP               CTRL_WAIT(8, 1)
    S_FMUL_R            R32, R32, R41, CTRL_ALU(1), PRED_P0
    S_FMUL_R            R33, R33, R41, CTRL_ALU(1), PRED_P0
    S_FMUL_R            R34, R34, R41, CTRL_ALU(1), PRED_P0
    S_FMUL_R            R35, R35, R41, CTRL_ALU(6), PRED_P0
    S_FADD_R            R32, R32, R36, CTRL_ALU(1), PRED_P0
    S_FADD_R            R33, R33, R37, CTRL_ALU(1), PRED_P0
    S_FADD_R            R34, R34, R38, CTRL_ALU(1), PRED_P0
    S_FADD_R            R35, R35, R39, CTRL_ALU(6), PRED_P0
    S_STG_E_128         R28, 0, R32, CTRL_RD(2, 4), PRED_P0
    S_BRA               %%ep_nx, PRED_PT, CTRL_ALU(5)
%%ep_st:
%endif
    S_STG_E_128         R28, 0, R32, CTRL_RD_WAIT(2, 1, 4), PRED_P0
%%ep_nx:
    S_IADD3_I           R20, R20, 16, RZ, CTRL_ALU(1)
    S_IADD3_I           R25, R25, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P1, R25, 4, CTRL_YLD(13)
    S_BRA               %%ep_lp, PRED_P1, CTRL_ALU(5)
    S_NOP               CTRL_WAIT(7, 1)
    FINISH
%endmacro

; ----------------------------------------------------------------------------
; Generic K-loop instantiator for tiled SM86 IMMA MMQ kernels.
; %1 = kernel name, %2 = format id, %3 = loader prefix, %4 = compute prefix, %5 = sig_ep
; ----------------------------------------------------------------------------
%macro EMIT_GSQ_MMQ 5
KERNEL %1
    MMQ_SETUP %2

    ; Prologue: load plan[0], prefetch & store step 0 into Stage 0, flip write -> Stage 1
    S_LDG_E             R115, R102, 0, CTRL_WR(0, 2)
    S_LOP3_I            R18, R115, 127, LOP3_AND, CTRL_WAIT(1, 6)
    S_MOV_I             R19, 0, CTRL_ALU(6)
    %{3}_PREFETCH
    %{3}_STORE
    S_LOP3_I            R104, R104, MMQ_STG, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R105, R105, MMQ_STG, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R106, R106, MMQ_STG, LOP3_XOR, CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

%%k_lp:
    S_IADD3_I           R16, R113, 1, RZ, CTRL_ALU(6)       ; next_step
    S_ISETP_U32_R       CMP_LT, P4, R16, R114, CTRL_YLD(13) ; has_next
    S_BRA               %%no_pf, PRED_NP4, CTRL_ALU(5)
    S_SHF_R_U32_I       R17, R16, 2, CTRL_ALU(6)            ; next_plan_idx
    S_IMAD_WIDE_U32_I   R20, R17, 4, R102, CTRL_ALU(6)
    S_LDG_E             R120, R20, 0, CTRL_WR(0, 2)
    S_LOP3_I            R19, R16, 3, LOP3_AND, CTRL_ALU(1)  ; next_j
    S_LOP3_I            R18, R120, 127, LOP3_AND, CTRL_WAIT(1, 6)
    %{3}_PREFETCH
%%no_pf:
    %{4}_SUBSTEP 0
    %{4}_SUBSTEP 1
%if %2 == 14
    ; Q6_K folds 128-elem tmp -> acc_partial after j == 1 and j == 3
    MMQ_Q6K_FOLD128
%endif
    ; Stream-K partial-sum boundary: j == 3 && cur_entry >= 128
    S_LOP3_I            R12, R113, 3, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R12, 3, CTRL_YLD(13)
    S_BRA               %%no_fold, PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_LT, P0, R115, 128, CTRL_YLD(13)
    S_BRA               %%no_fold, PRED_P0, CTRL_ALU(5)
    %assign _f 0
    %rep 16
        S_FADD_R        (80 + _f), (80 + _f), (64 + _f), CTRL_ALU(1)
        %assign _f _f + 1
    %endrep
    %assign _f 0
    %rep 16
        S_MOV_I         (64 + _f), F32_ZERO, CTRL_ALU(1)
        %assign _f _f + 1
    %endrep
%%no_fold:
    S_BRA               %%k_done, PRED_NP4, CTRL_ALU(5)
    S_IADD3_I           R113, R113, 1, RZ, CTRL_ALU(1)      ; step_idx = next_step
    S_MOV_R             R115, R120, CTRL_ALU(6)             ; cur_entry = next_entry
    %{3}_STORE
    MMQ_FLIP_ALL
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               %%k_lp, PRED_PT, CTRL_ALU(5)

%%k_done:
    MMQ_EPILOGUE %5
%endmacro

EMIT_GSQ_MMQ k_gsq_mmq_q8,  2,  MMQ_Q8,  MMQ_Q8,  1
EMIT_GSQ_MMQ k_gsq_mmq_xs,  4,  MMQ_XS,  MMQ_Q8,  0
EMIT_GSQ_MMQ k_gsq_mmq_q4k, 12, MMQ_Q4K, MMQ_Q45, 0
EMIT_GSQ_MMQ k_gsq_mmq_q5k, 13, MMQ_Q5K, MMQ_Q45, 0
EMIT_GSQ_MMQ k_gsq_mmq_q6k, 14, MMQ_Q6K, MMQ_Q6K, 0

; ============================================================================
; Tiled SM86 IMMA MMQ for Routed MoE IQ Experts (B >= 32): BM=64, BN=64, BK=64.
; 256 threads (2x4 warp grid: each warp owns 32x16 = 16 FP32 outputs, 4 IMMAs).
; Covers IQ3_S (21), IQ3_XXS (18), IQ2_XXS (16) [32-elem IMMA.16832], and
; IQ2_XS (17), IQ2_S (22) [16-elem IMMA.16816], exact 0-ULP parity!
;
; SMEM (0x6700 B = 26.4 KB, smem_cfg=17 -> 2 CTAs/SM):
;   Stage 0: 0x0000..0x25FF (A:0x0000, B:0x1000, WSC:0x2000, DX:0x2400)
;   Stage 1: 0x4000..0x65FF (stage flip = XOR 0x4000)
;   Slots:   0x6600..0x66FF (64 u32 slots for current BN=64 token tile)
;   Epilogue reuses 0x0000..0x3FFF (64x64 f32 XOR-swizzled) disjoint from Slots!
;
; ABI (cbuf0):
;   0x160 (arg 0) u64 W_gate / W_down   0x168 (arg 1) u64 Q (planar s8)
;   0x170 (arg 2) u64 Y_gate / Y_down   0x178 (arg 3) u64 bucket_cnt
;   0x180 (arg 4) u64 bucket_slots      0x188 (arg 5) u64 iq_va
;   0x190 (arg 6) u64 W_up (gu only)    0x198 (arg 7) u64 Y_up (gu only)
;   0x1a0 (arg 8) u64 D4 (planar f32)   0x1a8 (arg 9) u32 slot_stride
; ============================================================================
%define MOE_STG     0x4000
%define MOE_BOFF    0x1000
%define MOE_WSC     0x2000
%define MOE_DX      0x2400
%define MOE_SLOTS   0x6600

; Helper: finish sign-mask application (R0..R3 grid, R4..R7 signs) and STS_64 A SMEM + wait bar 5.
%macro MOE_APPLY_SIGNS_AND_STS 0
    S_LOP3_R            R0, R0, R4, LOP3_XOR, CTRL_WAIT(1, 1)
    S_LOP3_R            R1, R1, R5, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R2, R2, R6, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_R            R3, R3, R7, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R4, R4, 0x01010101, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R5, R5, 0x01010101, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R6, R6, 0x01010101, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R7, R7, 0x01010101, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R14, R104, 0x20, LOP3_XOR, CTRL_ALU(4)
    S_IADD3_R           R0, R0, R4, RZ, CTRL_ALU(1)
    S_IADD3_R           R1, R1, R5, RZ, CTRL_ALU(1)
    S_IADD3_R           R2, R2, R6, RZ, CTRL_ALU(1)
    S_IADD3_R           R3, R3, R7, RZ, CTRL_ALU(6)
    S_STS_64            R104, 0, R0, CTRL_RD(5, 1)
    S_STS_64            R14,  0, R2, CTRL_RD(5, 2)
    S_NOP               CTRL_WAIT(32, 1)                    ; wait all STS RD bar 5
%endmacro

; Helper: P2 4-scale unpack for 16-elem formats (IQ2_XS / IQ2_S): R42 = d (u16), R43 = sc (u16)
; Writes {sw0_lo, sw0_hi, sw1_lo, sw1_hi} = (d * (1 + 2*ls)) * 0.125f via STS_128.
%macro MOE_IQ2_16_SCALES 0
    S_MOV_I             R15, 1, CTRL_ALU(1), PRED_P2
    S_LOP3_I            R8,  R43, 15, LOP3_AND, CTRL_ALU(1), PRED_P2
    S_SHF_R_U32_I       R9,  R43, 4,  CTRL_ALU(1), PRED_P2
    S_SHF_R_U32_I       R10, R43, 8,  CTRL_ALU(1), PRED_P2
    S_SHF_R_U32_I       R11, R43, 12, CTRL_ALU(5), PRED_P2
    S_LOP3_I            R9,  R9,  15, LOP3_AND, CTRL_ALU(1), PRED_P2
    S_LOP3_I            R10, R10, 15, LOP3_AND, CTRL_ALU(1), PRED_P2
    S_F16_TO_F32_H0     R12, R42, CTRL_WR(4, 4), PRED_P2
    S_IMAD_I            R8,  R8,  2, R15, CTRL_ALU(1), PRED_P2
    S_IMAD_I            R9,  R9,  2, R15, CTRL_ALU(1), PRED_P2
    S_IMAD_I            R10, R10, 2, R15, CTRL_ALU(1), PRED_P2
    S_IMAD_I            R11, R11, 2, R15, CTRL_ALU(6), PRED_P2
    S_I2F_S32           R8,  R8,  CTRL_ALU(1), PRED_P2
    S_I2F_S32           R9,  R9,  CTRL_WR(2, 1), PRED_P2
    S_I2F_S32           R10, R10, CTRL_ALU(1), PRED_P2
    S_I2F_S32           R11, R11, CTRL_WR(3, 2), PRED_P2
    S_NOP               CTRL_WAIT(28, 1)
    S_FMUL_R            R8,  R12, R8,  CTRL_ALU(1), PRED_P2
    S_FMUL_R            R9,  R12, R9,  CTRL_ALU(1), PRED_P2
    S_FMUL_R            R10, R12, R10, CTRL_ALU(1), PRED_P2
    S_FMUL_R            R11, R12, R11, CTRL_ALU(6), PRED_P2
    S_FMUL_I            R8,  R8,  0x3e000000, CTRL_ALU(1), PRED_P2
    S_FMUL_I            R9,  R9,  0x3e000000, CTRL_ALU(1), PRED_P2
    S_FMUL_I            R10, R10, 0x3e000000, CTRL_ALU(1), PRED_P2
    S_FMUL_I            R11, R11, 0x3e000000, CTRL_ALU(6), PRED_P2
    S_STS_128           R106, 0, R8, CTRL_RD(5, 1), PRED_P2
%endmacro

; ----------------------------------------------------------------------------
; Format 21: IQ3_S (110 B/256, grid +15488 [4B], masks +34432 [8B], 32-elem sc)
; ----------------------------------------------------------------------------
%macro MOE_IQ3S_PREFETCH 1
    S_SHF_R_U32_I       R17, %1, 2, CTRL_ALU(1)             ; chunk = s >> 2
    S_LOP3_I            R15, %1, 3, LOP3_AND, CTRL_ALU(6)   ; j = s & 3
    S_IMAD_I            R14, R17, 110, RZ, CTRL_ALU(6)      ; blk_off = chunk * 110
    S_IMAD_I            R13, R15, 16, R14, CTRL_ALU(1)      ; blk_off + 16*j
    S_IMAD_I            R12, R15, 8,  R14, CTRL_ALU(1)      ; blk_off + 8*j
    S_IMAD_I            R11, R15, 2,  R14, CTRL_ALU(4)      ; blk_off + 2*j
    S_IMAD_I            R13, R91, 2, R13, CTRL_ALU(1)       ; blk_off + 16*j + 2*c
    S_IADD3_R           R12, R12, R91, RZ, CTRL_ALU(1)      ; blk_off + 8*j + c
    S_IADD3_R           R10, R14, R15, RZ, CTRL_ALU(4)      ; blk_off + j
    S_IMAD_WIDE_U32_I   R18, R13, 1, R96,  CTRL_ALU(1)      ; qs ptr (+2, +10)
    S_IMAD_WIDE_U32_I   R20, R11, 1, R96,  CTRL_ALU(1)      ; qh ptr (+66)
    S_IMAD_WIDE_U32_I   R22, R12, 1, R96,  CTRL_ALU(1)      ; sign ptr (+74, +78)
    S_IMAD_WIDE_U32_I   R24, %1, 64, R98,  CTRL_ALU(1)      ; Q ptr (all 256 thr)
    S_IMAD_WIDE_U32_I   R26, R14, 1, R100, CTRL_ALU(1)      ; P2 d ptr (+0)
    S_IMAD_WIDE_U32_I   R28, R10, 1, R100, CTRL_ALU(1)      ; P2 sc ptr (+106)
    S_IMAD_WIDE_U32_I   R30, %1,  8, R100, CTRL_ALU(6)      ; P3 D4 ptr (+0)

    S_LDG_E_U16         R32, R18, 2,   CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_U16         R33, R18, 10,  CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_U16         R34, R20, 66,  CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_U8          R35, R22, 74,  CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_U8          R40, R22, 78,  CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_128         R36, R24, 0,   CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_U16         R42, R26, 0,   CTRL_WR_RD_WAIT(1, 4, 0, 1), PRED_P2
    S_LDG_E_U8          R43, R28, 106, CTRL_WR_RD_WAIT(1, 4, 0, 1), PRED_P2
    S_LDG_E_64          R42, R30, 0,   CTRL_WR_RD_WAIT(1, 4, 0, 2), PRED_P3
%endmacro

%macro MOE_IQ3S_STORE 0
    S_NOP               CTRL_WAIT(19, 1)                    ; wait bar 0, 1, 4
    S_STS_128           R105, 0,     R36, CTRL_RD(5, 1)
    S_STS               R106, 0x000, R42, CTRL_RD(5, 1), PRED_P3
    S_STS               R106, 0x100, R43, CTRL_RD(5, 1), PRED_P3

    S_SHL_I             R8,  R91, 1, CTRL_ALU(1)            ; 2*c
    S_SHF_R_U32_I       R9,  R34, 8, CTRL_ALU(5)            ; qh1
    S_SHF_R_U32_R       R10, R34, R8, CTRL_ALU(1)
    S_SHF_R_U32_R       R11, R9,  R8, CTRL_ALU(1)
    S_SHF_R_U32_I       R12, R32, 8, CTRL_ALU(1)            ; qs0_hi
    S_SHF_R_U32_I       R13, R33, 8, CTRL_ALU(1)            ; qs1_hi
    S_LOP3_I            R32, R32, 255, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R33, R33, 255, LOP3_AND, CTRL_ALU(2)
    S_LOP3_I            R14, R10, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R15, R10, 2, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R8,  R11, 1, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R9,  R11, 2, LOP3_AND, CTRL_ALU(5)
    S_IMAD_I            R14, R14, 256, R32, CTRL_ALU(1)     ; idx00
    S_IMAD_I            R15, R15, 128, R12, CTRL_ALU(1)     ; idx01
    S_IMAD_I            R8,  R8,  256, R33, CTRL_ALU(1)     ; idx10
    S_IMAD_I            R9,  R9,  128, R13, CTRL_ALU(6)     ; idx11
    S_IMAD_WIDE_U32_I   R16, R14, 4, R102, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R18, R15, 4, R102, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R20, R8,  4, R102, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R22, R9,  4, R102, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R24, R35, 8, R102, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R26, R40, 8, R102, CTRL_ALU(6)
    S_LDG_E             R0, R16, 15488, CTRL_WR(0, 1)
    S_LDG_E             R1, R18, 15488, CTRL_WR(0, 1)
    S_LDG_E             R2, R20, 15488, CTRL_WR(0, 1)
    S_LDG_E             R3, R22, 15488, CTRL_WR(0, 1)
    S_LDG_E_64          R4, R24, 34432, CTRL_WR(0, 1)
    S_LDG_E_64          R6, R26, 34432, CTRL_WR(0, 2)

    S_MOV_I             R12, 1, CTRL_ALU(6), PRED_P2
    S_LOP3_I            R8,  R43, 15, LOP3_AND, CTRL_ALU(6), PRED_P2
    S_SHF_R_U32_I       R9,  R43, 4,  CTRL_ALU(6), PRED_P2
    S_F16_TO_F32_H0     R10, R42,     CTRL_WR(4, 6), PRED_P2
    S_IMAD_I            R8,  R8,  2,  R12, CTRL_ALU(6), PRED_P2
    S_IMAD_I            R9,  R9,  2,  R12, CTRL_ALU(6), PRED_P2
    S_I2F_S32           R8,  R8,  CTRL_WR(2, 1), PRED_P2
    S_I2F_S32           R9,  R9,  CTRL_WR(3, 2), PRED_P2
    S_NOP               CTRL_WAIT(28, 1)
    S_FMUL_R            R8,  R10, R8, CTRL_ALU(6), PRED_P2
    S_FMUL_R            R9,  R10, R9, CTRL_ALU(6), PRED_P2
    S_STS               R106, 0x000, R8, CTRL_RD(5, 1), PRED_P2
    S_STS               R106, 0x100, R9, CTRL_RD(5, 1), PRED_P2

    MOE_APPLY_SIGNS_AND_STS
%endmacro

; ----------------------------------------------------------------------------
; Format 18: IQ3_XXS (98 B/256, grid +14464 [4B], masks +36480 [8B], 32-elem)
; ----------------------------------------------------------------------------
%macro MOE_IQ3XXS_PREFETCH 1
    S_SHF_R_U32_I       R17, %1, 2, CTRL_ALU(1)             ; chunk
    S_LOP3_I            R15, %1, 3, LOP3_AND, CTRL_ALU(6)   ; j
    S_IMAD_I            R14, R17, 98, RZ, CTRL_ALU(6)       ; blk_off = chunk * 98
    S_IMAD_I            R13, R15, 16, R14, CTRL_ALU(1)      ; blk_off + 16*j
    S_IMAD_I            R12, R15, 8,  R14, CTRL_ALU(5)      ; blk_off + 8*j
    S_IMAD_I            R13, R91, 2,  R13, CTRL_ALU(6)      ; blk_off + 16*j + 2*c
    S_IMAD_WIDE_U32_I   R20, R13, 1, R96,  CTRL_ALU(1)      ; qs ptr (+2, +10)
    S_IMAD_WIDE_U32_I   R22, R12, 1, R96,  CTRL_ALU(1)      ; aux ptr (+66..+72)
    S_IMAD_WIDE_U32_I   R24, %1, 64, R98,  CTRL_ALU(1)      ; Q ptr
    S_IMAD_WIDE_U32_I   R26, R14, 1, R100, CTRL_ALU(1)      ; P2 d ptr (+0)
    S_IMAD_WIDE_U32_I   R28, R12, 1, R100, CTRL_ALU(1)      ; P2 aux_hi ptr (+68, +72)
    S_IMAD_WIDE_U32_I   R30, %1,  8, R100, CTRL_ALU(6)      ; P3 D4 ptr

    S_LDG_E_U16         R32, R20, 2,  CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_U16         R33, R20, 10, CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_U16         R34, R22, 66, CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_U16         R35, R22, 68, CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_U16         R40, R22, 70, CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_U16         R41, R22, 72, CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_128         R36, R24, 0,  CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_U16         R42, R26, 0,  CTRL_WR_RD_WAIT(1, 4, 0, 1), PRED_P2
    S_LDG_E_U16         R43, R28, 68, CTRL_WR_RD_WAIT(1, 4, 0, 1), PRED_P2
    S_LDG_E_U16         R44, R28, 72, CTRL_WR_RD_WAIT(1, 4, 0, 1), PRED_P2
    S_LDG_E_64          R42, R30, 0,  CTRL_WR_RD_WAIT(1, 4, 0, 2), PRED_P3
%endmacro

%macro MOE_IQ3XXS_STORE 0
    S_NOP               CTRL_WAIT(19, 1)                    ; wait bar 0, 1, 4
    S_STS_128           R105, 0,     R36, CTRL_RD(5, 1)
    S_STS               R106, 0x000, R42, CTRL_RD(5, 1), PRED_P3
    S_STS               R106, 0x100, R43, CTRL_RD(5, 1), PRED_P3

    S_SHF_R_U32_I       R12, R32, 8, CTRL_ALU(1)            ; idx01
    S_SHF_R_U32_I       R13, R33, 8, CTRL_ALU(1)            ; idx11
    S_LOP3_I            R14, R32, 255, LOP3_AND, CTRL_ALU(1); idx00
    S_LOP3_I            R15, R33, 255, LOP3_AND, CTRL_ALU(1); idx10
    S_IMAD_I            R8,  R91, 7, RZ, CTRL_ALU(1)        ; 7*c
    S_IMAD_I            R10, R35, 65536, R34, CTRL_ALU(1)   ; aux0
    S_IMAD_I            R11, R41, 65536, R40, CTRL_ALU(5)   ; aux1
    S_SHF_R_U32_R       R10, R10, R8, CTRL_ALU(1)
    S_SHF_R_U32_R       R11, R11, R8, CTRL_ALU(5)
    S_LOP3_I            R10, R10, 127, LOP3_AND, CTRL_ALU(1); sign_idx0
    S_LOP3_I            R11, R11, 127, LOP3_AND, CTRL_ALU(5); sign_idx1
    S_IMAD_WIDE_U32_I   R16, R14, 4, R102, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R18, R12, 4, R102, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R20, R15, 4, R102, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R22, R13, 4, R102, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R24, R10, 8, R102, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R26, R11, 8, R102, CTRL_ALU(6)
    S_LDG_E             R0, R16, 14464, CTRL_WR(0, 1)
    S_LDG_E             R1, R18, 14464, CTRL_WR(0, 1)
    S_LDG_E             R2, R20, 14464, CTRL_WR(0, 1)
    S_LDG_E             R3, R22, 14464, CTRL_WR(0, 1)
    S_LDG_E_64          R4, R24, 36480, CTRL_WR(0, 1)
    S_LDG_E_64          R6, R26, 36480, CTRL_WR(0, 2)

    S_MOV_I             R12, 1, CTRL_ALU(6), PRED_P2
    S_SHF_R_U32_I       R8,  R43, 12, CTRL_ALU(6), PRED_P2
    S_SHF_R_U32_I       R9,  R44, 12, CTRL_ALU(6), PRED_P2
    S_F16_TO_F32_H0     R10, R42,     CTRL_WR(4, 6), PRED_P2
    S_IMAD_I            R8,  R8,  2,  R12, CTRL_ALU(6), PRED_P2
    S_IMAD_I            R9,  R9,  2,  R12, CTRL_ALU(6), PRED_P2
    S_I2F_S32           R8,  R8,  CTRL_WR(2, 1), PRED_P2
    S_I2F_S32           R9,  R9,  CTRL_WR(3, 2), PRED_P2
    S_NOP               CTRL_WAIT(28, 1)
    S_FMUL_R            R8,  R10, R8, CTRL_ALU(6), PRED_P2
    S_FMUL_R            R9,  R10, R9, CTRL_ALU(6), PRED_P2
    S_FMUL_I            R8,  R8,  0x3e800000, CTRL_ALU(6), PRED_P2
    S_FMUL_I            R9,  R9,  0x3e800000, CTRL_ALU(6), PRED_P2
    S_STS               R106, 0x000, R8, CTRL_RD(5, 1), PRED_P2
    S_STS               R106, 0x100, R9, CTRL_RD(5, 1), PRED_P2

    MOE_APPLY_SIGNS_AND_STS
%endmacro

; ----------------------------------------------------------------------------
; Format 16: IQ2_XXS (66 B/256, grid +128 [8B], masks +36480 [8B], 32-elem)
; ----------------------------------------------------------------------------
%macro MOE_IQ2XXS_PREFETCH 1
    S_SHF_R_U32_I       R17, %1, 2, CTRL_ALU(1)             ; chunk
    S_LOP3_I            R15, %1, 3, LOP3_AND, CTRL_ALU(6)   ; j
    S_IMAD_I            R14, R17, 66, RZ, CTRL_ALU(6)       ; blk_off = chunk * 66
    S_IMAD_I            R12, R15, 16, R14, CTRL_ALU(6)      ; blk_off + 16*j
    S_IADD3_R           R13, R12, R91, RZ, CTRL_ALU(6)      ; blk_off + 16*j + c
    S_IMAD_WIDE_U32_I   R20, R13, 1, R96,  CTRL_ALU(1)      ; qs ptr (+2, +10)
    S_IMAD_WIDE_U32_I   R22, R12, 1, R96,  CTRL_ALU(1)      ; aux ptr (+6,+8,+14,+16)
    S_IMAD_WIDE_U32_I   R24, %1, 64, R98,  CTRL_ALU(1)      ; Q ptr
    S_IMAD_WIDE_U32_I   R26, R14, 1, R100, CTRL_ALU(1)      ; P2 d ptr (+0)
    S_IMAD_WIDE_U32_I   R28, R12, 1, R100, CTRL_ALU(1)      ; P2 aux_hi ptr (+8, +16)
    S_IMAD_WIDE_U32_I   R30, %1,  8, R100, CTRL_ALU(6)      ; P3 D4 ptr

    S_LDG_E_U8          R32, R20, 2,  CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_U8          R33, R20, 10, CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_U16         R34, R22, 6,  CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_U16         R35, R22, 8,  CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_U16         R40, R22, 14, CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_U16         R41, R22, 16, CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_128         R36, R24, 0,  CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_U16         R42, R26, 0,  CTRL_WR_RD_WAIT(1, 4, 0, 1), PRED_P2
    S_LDG_E_U16         R43, R28, 8,  CTRL_WR_RD_WAIT(1, 4, 0, 1), PRED_P2
    S_LDG_E_U16         R44, R28, 16, CTRL_WR_RD_WAIT(1, 4, 0, 1), PRED_P2
    S_LDG_E_64          R42, R30, 0,  CTRL_WR_RD_WAIT(1, 4, 0, 2), PRED_P3
%endmacro

%macro MOE_IQ2XXS_STORE 0
    S_NOP               CTRL_WAIT(19, 1)
    S_STS_128           R105, 0,     R36, CTRL_RD(5, 1)
    S_STS               R106, 0x000, R42, CTRL_RD(5, 1), PRED_P3
    S_STS               R106, 0x100, R43, CTRL_RD(5, 1), PRED_P3

    S_IMAD_I            R8,  R91, 7, RZ, CTRL_ALU(1)
    S_IMAD_I            R10, R35, 65536, R34, CTRL_ALU(1)
    S_IMAD_I            R11, R41, 65536, R40, CTRL_ALU(5)
    S_SHF_R_U32_R       R10, R10, R8, CTRL_ALU(1)
    S_SHF_R_U32_R       R11, R11, R8, CTRL_ALU(5)
    S_LOP3_I            R10, R10, 127, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R11, R11, 127, LOP3_AND, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R16, R32, 8, R102, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R18, R33, 8, R102, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R24, R10, 8, R102, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R26, R11, 8, R102, CTRL_ALU(6)
    S_LDG_E_64          R0, R16, 128,   CTRL_WR(0, 1)
    S_LDG_E_64          R2, R18, 128,   CTRL_WR(0, 1)
    S_LDG_E_64          R4, R24, 36480, CTRL_WR(0, 1)
    S_LDG_E_64          R6, R26, 36480, CTRL_WR(0, 2)

    S_MOV_I             R12, 1, CTRL_ALU(6), PRED_P2
    S_SHF_R_U32_I       R8,  R43, 12, CTRL_ALU(6), PRED_P2
    S_SHF_R_U32_I       R9,  R44, 12, CTRL_ALU(6), PRED_P2
    S_F16_TO_F32_H0     R10, R42,     CTRL_WR(4, 6), PRED_P2
    S_IMAD_I            R8,  R8,  2,  R12, CTRL_ALU(6), PRED_P2
    S_IMAD_I            R9,  R9,  2,  R12, CTRL_ALU(6), PRED_P2
    S_I2F_S32           R8,  R8,  CTRL_WR(2, 1), PRED_P2
    S_I2F_S32           R9,  R9,  CTRL_WR(3, 2), PRED_P2
    S_NOP               CTRL_WAIT(28, 1)
    S_FMUL_R            R8,  R10, R8, CTRL_ALU(6), PRED_P2
    S_FMUL_R            R9,  R10, R9, CTRL_ALU(6), PRED_P2
    S_FMUL_I            R8,  R8,  0x3e000000, CTRL_ALU(6), PRED_P2
    S_FMUL_I            R9,  R9,  0x3e000000, CTRL_ALU(6), PRED_P2
    S_STS               R106, 0x000, R8, CTRL_RD(5, 1), PRED_P2
    S_STS               R106, 0x100, R9, CTRL_RD(5, 1), PRED_P2

    MOE_APPLY_SIGNS_AND_STS
%endmacro

; ----------------------------------------------------------------------------
; Format 17: IQ2_XS (74 B/256, grid +2176 [8B], masks +36480 [8B], 16-elem)
; ----------------------------------------------------------------------------
%macro MOE_IQ2XS_PREFETCH 1
    S_SHF_R_U32_I       R17, %1, 2, CTRL_ALU(1)             ; chunk
    S_LOP3_I            R15, %1, 3, LOP3_AND, CTRL_ALU(6)   ; j
    S_IMAD_I            R14, R17, 74, RZ, CTRL_ALU(6)       ; blk_off = chunk * 74
    S_IMAD_I            R13, R15, 16, R14, CTRL_ALU(1)
    S_IMAD_I            R12, R15, 2,  R14, CTRL_ALU(5)      ; blk_off + 2*j
    S_IMAD_I            R13, R91, 2,  R13, CTRL_ALU(6)      ; blk_off + 16*j + 2*c
    S_IMAD_WIDE_U32_I   R22, R13, 1, R96,  CTRL_ALU(1)      ; qs ptr (+2, +10)
    S_IMAD_WIDE_U32_I   R24, %1, 64, R98,  CTRL_ALU(1)      ; Q ptr
    S_IMAD_WIDE_U32_I   R26, R14, 1, R100, CTRL_ALU(1)      ; P2 d ptr (+0)
    S_IMAD_WIDE_U32_I   R28, R12, 1, R100, CTRL_ALU(1)      ; P2 sc ptr (+66)
    S_IMAD_WIDE_U32_I   R30, %1,  8, R100, CTRL_ALU(6)      ; P3 D4 ptr

    S_LDG_E_U16         R32, R22, 2,  CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_U16         R33, R22, 10, CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_128         R36, R24, 0,  CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_U16         R42, R26, 0,  CTRL_WR_RD_WAIT(1, 4, 0, 1), PRED_P2
    S_LDG_E_U16         R43, R28, 66, CTRL_WR_RD_WAIT(1, 4, 0, 1), PRED_P2
    S_LDG_E_64          R42, R30, 0,  CTRL_WR_RD_WAIT(1, 4, 0, 2), PRED_P3
%endmacro

%macro MOE_IQ2XS_STORE 0
    S_NOP               CTRL_WAIT(19, 1)
    S_STS_128           R105, 0,     R36, CTRL_RD(5, 1)
    S_STS               R106, 0x000, R42, CTRL_RD(5, 1), PRED_P3
    S_STS               R106, 0x100, R43, CTRL_RD(5, 1), PRED_P3

    S_SHF_R_U32_I       R10, R32, 9, CTRL_ALU(1)            ; sign0
    S_SHF_R_U32_I       R11, R33, 9, CTRL_ALU(1)            ; sign1
    S_LOP3_I            R12, R32, 511, LOP3_AND, CTRL_ALU(1); grid0
    S_LOP3_I            R13, R33, 511, LOP3_AND, CTRL_ALU(5); grid1
    S_IMAD_WIDE_U32_I   R16, R12, 8, R102, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R18, R13, 8, R102, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R24, R10, 8, R102, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R26, R11, 8, R102, CTRL_ALU(6)
    S_LDG_E_64          R0, R16, 2176,  CTRL_WR(0, 1)
    S_LDG_E_64          R2, R18, 2176,  CTRL_WR(0, 1)
    S_LDG_E_64          R4, R24, 36480, CTRL_WR(0, 1)
    S_LDG_E_64          R6, R26, 36480, CTRL_WR(0, 2)

    MOE_IQ2_16_SCALES
    MOE_APPLY_SIGNS_AND_STS
%endmacro

; ----------------------------------------------------------------------------
; Format 22: IQ2_S (82 B/256, grid +6272 [8B], masks +34432 [8B], 16-elem)
; ----------------------------------------------------------------------------
%macro MOE_IQ2S_PREFETCH 1
    S_SHF_R_U32_I       R17, %1, 2, CTRL_ALU(1)             ; chunk
    S_LOP3_I            R15, %1, 3, LOP3_AND, CTRL_ALU(6)   ; j
    S_IMAD_I            R14, R17, 82, RZ, CTRL_ALU(6)       ; blk_off = chunk * 82
    S_IMAD_I            R13, R15, 8,  R14, CTRL_ALU(1)      ; blk_off + 8*j
    S_IMAD_I            R12, R15, 2,  R14, CTRL_ALU(5)      ; blk_off + 2*j
    S_IADD3_R           R13, R13, R91, RZ, CTRL_ALU(6)      ; blk_off + 8*j + c
    S_IMAD_WIDE_U32_I   R20, R13, 1, R96,  CTRL_ALU(1)      ; qs(+2,+6) & signs(+34,+38)
    S_IMAD_WIDE_U32_I   R22, R12, 1, R96,  CTRL_ALU(1)      ; qh(+66)
    S_IMAD_WIDE_U32_I   R24, %1, 64, R98,  CTRL_ALU(1)      ; Q ptr
    S_IMAD_WIDE_U32_I   R26, R14, 1, R100, CTRL_ALU(1)      ; P2 d ptr (+0)
    S_IMAD_WIDE_U32_I   R28, R12, 1, R100, CTRL_ALU(1)      ; P2 sc ptr (+74)
    S_IMAD_WIDE_U32_I   R30, %1,  8, R100, CTRL_ALU(6)      ; P3 D4 ptr

    S_LDG_E_U8          R32, R20, 2,  CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_U8          R33, R20, 6,  CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_U8          R35, R20, 34, CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_U8          R40, R20, 38, CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_U16         R34, R22, 66, CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_128         R36, R24, 0,  CTRL_WR_RD_WAIT(0, 4, 0, 1)
    S_LDG_E_U16         R42, R26, 0,  CTRL_WR_RD_WAIT(1, 4, 0, 1), PRED_P2
    S_LDG_E_U16         R43, R28, 74, CTRL_WR_RD_WAIT(1, 4, 0, 1), PRED_P2
    S_LDG_E_64          R42, R30, 0,  CTRL_WR_RD_WAIT(1, 4, 0, 2), PRED_P3
%endmacro

%macro MOE_IQ2S_STORE 0
    S_NOP               CTRL_WAIT(19, 1)
    S_STS_128           R105, 0,     R36, CTRL_RD(5, 1)
    S_STS               R106, 0x000, R42, CTRL_RD(5, 1), PRED_P3
    S_STS               R106, 0x100, R43, CTRL_RD(5, 1), PRED_P3

    S_SHL_I             R8,  R91, 1, CTRL_ALU(1)            ; 2*c
    S_SHF_R_U32_I       R9,  R34, 8, CTRL_ALU(5)            ; qh1
    S_SHF_R_U32_R       R10, R34, R8, CTRL_ALU(1)
    S_SHF_R_U32_R       R11, R9,  R8, CTRL_ALU(5)
    S_LOP3_I            R10, R10, 3, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R11, R11, 3, LOP3_AND, CTRL_ALU(5)
    S_IMAD_I            R12, R10, 256, R32, CTRL_ALU(1)     ; grid0
    S_IMAD_I            R13, R11, 256, R33, CTRL_ALU(5)     ; grid1
    S_IMAD_WIDE_U32_I   R16, R12, 8, R102, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R18, R13, 8, R102, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R24, R35, 8, R102, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R26, R40, 8, R102, CTRL_ALU(6)
    S_LDG_E_64          R0, R16, 6272,  CTRL_WR(0, 1)
    S_LDG_E_64          R2, R18, 6272,  CTRL_WR(0, 1)
    S_LDG_E_64          R4, R24, 34432, CTRL_WR(0, 1)
    S_LDG_E_64          R6, R26, 34432, CTRL_WR(0, 2)

    MOE_IQ2_16_SCALES
    MOE_APPLY_SIGNS_AND_STS
%endmacro

; ----------------------------------------------------------------------------
; 2x4 warp grid 16-elem scale substep (IQ2_XS / IQ2_S): 8x IMMA.16816.S8
; Exact 0-ULP order: acc = FFMA(FFMA(dot_lo, sw_lo, dot_hi * sw_hi), dx, acc)
; ----------------------------------------------------------------------------
%macro MOE_Q8_16_SUBSTEP 1
%if %1 == 0
    S_LDSM_16_M88_4     R0, R107, 0x000, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R4, R107, 0x400, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R8, R109, 0x000, CTRL_WR(2, 1)
%endif
    S_LDS_64            R48, R111, (8*%1 + 0),     CTRL_WR(3, 1)
    S_LDS_64            R50, R111, (8*%1 + 128),   CTRL_WR(3, 1)
    S_LDS_64            R52, R111, (8*%1 + 256),   CTRL_WR(3, 1)
    S_LDS_64            R54, R111, (8*%1 + 384),   CTRL_WR(3, 1)
    S_LDS_64            R56, R112, (0x100*%1 + 0), CTRL_WR(3, 1)
    S_LDS_64            R58, R112, (0x100*%1 + 32),CTRL_WR(3, 2)

    ; Group 0 (rows 0..15): wait LDSM (bar 2) + prefetch addr RD (bar 4 on %1==0)
%if %1 == 0
    S_IMMA_16816_S8     R16, R0, R8,  R116, CTRL_WAIT(20, 1)
%else
    S_IMMA_16816_S8     R16, R0, R8,  R116, CTRL_WAIT(4, 1)
%endif
    S_IMMA_16816_S8     R20, R2, R9,  R116, CTRL_WR(5, 1)
    S_IMMA_16816_S8     R24, R0, R10, R116, CTRL_ALU(1)
    S_IMMA_16816_S8     R28, R2, R11, R116, CTRL_WR(4, 2)

    S_FADD_I            R16, R16, 0xcb400000, CTRL_WAIT(40, 1)
    %assign _k 1
    %rep 7
        S_FADD_I        (16 + _k), (16 + _k), 0xcb400000, CTRL_ALU(1)
        %assign _k _k + 1
    %endrep
    S_FMUL_R            R20, R20, R49, CTRL_ALU(1)
    S_FMUL_R            R21, R21, R49, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R51, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R51, CTRL_ALU(3)
    S_FFMA_R            R16, R16, R48, R20, CTRL_ALU(1)
    S_FFMA_R            R17, R17, R48, R21, CTRL_ALU(1)
    S_FFMA_R            R18, R18, R50, R22, CTRL_ALU(1)
    S_FFMA_R            R19, R19, R50, R23, CTRL_ALU(3)
    S_FFMA_R            R64, R16, R56, R64, CTRL_ALU(1)
    S_FFMA_R            R65, R17, R57, R65, CTRL_ALU(1)
    S_FFMA_R            R66, R18, R56, R66, CTRL_ALU(1)
    S_FFMA_R            R67, R19, R57, R67, CTRL_ALU(1)

    S_FADD_I            R24, R24, 0xcb400000, CTRL_WAIT(16, 1)
    %assign _k 9
    %rep 7
        S_FADD_I        (16 + _k), (16 + _k), 0xcb400000, CTRL_ALU(1)
        %assign _k _k + 1
    %endrep
    S_FMUL_R            R28, R28, R49, CTRL_ALU(1)
    S_FMUL_R            R29, R29, R49, CTRL_ALU(1)
    S_FMUL_R            R30, R30, R51, CTRL_ALU(1)
    S_FMUL_R            R31, R31, R51, CTRL_ALU(3)
    S_FFMA_R            R24, R24, R48, R28, CTRL_ALU(1)
    S_FFMA_R            R25, R25, R48, R29, CTRL_ALU(1)
    S_FFMA_R            R26, R26, R50, R30, CTRL_ALU(1)
    S_FFMA_R            R27, R27, R50, R31, CTRL_ALU(3)
    S_FFMA_R            R68, R24, R58, R68, CTRL_ALU(1)
    S_FFMA_R            R69, R25, R59, R69, CTRL_ALU(1)
    S_FFMA_R            R70, R26, R58, R70, CTRL_ALU(1)
    S_FFMA_R            R71, R27, R59, R71, CTRL_ALU(6)

    ; Group 1 (rows 16..31)
    S_IMMA_16816_S8     R16, R4, R8,  R116, CTRL_ALU(1)
    S_IMMA_16816_S8     R20, R6, R9,  R116, CTRL_WR(5, 1)
    S_IMMA_16816_S8     R24, R4, R10, R116, CTRL_ALU(1)
    S_IMMA_16816_S8     R28, R6, R11, R116, CTRL_WR(4, 2)

    S_FADD_I            R16, R16, 0xcb400000, CTRL_WAIT(32, 1)
    %assign _k 1
    %rep 7
        S_FADD_I        (16 + _k), (16 + _k), 0xcb400000, CTRL_ALU(1)
        %assign _k _k + 1
    %endrep
    S_FMUL_R            R20, R20, R53, CTRL_ALU(1)
    S_FMUL_R            R21, R21, R53, CTRL_ALU(1)
    S_FMUL_R            R22, R22, R55, CTRL_ALU(1)
    S_FMUL_R            R23, R23, R55, CTRL_ALU(3)
    S_FFMA_R            R16, R16, R52, R20, CTRL_ALU(1)
    S_FFMA_R            R17, R17, R52, R21, CTRL_ALU(1)
    S_FFMA_R            R18, R18, R54, R22, CTRL_ALU(1)
    S_FFMA_R            R19, R19, R54, R23, CTRL_ALU(3)
    S_FFMA_R            R72, R16, R56, R72, CTRL_ALU(1)
    S_FFMA_R            R73, R17, R57, R73, CTRL_ALU(1)
    S_FFMA_R            R74, R18, R56, R74, CTRL_ALU(1)
    S_FFMA_R            R75, R19, R57, R75, CTRL_ALU(1)

%if %1 == 0
    S_LDSM_16_M88_4     R0, R108, 0x000, CTRL_WR_WAIT(2, 16, 1)
    S_LDSM_16_M88_4     R4, R108, 0x400, CTRL_WR(2, 1)
    S_LDSM_16_M88_4     R8, R110, 0x000, CTRL_WR(2, 1)
    S_FADD_I            R24, R24, 0xcb400000, CTRL_ALU(1)
%else
    S_FADD_I            R24, R24, 0xcb400000, CTRL_WAIT(16, 1)
%endif
    %assign _k 9
    %rep 7
        S_FADD_I        (16 + _k), (16 + _k), 0xcb400000, CTRL_ALU(1)
        %assign _k _k + 1
    %endrep
    S_FMUL_R            R28, R28, R53, CTRL_ALU(1)
    S_FMUL_R            R29, R29, R53, CTRL_ALU(1)
    S_FMUL_R            R30, R30, R55, CTRL_ALU(1)
    S_FMUL_R            R31, R31, R55, CTRL_ALU(3)
    S_FFMA_R            R24, R24, R52, R28, CTRL_ALU(1)
    S_FFMA_R            R25, R25, R52, R29, CTRL_ALU(1)
    S_FFMA_R            R26, R26, R54, R30, CTRL_ALU(1)
    S_FFMA_R            R27, R27, R54, R31, CTRL_ALU(3)
    S_FFMA_R            R76, R24, R58, R76, CTRL_ALU(1)
    S_FFMA_R            R77, R25, R59, R77, CTRL_ALU(1)
    S_FFMA_R            R78, R26, R58, R78, CTRL_ALU(1)
    S_FFMA_R            R79, R27, R59, R79, CTRL_ALU(1)
%endmacro

; ----------------------------------------------------------------------------
; Generic MoE IMMA MMQ Instantiator (BM=64, BN=64, BK=64, 2x4 warp grid)
; %1 = kernel name, %2 = is_down (0=gu, 1=down), %3 = blk_stride,
; %4 = loader prefix, %5 = compute prefix (MMQ_Q8 or MOE_Q8_16), %6 = is_16sc
; ----------------------------------------------------------------------------
%macro EMIT_MOE_MMQ 6
%if %2 == 0
    %assign _M_N        512
    %assign _M_K        2048
    %assign _M_PITCH    (8 * (%3))
    %assign _M_STEPS    32
%else
    %assign _M_N        2048
    %assign _M_K        512
    %assign _M_PITCH    (2 * (%3))
    %assign _M_STEPS    8
%endif
%assign _M_EXP_BYTES    (4096 * (%3))
KERNEL %1
    S_S2R               R0,   SR_TID_X,   CTRL_WR(0, 1)
    S_S2R               R123, SR_CTAID_X, CTRL_WR(1, 1)     ; bm (0..N/64-1)
    S_S2R               R1,   SR_CTAID_Y, CTRL_WR(2, 1)     ; expert slot (0..255)
    S_S2R               R3,   SR_LANEID,  CTRL_WR(3, 1)
%if %2 == 0
    S_S2R               R2,   SR_CTAID_Z, CTRL_WR(4, 2)     ; 0=gate, 1=up
%else
    S_NOP               CTRL_ALU(2)
%endif

    ; Check bucket_cnt[ctaid.y] == 0 -> immediate early exit!
    S_MOV_C0            R4, 0x178, CTRL_ALU(1)
    S_MOV_C0            R5, 0x17c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R1, 4, R4, CTRL_WAIT(4, 6)      ; wait CTAID_Y (bar 2)
    S_LDG_E             R122, R4, 0, CTRL_WR(5, 2)
    S_ISETP_U32_I       CMP_EQ, P0, R122, 0, CTRL_WAIT_YLD(32, 13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_LOP3_I            R1, R122, 255, LOP3_AND, CTRL_ALU(1); expert_id
    S_SHF_R_U32_I       R122, R122, 8, CTRL_ALU(6)          ; cnt

    ; Wait remaining S2Rs (bars 0,1,3,4 = mask 27)
    S_MOV_I             R116, 0x4b400000, CTRL_WAIT(27, 1)
    S_MOV_I             R117, 0x4b400000, CTRL_ALU(1)
    S_MOV_I             R118, 0x4b400000, CTRL_ALU(1)
    S_MOV_I             R119, 0x4b400000, CTRL_ALU(1)
    S_MOV_C0            R102, 0x188, CTRL_ALU(1)            ; iq_va
    S_MOV_C0            R103, 0x18c, CTRL_ALU(1)

    ; Select W_base (R80:R81) & Y_base (R82:R83)
    S_MOV_C0            R80, 0x160, CTRL_ALU(1)
    S_MOV_C0            R81, 0x164, CTRL_ALU(1)
    S_MOV_C0            R82, 0x170, CTRL_ALU(1)
    S_MOV_C0            R83, 0x174, CTRL_ALU(5)
%if %2 == 0
    S_ISETP_U32_I       CMP_NE, P0, R2, 0, CTRL_YLD(13)
    S_MOV_C0            R80, 0x190, CTRL_ALU(1), PRED_P0
    S_MOV_C0            R81, 0x194, CTRL_ALU(1), PRED_P0
    S_MOV_C0            R82, 0x198, CTRL_ALU(1), PRED_P0
    S_MOV_C0            R83, 0x19c, CTRL_ALU(5), PRED_P0
%endif
    S_IMAD_WIDE_U32_I   R80, R1, _M_EXP_BYTES, R80, CTRL_ALU(6)

    ; Persistent bucket_slots row base (R84:R85) = bucket_slots + expert_id * slot_stride
    S_MOV_C0            R84, 0x180, CTRL_ALU(1)
    S_MOV_C0            R85, 0x184, CTRL_ALU(1)
    S_MOV_C0            R6,  0x1a8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R84, R1, R6, R84, CTRL_ALU(6)

    ; Persistent Q_base (R86:R87) and D4_base (R88:R89)
    S_MOV_C0            R86, 0x168, CTRL_ALU(1)
    S_MOV_C0            R87, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R88, 0x1a0, CTRL_ALU(1)
    S_MOV_C0            R89, 0x1a4, CTRL_ALU(1)

    ; Persistent predicates: P2=(tid<64), P3=(64<=tid<128)
    S_IADD3_I           R10, R0, -64, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P2, R0,  64, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P3, R10, 64, CTRL_ALU(6)

    ; Cooperative loader coords: row_ld = tid>>2 (0..63), c = tid&3 (0..3) -> R91
    S_SHF_R_U32_I       R8,  R0, 2, CTRL_ALU(1)
    S_LOP3_I            R91, R0, 3, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R10, R8, 1, CTRL_ALU(6)
    S_LOP3_I            R10, R10, 3, LOP3_AND, CTRL_ALU(6)
    ; B store offset (all 256 threads: row_ld in 0..63)
    S_LOP3_R            R11, R91, R10, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R11, R11, 4, CTRL_ALU(6)
    S_IMAD_I            R105, R8, 64, R11, CTRL_ALU(6)
    S_IADD3_I           R105, R105, MOE_BOFF, RZ, CTRL_ALU(1)
    ; A store offset (8-byte STS.64, high at ^ 0x20)
    S_SHF_R_U32_I       R11, R91, 1, CTRL_ALU(6)
    S_LOP3_R            R11, R11, R10, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R12, R91, 1, LOP3_AND, CTRL_ALU(5)
    S_SHL_I             R11, R11, 4, CTRL_ALU(6)
    S_IMAD_I            R11, R12, 8, R11, CTRL_ALU(6)
    S_IMAD_I            R104, R8, 64, R11, CTRL_ALU(6)

    ; Global A row base (R96:R97) = W_exp + (bm*64 + row_ld) * _M_PITCH
    S_IMAD_I            R11, R123, 64, R8, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R96, R11, _M_PITCH, R80, CTRL_ALU(6)

    ; Scale SMEM store offset (R106) and P2 global base (R100:R101 for P2)
    S_BRA               %%msc_p3, PRED_P3, CTRL_ALU(5)
    S_IMAD_I            R11, R123, 64, R0, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R100, R11, _M_PITCH, R80, CTRL_ALU(1)
%if %6
    S_SHL_I             R106, R0, 4, CTRL_ALU(6)            ; tid * 16 B
%else
    S_SHL_I             R106, R0, 2, CTRL_ALU(6)            ; tid * 4 B
%endif
    S_IADD3_I           R106, R106, MOE_WSC, RZ, CTRL_ALU(6)
    S_BRA               %%msc_done, PRED_PT, CTRL_ALU(5)
%%msc_p3:
    S_IADD3_I           R11, R0, -64, RZ, CTRL_ALU(6)       ; t_b (0..63)
    S_SHL_I             R106, R11, 2, CTRL_ALU(6)
    S_IADD3_I           R106, R106, MOE_DX, RZ, CTRL_ALU(6)
%%msc_done:

    ; Warp coords (2x4 grid): warp_m = warp>>2 (0..1), warp_n = warp&3 (0..3)
    S_SHF_R_U32_I       R14, R0, 5, CTRL_ALU(6)
    S_SHF_R_U32_I       R15, R14, 2, CTRL_ALU(1)            ; warp_m (0..1)
    S_LOP3_I            R16, R14, 3, LOP3_AND, CTRL_ALU(6)  ; warp_n (0..3)

    ; LDSM A offsets (each warp_m owns 32 rows = 0x800 B)
    S_LOP3_I            R17, R3, 15, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R18, R3, 4, CTRL_ALU(6)
    S_SHF_R_U32_I       R19, R17, 1, CTRL_ALU(6)
    S_LOP3_I            R19, R19, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R19, R18, R19, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R19, R19, 4, CTRL_ALU(6)
    S_IMAD_I            R19, R17, 64, R19, CTRL_ALU(6)
    S_IMAD_I            R107, R15, 0x800, R19, CTRL_ALU(6)
    S_LOP3_I            R108, R107, 0x20, LOP3_XOR, CTRL_ALU(2)

    ; LDSM B offsets (each warp_n owns 16 tokens = 0x400 B)
    S_LOP3_I            R17, R3, 7, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R19, R3, 3, CTRL_ALU(6)
    S_IMAD_I            R17, R18, 8, R17, CTRL_ALU(1)
    S_LOP3_I            R19, R19, 1, LOP3_AND, CTRL_ALU(6)
    S_SHF_R_U32_I       R20, R17, 1, CTRL_ALU(6)
    S_LOP3_I            R20, R20, 3, LOP3_AND, CTRL_ALU(6)
    S_LOP3_R            R20, R19, R20, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R20, R20, 4, CTRL_ALU(6)
    S_IMAD_I            R20, R17, 64, R20, CTRL_ALU(6)
    S_IMAD_I            R109, R16, 0x400, R20, CTRL_ALU(6)
    S_IADD3_I           R109, R109, MOE_BOFF, RZ, CTRL_ALU(6)
    S_LOP3_I            R110, R109, 0x20, LOP3_XOR, CTRL_ALU(2)

    ; Scale LDS offsets: g = lane>>2 (0..7), t = lane&3 (0..3)
    S_SHF_R_U32_I       R17, R3, 2, CTRL_ALU(1)
    S_LOP3_I            R18, R3, 3, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R111, R15, 32, R17, CTRL_ALU(6)     ; warp_m*32 + g
%if %6
    S_SHL_I             R111, R111, 4, CTRL_ALU(6)          ; * 16 B
%else
    S_SHL_I             R111, R111, 2, CTRL_ALU(6)          ; * 4 B
%endif
    S_IADD3_I           R111, R111, MOE_WSC, RZ, CTRL_ALU(6)
    S_SHL_I             R18, R18, 1, CTRL_ALU(6)            ; 2*t
    S_IMAD_I            R112, R16, 16, R18, CTRL_ALU(6)     ; warp_n*16 + 2*t
    S_SHL_I             R112, R112, 2, CTRL_ALU(6)
    S_IADD3_I           R112, R112, MOE_DX, RZ, CTRL_ALU(6)

    ; Save tid (R90) and epilogue STS base (R92) across tok_start loop
    S_MOV_R             R90, R0, CTRL_ALU(1)
    S_IMAD_I            R9,  R15, 32, R17, CTRL_ALU(1)      ; row = warp_m*32 + g
    S_LOP3_I            R8,  R3,  3, LOP3_AND, CTRL_ALU(5)  ; t
    S_SHL_I             R10, R8, 1, CTRL_ALU(1)             ; 2*t
    S_SHL_I             R11, R8, 3, CTRL_ALU(6)             ; 8*t
    S_IMAD_I            R10, R16, 16, R10, CTRL_ALU(1)      ; tok = warp_n*16 + 2*t
    S_LOP3_R            R9,  R9, R11, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R9,  R9, 2, CTRL_ALU(6)
    S_IMAD_I            R92, R10, 256, R9, CTRL_ALU(6)      ; ep STS base (g)

    S_MOV_I             R121, 0, CTRL_ALU(1)                ; tok_start = 0
    S_MOV_I             R114, _M_STEPS, CTRL_ALU(6)         ; total_steps

%%tok_lp:
    ; Zero 16 FP32 accumulators (R64..R79)
    %assign _z 64
    %rep 16
        S_MOV_I         _z, F32_ZERO, CTRL_ALU(1)
        %assign _z _z + 1
    %endrep

    ; P2 (tid < 64) loads 64 clamped slot IDs -> SMEM[MOE_SLOTS]
    S_BRA               %%sl_sync, PRED_NP2, CTRL_ALU(5)
    S_IADD3_I           R10, R122, -1, RZ, CTRL_ALU(1)      ; cnt - 1
    S_IADD3_R           R11, R121, R90, RZ, CTRL_ALU(5)     ; tok_start + tid
    S_IMIN_U32_R        R11, R11, R10, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R12, R11, 4, R84, CTRL_ALU(6)
    S_LDG_E             R14, R12, 0, CTRL_WR(0, 2)
    S_SHL_I             R15, R90, 2, CTRL_ALU(6)
    S_STS               R15, MOE_SLOTS, R14, CTRL_RD_WAIT(5, 1, 2)
    S_NOP               CTRL_WAIT(32, 1)
%%sl_sync:
    S_BAR_SYNC          CTRL_ALU(6)

    ; All 256 threads: compute R98:R99 = Q_base + tok_id * _M_K + c * 16
    S_SHF_R_U32_I       R10, R90, 2, CTRL_ALU(6)            ; row_b (0..63)
    S_SHL_I             R10, R10, 2, CTRL_ALU(6)
    S_LDS               R11, R10, MOE_SLOTS, CTRL_WR(0, 2)
%if %2 == 0
    S_SHF_R_U32_I       R11, R11, 3, CTRL_WAIT(1, 6)        ; tok = slot >> 3
%else
    S_NOP               CTRL_WAIT(1, 1)                     ; tok = slot
%endif
    S_IMAD_WIDE_U32_I   R98, R11, _M_K, R86, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R98, R91, 16, R98, CTRL_ALU(6)

    ; P3 (64<=tid<128): compute R100:R101 = D4_base + tok_id * (_M_K/32) * 4
    S_BRA               %%no_d4, PRED_NP3, CTRL_ALU(5)
    S_IADD3_I           R10, R90, -64, RZ, CTRL_ALU(6)      ; t_b (0..63)
    S_SHL_I             R10, R10, 2, CTRL_ALU(6)
    S_LDS               R11, R10, MOE_SLOTS, CTRL_WR(0, 2)
%if %2 == 0
    S_SHF_R_U32_I       R11, R11, 3, CTRL_WAIT(1, 6)
%else
    S_NOP               CTRL_WAIT(1, 1)
%endif
    S_IMAD_WIDE_U32_I   R100, R11, (_M_K / 8), R88, CTRL_ALU(6)
%%no_d4:

    ; Prologue: prefetch & store step 0 into write stage, flip write stage
    S_MOV_I             R113, 0, CTRL_ALU(6)
    %{4}_PREFETCH       R113
    %{4}_STORE
    S_LOP3_I            R104, R104, MOE_STG, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R105, R105, MOE_STG, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R106, R106, MOE_STG, LOP3_XOR, CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

%%mk_lp:
    S_IADD3_I           R16, R113, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P4, R16, R114, CTRL_YLD(13)
    S_BRA               %%mno_pf, PRED_NP4, CTRL_ALU(5)
    %{4}_PREFETCH       R16
%%mno_pf:
    %{5}_SUBSTEP 0
    %{5}_SUBSTEP 1
    S_BRA               %%mk_done, PRED_NP4, CTRL_ALU(5)
    S_IADD3_I           R113, R113, 1, RZ, CTRL_ALU(6)
    %{4}_STORE
    %assign _r 104
    %rep 9
        S_LOP3_I        _r, _r, MOE_STG, LOP3_XOR, CTRL_ALU(1)
        %assign _r _r + 1
    %endrep
    S_NOP               CTRL_ALU(5)
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               %%mk_lp, PRED_PT, CTRL_ALU(5)

%%mk_done:
    ; Epilogue: 64x64 f32 XOR-swizzled SMEM [0x0000..0x3FFF] -> coalesced STG.E.128
    S_NOP               CTRL_ALU(8)
    S_BAR_SYNC          CTRL_ALU(6)
    S_LOP3_I            R49, R92, 32, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R50, R92, 64, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R51, R92, 96, LOP3_XOR, CTRL_ALU(6)
    S_STS               R92, 0,    R64, CTRL_ALU(1)
    S_STS               R92, 256,  R65, CTRL_ALU(1)
    S_STS               R49, 0,    R66, CTRL_ALU(1)
    S_STS               R49, 256,  R67, CTRL_ALU(1)
    S_STS               R92, 2048, R68, CTRL_ALU(1)
    S_STS               R92, 2304, R69, CTRL_ALU(1)
    S_STS               R49, 2048, R70, CTRL_ALU(1)
    S_STS               R49, 2304, R71, CTRL_ALU(1)
    S_STS               R50, 0,    R72, CTRL_ALU(1)
    S_STS               R50, 256,  R73, CTRL_ALU(1)
    S_STS               R51, 0,    R74, CTRL_ALU(1)
    S_STS               R51, 256,  R75, CTRL_ALU(1)
    S_STS               R50, 2048, R76, CTRL_ALU(1)
    S_STS               R50, 2304, R77, CTRL_ALU(1)
    S_STS               R51, 2048, R78, CTRL_ALU(1)
    S_STS               R51, 2304, R79, CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)

    S_LOP3_I            R19, R90, 15, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R19, R19, 2, CTRL_ALU(6)            ; m_loc (0,4..60)
    S_IMAD_I            R21, R123, 64, R19, CTRL_ALU(6)     ; m_glob
    S_IMAD_WIDE_U32_I   R12, R21, 4, R82, CTRL_ALU(6)       ; &Y[0, m_glob]
    S_SHF_R_U32_I       R20, R90, 4, CTRL_ALU(1)            ; b_loc (0..15)
    S_MOV_I             R25, 0, CTRL_ALU(6)                 ; iter (0..3)
%%mep_lp:
    S_IADD3_R           R26, R121, R20, RZ, CTRL_ALU(6)     ; b_glob = tok_start + b_loc
    S_ISETP_U32_R       CMP_LT, P0, R26, R122, CTRL_YLD(13) ; b_glob < cnt
    S_SHL_I             R24, R20, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R23, R20, 1, CTRL_ALU(5)
    S_LDS               R30, R24, MOE_SLOTS, CTRL_WR(1, 1)  ; slot = SMEM[MOE_SLOTS + b_loc*4]
    S_LOP3_I            R23, R23, 3, LOP3_AND, CTRL_ALU(6)
    S_SHL_I             R23, R23, 3, CTRL_ALU(6)
    S_LOP3_R            R23, R19, R23, LOP3_XOR, CTRL_ALU(6)
    S_SHL_I             R23, R23, 2, CTRL_ALU(6)
    S_IMAD_I            R23, R20, 256, R23, CTRL_ALU(6)
    S_LDS_128           R32, R23, 0, CTRL_WR_WAIT(0, 4, 2)  ; wait prev STG RD bar 2
    S_IMAD_WIDE_U32_I   R28, R30, (_M_N * 4), R12, CTRL_WAIT(2, 6) ; wait slot LDS (bar 1)
    S_STG_E_128         R28, 0, R32, CTRL_RD_WAIT(2, 1, 4), PRED_P0
    S_IADD3_I           R20, R20, 16, RZ, CTRL_ALU(1)
    S_IADD3_I           R25, R25, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P1, R25, 4, CTRL_YLD(13)
    S_BRA               %%mep_lp, PRED_P1, CTRL_ALU(5)
    S_NOP               CTRL_WAIT(7, 1)

    ; Advance tok_start by 64; if more tokens remain, align write==read stage and loop!
    S_IADD3_I           R121, R121, 64, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R121, R122, CTRL_YLD(13)
    S_EXIT              PRED_NP0, CTRL_ALU(5)
    S_LOP3_I            R104, R104, MOE_STG, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R105, R105, MOE_STG, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I            R106, R106, MOE_STG, LOP3_XOR, CTRL_ALU(6)
    S_BAR_SYNC          CTRL_ALU(6)
    S_BRA               %%tok_lp, PRED_PT, CTRL_ALU(5)
    FINISH
%endmacro

EMIT_MOE_MMQ k_gsq_moe_mmq_gu_iq3s,     0, 110, MOE_IQ3S,   MMQ_Q8,    0
EMIT_MOE_MMQ k_gsq_moe_mmq_down_iq3s,   1, 110, MOE_IQ3S,   MMQ_Q8,    0
EMIT_MOE_MMQ k_gsq_moe_mmq_gu_iq3xxs,   0,  98, MOE_IQ3XXS, MMQ_Q8,    0
EMIT_MOE_MMQ k_gsq_moe_mmq_down_iq3xxs, 1,  98, MOE_IQ3XXS, MMQ_Q8,    0
EMIT_MOE_MMQ k_gsq_moe_mmq_gu_iq2xxs,   0,  66, MOE_IQ2XXS, MMQ_Q8,    0
EMIT_MOE_MMQ k_gsq_moe_mmq_gu_iq2xs,    0,  74, MOE_IQ2XS,  MOE_Q8_16, 1
EMIT_MOE_MMQ k_gsq_moe_mmq_gu_iq2s,     0,  82, MOE_IQ2S,   MOE_Q8_16, 1
EMIT_MOE_MMQ k_gsq_moe_mmq_down_iq2s,   1,  82, MOE_IQ2S,   MOE_Q8_16, 1
