; Chunked Gated DeltaNet for the 16/32-head, D=128 SM86 path.
; A 64 KiB record holds a 16-token chunk for one value head. State stays
; FP32, matrix operands use a BF16 high part and a BF16 rounded residual.
; Matrices with 128 value columns are stored transposed for MMA B loads.
; Prefix/beta/decay/end-decay: offsets 0/64/128/192. End decay: 256.
%define WY_LOWER   1024
%define WY_P       2048
%define WY_INV     3072
%define WY_DELTA   4096
%define WY_BASE   12288
%define WY_SOL    20480
%define WY_LAST   28672
%define WY_Q      36864
%define WY_K      45056
%define WY_KT     53248

; ABI shares Q,K,V,log decay,beta,state,out and shape fields with delta8.
; Argument 9 is the workspace, 10 the current chunk for recurrent launches.
%macro WY_RECORD 1
    SPECIAL R0,SR_TID_X
    SPECIAL R1,SR_CTAID_X
%if %1
    ARG32 R2,10
%else
    SPECIAL R2,SR_CTAID_Y
%endif
    SPECIAL R3,SR_CTAID_Z
    PTR R4,9
    S_IMAD_I R6,R2,32,R1,ALU
    ADDR R4,R4,R6,65536
%endmacro

; High 16 bits: bfloat16(x). Low 16 bits: bfloat16(x - high).
%macro WY_PACK 2
    S_SHF_R_U32_I R44,%2,16,ALU
    S_LOP3_I R44,R44,1,LOP3_AND,ALU
    S_IADD3_I R44,%2,32767,R44,ALU
    S_LOP3_I R44,R44,0xffff0000,LOP3_AND,ALU
    S_FSUB_R R45,%2,R44,ALU
    S_SHF_R_U32_I R46,R45,16,ALU
    S_LOP3_I R46,R46,1,LOP3_AND,ALU
    S_IADD3_I R45,R45,32767,R46,ALU
    S_PRMT_I %1,R45,0x7632,R44,ALU
%endmacro

KERNEL k_gsq_wy_pack
    WY_RECORD 0
    S_IMAD_I R6,R2,16,R3,ALU
    S_MOV_C0 R7,0x1a4,ALU
    S_ISETP_U32_R CMP_LT,P0,R6,R7,CTRL_YLD(13)
    S_LOP3_I R8,R1,15,LOP3_AND,ALU
    S_IMAD_I R8,R8,128,R0,ALU
    S_IMAD_I R8,R6,2048,R8,ALU
    PTR R10,0
    PTR R12,1
    ADDR R10,R10,R8,4
    ADDR R12,R12,R8,4
    S_MOV_I R20,0,ALU
    S_MOV_I R21,0,ALU
    S_LDG_E R20,R10,0,CTRL_WR(0,1),PRED_P0
    S_LDG_E R21,R12,0,CTRL_WR(0,2),PRED_P0
    S_FMUL_I R20,R20,F32_INV_SQRT128,READY
    WY_PACK R22,R20
    WY_PACK R23,R21
    S_IMAD_I R6,R3,128,R0,ALU
    S_IMAD_I R7,R0,16,R3,ALU
    ADDR R10,R4,R6,4
    ADDR R12,R4,R7,4
    PUT R10,WY_Q,R22
    PUT R10,WY_K,R23
    PUT R12,WY_KT,R23
    FINISH

KERNEL k_gsq_wy_prefix
    WY_RECORD 0
    S_LOP3_I R0,R0,15,LOP3_AND,ALU
    S_IMAD_I R6,R2,16,R0,ALU
    S_MOV_C0 R7,0x1a4,ALU
    S_ISETP_U32_R CMP_LT,P0,R6,R7,CTRL_YLD(13)
    S_IMAD_I R8,R6,32,R1,ALU
    PTR R10,3
    PTR R12,4
    ADDR R10,R10,R8,4
    ADDR R12,R12,R8,4
    S_MOV_I R20,0,ALU
    S_MOV_I R21,0,ALU
    S_LDG_E R20,R10,0,CTRL_WR(0,1),PRED_P0
    S_LDG_E R21,R12,0,CTRL_WR(0,2),PRED_P0
    S_SHL_I R8,R0,2,READY
    SPECIAL R9,SR_LANEID
    S_ISETP_U32_I CMP_LT,P2,R9,16,CTRL_YLD(13)
    ; Inclusive scan in log space. Preserve the parallel prefix tree.
    %assign offset 1
    %rep 4
        S_STS R8,0,R20,CTRL_RD(0,2),PRED_P2
        S_BAR_SYNC CTRL_WAIT(1,6)
        S_ISETP_U32_I CMP_GE,P1,R0,offset,CTRL_YLD(13)
        S_IADD3_I R9,R8,-4*offset,RZ,ALU
        S_LDS R22,R9,0,CTRL_WR(0,2),PRED_P1
        S_FADD_R R20,R20,R22,READY,PRED_P1
        S_BAR_SYNC ALU
        %assign offset offset*2
    %endrep
    S_STS R8,0,R20,CTRL_RD(0,2),PRED_P2
    S_BAR_SYNC CTRL_WAIT(1,6)
    S_EXIT PRED_NP2,ALU
    S_IMAD_I R9,R2,-16,R7,ALU
    S_ISETP_U32_I CMP_GT,P1,R9,16,CTRL_YLD(13)
    S_MOV_I R9,16,ALU,PRED_P1
    S_IADD3_I R9,R9,-1,RZ,ALU
    S_SHL_I R9,R9,2,ALU
    S_LDS R22,R9,0,CTRL_WR(0,2)
    S_FSUB_R R23,R22,R20,READY
    ADDR R10,R4,R0,4
    PUT R10,0,R20
    PUT R10,64,R21
    S_FMUL_I R20,R20,F32_LOG2E,ALU
    S_FMUL_I R22,R22,F32_LOG2E,ALU
    S_FMUL_I R23,R23,F32_LOG2E,ALU
    XU MUFU_EX2,R20,R20
    XU MUFU_EX2,R22,R22
    XU MUFU_EX2,R23,R23
    PUT R10,128,R20
    PUT R10,192,R23
    S_ISETP_U32_I CMP_EQ,P0,R0,0,CTRL_YLD(13)
    S_STG_E R4,256,R22,CTRL_RD(0,2),PRED_P0
    S_NOP READY
    FINISH

; MMA.16816: lane=4*g+t. A rows g,g+8, B row col_base+g.
; The four output coordinates use rows g,g+8 and columns 2t,2t+1.
%macro WY_TILE 1
    WY_RECORD %1
    S_SHF_R_U32_I R6,R0,2,ALU
    S_LOP3_I R7,R0,3,LOP3_AND,ALU
    S_SHL_I R7,R7,1,ALU
%if %1
    SPECIAL R8,SR_CTAID_Y
%else
    S_MOV_R R8,R3,ALU
%endif
    S_IMAD_I R9,R8,8,R7,ALU
    S_IMAD_I R8,R8,8,R6,ALU
%endmacro
%macro WY_ZERO 1
    %assign wz 0
    %rep 4
        S_MOV_I (%1+wz),0,CTRL_ALU(2)
        %assign wz wz+1
    %endrep
%endmacro
%macro WY_A 2
    ADDR R10,R4,R6,%1*4
    ADDR R10,R10,R7,4
    S_MOV_I R19,1,ALU
    ADDR R10,R10,R19,%2
%endmacro
%macro WY_B 2
    ADDR R12,R4,R8,%1*4
    ADDR R12,R12,R7,4
    S_MOV_I R19,1,ALU
    ADDR R12,R12,R19,%2
%endmacro
%macro WY_SPLIT 3
    S_PRMT_I %1,%3,0x7632,(%3+1),ALU
    S_PRMT_I %2,%3,0x5410,(%3+1),ALU
%endmacro
%macro WY_LOAD_A 2
    S_LDG_E_64 R20,R10,%2,CTRL_WR(0,1)
    S_LDG_E_64 R22,R10,%2+32*%1,CTRL_WR(0,1)
    S_LDG_E_64 R24,R10,%2+32,CTRL_WR(0,1)
    S_LDG_E_64 R26,R10,%2+32*%1+32,CTRL_WR(0,2)
    S_NOP READY
    WY_SPLIT R32,R36,R20
    WY_SPLIT R33,R37,R22
    WY_SPLIT R34,R38,R24
    WY_SPLIT R35,R39,R26
%endmacro
%macro WY_LOAD_B 1
    S_LDG_E_64 R28,R12,0,CTRL_WR(0,1)
    S_LDG_E_64 R30,R12,32,CTRL_WR(0,2)
    S_NOP READY
%if %1
    %assign wb 0
    %rep 4
        WY_PACK (R28+wb),(R28+wb)
        %assign wb wb+1
    %endrep
%endif
    WY_SPLIT R40,R42,R28
    WY_SPLIT R41,R43,R30
%endmacro
%macro WY_PRODUCT 1
    GSQ_BF_MMA %1,R36,R40,%1
    GSQ_BF_MMA %1,R32,R42,%1
    GSQ_BF_MMA %1,R32,R40,%1
%endmacro
; R64 = K B^T, R68 = Q B^T. The K and Q planes are adjacent.
%macro WY_PROJECT 1
    WY_A 128,WY_Q
    WY_ZERO R64
    WY_ZERO R68
    S_MOV_I R18,8,ALU
%%k:
    WY_LOAD_B %1
    WY_LOAD_A 128,8192
    WY_PRODUCT R64
    WY_LOAD_A 128,0
    WY_PRODUCT R68
    ADDR R10,R10,R19,64
    ADDR R12,R12,R19,64
    S_IADD3_I R18,R18,-1,RZ,ALU
    S_ISETP_U32_I CMP_NE,P1,R18,0,CTRL_YLD(13)
    S_BRA %%k,PRED_P1
%endmacro
%macro WY_RC 1
    S_IADD3_I R48,R6,8*(%1/2),RZ,ALU
    S_IADD3_I R49,R9,(%1&1),RZ,ALU
    ADDR R14,R4,R48,4
    S_IMAD_I R50,R49,16,R48,ALU
    ADDR R16,R4,R50,4
%endmacro
KERNEL k_gsq_wy_gram
    WY_TILE 0
    WY_B 128,WY_K
    WY_PROJECT 0
    %assign j 0
    %rep 4
        WY_RC j
        ADDR R10,R4,R49,4
        LOAD R51,R14,0
        LOAD R52,R10,0
        LOAD R53,R14,64
        S_FSUB_R R51,R51,R52,ALU
        S_FMUL_I R51,R51,F32_LOG2E,ALU
        XU MUFU_EX2,R51,R51
        S_FMUL_R R52,(R64+j),R51,ALU
        S_FMUL_R R52,R52,R53,ALU
        S_FMUL_R R54,(R68+j),R51,ALU
        S_ISETP_U32_R CMP_LE,P0,R48,R49,CTRL_YLD(13)
        S_MOV_I R52,0,ALU,PRED_P0
        S_ISETP_U32_R CMP_LT,P0,R48,R49,CTRL_YLD(13)
        S_MOV_I R54,0,ALU,PRED_P0
        S_IMAD_I R50,R48,16,R49,ALU
        ADDR R16,R4,R50,4
        WY_PACK R54,R54
        PUT R16,WY_LOWER,R52
        PUT R16,WY_P,R54
        %assign j j+1
    %endrep
    FINISH

; Invert I+lower in descending pivot order. A warp owns one row.
KERNEL k_gsq_wy_inverse
    WY_RECORD 0
    S_LOP3_I R6,R0,15,LOP3_AND,ALU
    ADDR R10,R4,R6,4
    ADDR R12,R10,R3,64
    LOAD R20,R12,WY_LOWER
    S_LOP3_I R20,R20,0x80000000,LOP3_XOR,ALU
    S_ISETP_U32_R CMP_EQ,P0,R6,R3,CTRL_YLD(13)
    S_MOV_I R20,F32_ONE,ALU,PRED_P0
    %assign p 14
    %rep 14
        S_SHFL_IDX R21,R20,p,WRITE0
        S_NOP READY
        S_ISETP_U32_I CMP_LE,P0,R3,p,CTRL_YLD(13)
        S_MOV_I R21,0,ALU,PRED_P0
        LOAD R22,R10,WY_LOWER+p*64
        S_ISETP_U32_I CMP_LT,P0,R6,p,CTRL_YLD(13)
        S_FFMA_NEGA_R R20,R21,R22,R20,ALU,PRED_P0
        %assign p p-1
    %endrep
    WY_PACK R20,R20
    S_ISETP_U32_I CMP_LT,P0,R0,16,CTRL_YLD(13)
    S_STG_E R12,WY_INV,R20,CTRL_RD(0,2),PRED_P0
    S_NOP READY
    FINISH

%macro WY_STATE 0
    PTR R12,5
    S_IMAD_I R18,R1,128,R8,ALU
    ADDR R12,R12,R18,512
    ADDR R12,R12,R7,4
%endmacro
%macro WY_TOKEN 1
    PTR R10,%1
    S_IMAD_I R51,R2,16,R48,ALU
    S_MOV_C0 R52,0x1a4,ALU
    S_ISETP_U32_R CMP_LT,P0,R51,R52,CTRL_YLD(13)
    S_IMAD_I R52,R1,128,R49,ALU
    ADDR R10,R10,R51,16384
    ADDR R10,R10,R52,4
%endmacro
KERNEL k_gsq_wy_project
    WY_TILE 1
    WY_STATE
    WY_PROJECT 1
    %assign j 0
    %rep 4
        WY_RC j
        WY_TOKEN 2
        S_MOV_I R53,0,ALU
        S_LDG_E R53,R10,0,CTRL_WR(0,2),PRED_P0
        S_NOP READY
        LOAD R54,R14,64
        LOAD R55,R14,128
        S_FFMA_NEGA_R R53,R55,(R64+j),R53,ALU
        S_FMUL_R R53,R53,R54,ALU
        S_FMUL_R R56,(R68+j),R55,ALU
        WY_PACK R53,R53
        PUT R16,WY_DELTA,R53
        PUT R16,WY_BASE,R56
        %assign j j+1
    %endrep
    FINISH

KERNEL k_gsq_wy_solve
    WY_TILE 1
    WY_A 16,WY_INV
    WY_B 16,WY_DELTA
    WY_ZERO R64
    WY_LOAD_A 16,0
    WY_LOAD_B 0
    WY_PRODUCT R64
    %assign j 0
    %rep 4
        WY_RC j
        WY_PACK R53,(R64+j)
        PUT R16,WY_SOL,R53
        %assign j j+1
    %endrep
    FINISH

KERNEL k_gsq_wy_output
    WY_TILE 1
    WY_A 16,WY_P
    WY_B 16,WY_SOL
    WY_ZERO R64
    WY_LOAD_A 16,0
    WY_LOAD_B 0
    WY_PRODUCT R64
    %assign j 0
    %rep 4
        WY_RC j
        WY_TOKEN 6
        LOAD R53,R16,WY_BASE
        S_FADD_R R53,R53,(R64+j),ALU
        S_STG_E R10,0,R53,CTRL_RD(0,2),PRED_P0
        S_NOP READY
        LOAD R54,R16,WY_SOL
        LOAD R55,R14,192
        S_SHL_I R56,R54,16,ALU
        S_LOP3_I R54,R54,0xffff0000,LOP3_AND,ALU
        S_FADD_R R54,R54,R56,ALU
        S_FMUL_R R54,R54,R55,ALU
        WY_PACK R54,R54
        PUT R16,WY_LAST,R54
        %assign j j+1
    %endrep
    FINISH

KERNEL k_gsq_wy_update
    WY_TILE 1
    WY_A 16,WY_KT
    ADDR R10,R10,R3,1024
    WY_B 16,WY_LAST
    PTR R14,5
    S_IMAD_I R16,R1,128,R9,ALU
    S_IMAD_I R17,R3,16,R6,ALU
    ADDR R14,R14,R16,512
    ADDR R14,R14,R17,4
    LOAD R18,R4,256
    %assign j 0
    %rep 4
        LOAD (R64+j),R14,512*(j&1)+32*(j/2)
        S_FMUL_R (R64+j),(R64+j),R18,ALU
        %assign j j+1
    %endrep
    WY_LOAD_A 16,0
    WY_LOAD_B 0
    WY_PRODUCT R64
    ; STG has no HMMA forwarding path. Wait for the first accumulator
    ; pair to reach the register file before handing it to the LSU.
    S_NOP CTRL_YLD(13)
    %assign j 0
    %rep 4
        PUT R14,512*(j&1)+32*(j/2),(R64+j)
        %assign j j+1
    %endrep
    FINISH

%ifndef SASS_SM120
; ============================================================================
; Fused Register-Resident Chunked DeltaNet WY Recurrence (k_gsq_wy_recur):
;   Replaces 4 per-chunk kernels (project + solve + output + update) x up to 8
;   chunks with ONE launch! Keeps ssm_state[8, 128] resident in 32 FP32 regs
;   (R96..R127) across all chunks of the slice, shares Q/K/KT/INV/P across 4
;   warps (32 V-cols) in CTA SMEM, and keeps DELTA/BASE/SOL/LAST 100% on-chip!
;
;   grid = (32, 4, 1), block = (128, 1, 1) [4 warps = 4 v_blks = 32 V-cols],
;   regs = 144 (max R137 -> 3 CTAs/SM), smem = 0x5400 (21504 B, smem_cfg = 17).
;   SMEM layout:
;     0x0000..0x1FFF  Q[16,128] (during PROJECT) / KT[128,16] (during UPDATE)
;     0x2000..0x3FFF  K[16,128] (during PROJECT)
;     0x4000..0x43FF  INV[16,16]
;     0x4400..0x47FF  P[16,16]
;     0x4800..0x4FFF  4 x 512 B per-warp scratch (S_kb transpose / DELTA / SOL / LAST)
;     0x5000..0x5103  chunk scalars (prefix/beta/decay/end_decay_tok/end_decay)
; ============================================================================
%macro WYR_LOAD_A_SM 2
    ; Load 16x16 A tile from SMEM (base offset reg %1 + imm %2, row stride 128 if %1==136 else 16)
    %if %1 == 136
        S_LDS_64 R20, %1, (%2 + 0),    CTRL_WR(0, 1)
        S_LDS_64 R22, %1, (%2 + 4096), CTRL_WR(0, 1)
        S_LDS_64 R24, %1, (%2 + 32),   CTRL_WR(0, 1)
        S_LDS_64 R26, %1, (%2 + 4128), CTRL_WR(0, 2)
    %else
        S_LDS_64 R20, %1, (%2 + 0),    CTRL_WR(0, 1)
        S_LDS_64 R22, %1, (%2 + 512),  CTRL_WR(0, 1)
        S_LDS_64 R24, %1, (%2 + 32),   CTRL_WR(0, 1)
        S_LDS_64 R26, %1, (%2 + 544),  CTRL_WR(0, 2)
    %endif
    S_NOP READY
    WY_SPLIT R32, R36, R20
    WY_SPLIT R33, R37, R22
    WY_SPLIT R34, R38, R24
    WY_SPLIT R35, R39, R26
%endmacro

%macro WYR_LOAD_B_SM 1
    ; Load 8x16 B tile from per-warp 512 B scratch (135); if %1 == 1, WY_PACK f32 -> bf16+res!
    S_LDS_64 R28, 135, 0,  CTRL_WR(0, 1)
    S_LDS_64 R30, 135, 32, CTRL_WR(0, 2)
    S_NOP READY
%if %1
    %assign _wb 0
    %rep 4
        WY_PACK (R28+_wb), (R28+_wb)
        %assign _wb _wb + 1
    %endrep
%endif
    WY_SPLIT R40, R42, R28
    WY_SPLIT R41, R43, R30
%endmacro

KERNEL k_gsq_wy_recur
    S_S2R R0,  SR_TID_X,   CTRL_WR(0, 1)                ; tid (0..127)
    S_S2R R1,  SR_CTAID_X, CTRL_WR(1, 1)                ; h (0..31)
    S_S2R R10, SR_CTAID_Y, CTRL_WR(2, 1)                ; v_grp (0..3)
    S_MOV_C0 R61, 0x1a4, CTRL_ALU(1)                    ; sub_b (1..128)
    S_MOV_C0 R4,  0x1a8, CTRL_ALU(1)                    ; rec_base = args[9] (s_moe_out)
    S_MOV_C0 R5,  0x1ac, CTRL_ALU(1)
    S_MOV_C0 R88, 0x188, CTRL_ALU(1)                    ; ssm_state = args[5]
    S_MOV_C0 R89, 0x18c, CTRL_ALU(1)
    S_MOV_C0 R90, 0x170, CTRL_ALU(1)                    ; sv = args[2]
    S_MOV_C0 R91, 0x174, CTRL_ALU(1)
    S_MOV_C0 R92, 0x190, CTRL_ALU(1)                    ; sout = args[6]
    S_MOV_C0 R93, 0x194, CTRL_ALU(6)

    ; Wait S2R bars 0..2 (mask 7)
    S_SHF_R_U32_I R3, R0, 5, CTRL_WAIT(7, 1)            ; warp (0..3)
    S_LOP3_I      R11, R0, 31, LOP3_AND, CTRL_ALU(1)    ; lane (0..31)
    S_IADD3_I     R60, R61, 15, RZ, CTRL_ALU(5)
    S_SHF_R_U32_I R60, R60, 4, CTRL_ALU(1)              ; n_chunks = ceil(sub_b / 16)
    S_SHF_R_U32_I R6, R11, 2, CTRL_ALU(1)               ; g = lane >> 2 (0..7)
    S_LOP3_I      R7, R11, 3, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I      R8, R10, 4, R3, CTRL_ALU(5)           ; v_blk = v_grp*4 + warp (0..15)
    S_SHL_I       R7, R7, 1, CTRL_ALU(6)                ; 2*t (0,2,4,6)
    S_IMAD_I      R9, R8, 8, R7, CTRL_ALU(6)            ; v_col_base = v_blk*8 + 2*t

    ; Base pointers: rec_ptr (R4:5) for chunk 0, ssm_state (R88:89), sv (R90:91), sout (R92:93)
    S_IMAD_WIDE_U32_I R4, R1, 65536, R4, CTRL_ALU(1)    ; rec_ptr = s_moe_out + h*65536
    S_IMAD_I R12, R1, 128, R9, CTRL_ALU(6)              ; h*128 + v_col_base
    S_IMAD_WIDE_U32_I R90, R12, 4,   R90, CTRL_ALU(1)   ; sv + (h*128 + v_col_base)*4
    S_IMAD_WIDE_U32_I R92, R12, 4,   R92, CTRL_ALU(1)   ; sout + (h*128 + v_col_base)*4
    S_IMAD_WIDE_U32_I R88, R12, 512, R88, CTRL_ALU(6)   ; ssm_state + (h*128 + v_col_base)*512
    S_IMAD_WIDE_U32_I R88, R6,  4,   R88, CTRL_ALU(6)   ; + g*4

    ; Persistent SMEM offsets (128..137)
    S_SHL_I  128, R0, 4, CTRL_ALU(1)                    ; tid * 16 (LDG/STS 128)
    S_SHL_I  129, R0, 3, CTRL_ALU(1)                    ; tid * 8  (LDG/STS 64)
    S_SHL_I  130, R0, 2, CTRL_ALU(1)                    ; tid * 4  (scalars)
    S_SHL_I  131, R3, 9, CTRL_ALU(5)                    ; warp * 512
    S_IADD3_I 131, 131, 0x4800, RZ, CTRL_ALU(6)         ; warp_sm
    S_IMAD_I  134, R7, 64, 131, CTRL_ALU(1)             ; warp_sm + (2*t)*64
    S_IMAD_I  135, R6, 64, 131, CTRL_ALU(5)             ; warp_sm + g*64
    S_IMAD_I  134, R6, 4,  134, CTRL_ALU(1)             ; + g*4 (write [v=2t, k=g])
    S_IMAD_I  135, R7, 4,  135, CTRL_ALU(1)             ; + (2*t)*4 (read [v=g, k=2t])
    S_IMAD_I  136, R6, 512, RZ, CTRL_ALU(1)
    S_IMAD_I  137, R6, 64,  RZ, CTRL_ALU(5)
    S_IMAD_I  136, R7, 4,  136, CTRL_ALU(1)             ; g*512 + (2*t)*4 (Q/K)
    S_IMAD_I  137, R7, 4,  137, CTRL_ALU(1)             ; g*64  + (2*t)*4 (INV/P/KT)

    ; Load entire ssm_state[8, 128] ONCE into R96..R127 (32 FP32 regs in [k=g, v=2*t] layout!)
    %assign _kb 0
    %rep 8
        S_LDG_E (96 + 4*_kb + 0), R88, (_kb*64 + 0),   CTRL_WR(0, 1)
        S_LDG_E (96 + 4*_kb + 1), R88, (_kb*64 + 512), CTRL_WR(1, 1)
        S_LDG_E (96 + 4*_kb + 2), R88, (_kb*64 + 32),  CTRL_WR(2, 1)
        S_LDG_E (96 + 4*_kb + 3), R88, (_kb*64 + 544), CTRL_WR(3, 2)
        %assign _kb _kb + 1
    %endrep
    S_MOV_I R2, 0, CTRL_WAIT(15, 6)                     ; chunk = 0 (wait all state loads!)

.wyr_chunk:
    ; Cooperatively load Q (8K -> 0x0000), K (8K -> 0x2000), INV (1K -> 0x4000),
    ; P (1K -> 0x4400), and scalars (260 B -> 0x5000) into CTA SMEM!
    S_IMAD_WIDE_U32_I R10, 128, 1, R4, CTRL_ALU(1)      ; rec + tid*16
    S_IMAD_WIDE_U32_I R12, 129, 1, R4, CTRL_ALU(1)      ; rec + tid*8
    S_IMAD_WIDE_U32_I R14, 130, 1, R4, CTRL_ALU(5)      ; rec + tid*4
    S_ISETP_U32_I CMP_LT, P4, R0, 65, CTRL_YLD(13)      ; tid < 65 (260 B header)
    ; Q -> 0x0000..0x1FFF, K -> 0x2000..0x3FFF (2x2048 B at a time)
    S_LDG_E_128 R72, R10, (WY_Q + 0),    CTRL_WR(0, 1)
    S_LDG_E_128 R76, R10, (WY_Q + 2048), CTRL_WR(1, 1)
    S_LDG_E_64  R20, R12, WY_INV,        CTRL_WR(2, 1)
    S_LDG_E_64  R22, R12, WY_P,          CTRL_WR(3, 1)
    S_LDG_E     R24, R14, 0,             CTRL_WR(4, 2), PRED_P4
    S_STS_128 128, 0,      R72, CTRL_RD_WAIT(5, 1, 1)
    S_STS_128 128, 2048,   R76, CTRL_RD_WAIT(5, 2, 1)
    S_STS_64  129, 0x4000, R20, CTRL_RD_WAIT(5, 4, 1)
    S_STS_64  129, 0x4400, R22, CTRL_RD_WAIT(5, 8, 1)
    S_STS     130, 0x5000, R24, CTRL_RD_WAIT(5, 16, 2), PRED_P4
    S_NOP CTRL_WAIT(32, 1)
    S_LDG_E_128 R72, R10, (WY_Q + 4096), CTRL_WR(0, 1)
    S_LDG_E_128 R76, R10, (WY_Q + 6144), CTRL_WR(1, 1)
    S_LDG_E_128 R20, R10, (WY_K + 0),    CTRL_WR(2, 1)
    S_LDG_E_128 R24, R10, (WY_K + 2048), CTRL_WR(3, 2)
    S_STS_128 128, 4096,   R72, CTRL_RD_WAIT(5, 1, 1)
    S_STS_128 128, 6144,   R76, CTRL_RD_WAIT(5, 2, 1)
    S_STS_128 128, 0x2000, R20, CTRL_RD_WAIT(5, 4, 1)
    S_STS_128 128, 0x2800, R24, CTRL_RD_WAIT(5, 8, 2)
    S_NOP CTRL_WAIT(32, 1)
    S_LDG_E_128 R72, R10, (WY_K + 4096), CTRL_WR(0, 1)
    S_LDG_E_128 R76, R10, (WY_K + 6144), CTRL_WR(1, 2)
    S_STS_128 128, 0x3000, R72, CTRL_RD_WAIT(5, 1, 1)
    S_STS_128 128, 0x3800, R76, CTRL_RD_WAIT(5, 2, 2)
    S_BAR_SYNC CTRL_WAIT(32, 6)

    ; ---- STAGE 1: PROJECT (R64 = K @ S^T, R68 = Q @ S^T, unrolled kb = 0..7) ----
    WY_ZERO R64
    WY_ZERO R68
    %assign _kb 0
    %rep 8
        ; Transpose S[_kb] ([k=g, v=2*t] -> [v=g, k=2*t]) via 512 B per-warp SMEM
        S_STS 134, 0,  (96 + 4*_kb + 0), CTRL_RD(5, 1)
        S_STS 134, 64, (96 + 4*_kb + 1), CTRL_RD(5, 1)
        S_STS 134, 32, (96 + 4*_kb + 2), CTRL_RD(5, 1)
        S_STS 134, 96, (96 + 4*_kb + 3), CTRL_RD(5, 2)
        S_BAR_SYNC CTRL_WAIT(32, 6)
        WYR_LOAD_B_SM 1
        WYR_LOAD_A_SM 136, (0x2000 + _kb*64)            ; K[_kb]
        WY_PRODUCT R64
        WYR_LOAD_A_SM 136, (_kb*64)                     ; Q[_kb]
        WY_PRODUCT R68
        %if _kb < 7
            S_BAR_SYNC CTRL_ALU(6)
        %endif
        %assign _kb _kb + 1
    %endrep
    S_NOP CTRL_YLD(13)

    ; Compute DELTA -> per-warp SMEM (134) & BASE -> R80..R83 (stays in registers!)
    ; Also cooperatively load KT[128,16] -> 0x0000..0x1FFF while we sync!
    S_IMAD_I  R48, R2, 16, R6, CTRL_ALU(6)              ; tok0 = chunk*16 + g
    S_IADD3_I R49, R48, 8, RZ, CTRL_ALU(5)              ; tok2 = tok0 + 8
    S_ISETP_U32_R CMP_LT, P5, R48, R61, CTRL_ALU(1)     ; P5 = (tok0 < sub_b)
    S_ISETP_U32_R CMP_LT, P6, R49, R61, CTRL_YLD(13)    ; P6 = (tok2 < sub_b)
    S_IMAD_WIDE_U32_I R10, R48, 16384, R90, CTRL_ALU(1) ; &sv[tok0, h, v_col_base]
    S_SHL_I   R50, R6, 2, CTRL_ALU(5)                   ; g * 4 (scalar SMEM off)
    S_MOV_I   R52, 0, CTRL_ALU(1)
    S_MOV_I   R53, 0, CTRL_ALU(1)
    S_MOV_I   R54, 0, CTRL_ALU(1)
    S_MOV_I   R55, 0, CTRL_ALU(5)
    S_LDG_E_64 R52, R10, 0,      CTRL_WR(0, 1), PRED_P5 ; v[j=0,1]
    S_LDG_E_64 R54, R10, 131072, CTRL_WR(1, 1), PRED_P6 ; v[j=2,3]
    S_LDS R56, R50, (0x5000 + 64),  CTRL_WR(2, 1)       ; beta_g
    S_LDS R57, R50, (0x5000 + 128), CTRL_WR(2, 1)       ; decay_g
    S_LDS R58, R50, (0x5000 + 96),  CTRL_WR(3, 1)       ; beta_g8
    S_LDS R59, R50, (0x5000 + 160), CTRL_WR(3, 2)       ; decay_g8

    ; j=0,1 (wait bars 0 & 2 = mask 5)
    S_FFMA_NEGA_R R52, R57, R64, R52, CTRL_WAIT(5, 1)
    S_FFMA_NEGA_R R53, R57, R65, R53, CTRL_ALU(1)
    S_FMUL_R      R80, R68, R57, CTRL_ALU(1)            ; BASE[0]
    S_FMUL_R      R81, R69, R57, CTRL_ALU(5)            ; BASE[1]
    S_FMUL_R      R52, R52, R56, CTRL_ALU(1)
    S_FMUL_R      R53, R53, R56, CTRL_ALU(6)
    WY_PACK R52, R52
    WY_PACK R53, R53

    ; j=2,3 (wait bars 1 & 3 = mask 10)
    S_FFMA_NEGA_R R54, R59, R66, R54, CTRL_WAIT(10, 1)
    S_FFMA_NEGA_R R55, R59, R67, R55, CTRL_ALU(1)
    S_FMUL_R      R82, R70, R59, CTRL_ALU(1)            ; BASE[2]
    S_FMUL_R      R83, R71, R59, CTRL_ALU(5)            ; BASE[3]
    S_FMUL_R      R54, R54, R58, CTRL_ALU(1)
    S_FMUL_R      R55, R55, R58, CTRL_ALU(6)
    WY_PACK R54, R54
    WY_PACK R55, R55

    S_BAR_SYNC CTRL_ALU(6)                              ; wait all warps done reading S[7] & Q
    S_STS 134, 0,  R52, CTRL_RD(5, 1)                   ; DELTA[0..3] -> per-warp SMEM
    S_STS 134, 64, R53, CTRL_RD(5, 1)
    S_STS 134, 32, R54, CTRL_RD(5, 1)
    S_STS 134, 96, R55, CTRL_RD(5, 2)
    ; Also load KT (8 KB -> 0x0000..0x1FFF) right now!
    S_IMAD_WIDE_U32_I R10, 128, 1, R4, CTRL_WAIT(32, 6)
    S_LDG_E_128 R72, R10, (WY_KT + 0),    CTRL_WR(0, 1)
    S_LDG_E_128 R76, R10, (WY_KT + 2048), CTRL_WR(1, 1)
    S_LDG_E_128 R20, R10, (WY_KT + 4096), CTRL_WR(2, 1)
    S_LDG_E_128 R24, R10, (WY_KT + 6144), CTRL_WR(3, 2)
    S_STS_128 128, 0,    R72, CTRL_RD_WAIT(5, 1, 1)
    S_STS_128 128, 2048, R76, CTRL_RD_WAIT(5, 2, 1)
    S_STS_128 128, 4096, R20, CTRL_RD_WAIT(5, 4, 1)
    S_STS_128 128, 6144, R24, CTRL_RD_WAIT(5, 8, 2)
    S_BAR_SYNC CTRL_WAIT(32, 6)

    ; ---- STAGE 2: SOLVE (R64 = INV @ DELTA^T) -> SOL in R84..R87 & per-warp SMEM ----
    WY_ZERO R64
    WYR_LOAD_A_SM 137, 0x4000                           ; INV
    WYR_LOAD_B_SM 0                                     ; DELTA
    WY_PRODUCT R64
    S_NOP CTRL_YLD(13)
    WY_PACK R84, R64
    WY_PACK R85, R65
    WY_PACK R86, R66
    WY_PACK R87, R67
    S_BAR_SYNC CTRL_ALU(6)
    S_STS 134, 0,  R84, CTRL_RD(5, 1)                   ; SOL -> per-warp SMEM
    S_STS 134, 64, R85, CTRL_RD(5, 1)
    S_STS 134, 32, R86, CTRL_RD(5, 1)
    S_STS 134, 96, R87, CTRL_RD(5, 2)
    S_BAR_SYNC CTRL_WAIT(32, 6)

    ; ---- STAGE 3: OUTPUT (sout = BASE + P @ SOL^T) & LAST -> per-warp SMEM ----
    WY_ZERO R68
    WYR_LOAD_A_SM 137, 0x4400                           ; P
    WYR_LOAD_B_SM 0                                     ; SOL
    WY_PRODUCT R68
    S_LDS R56, R50, (0x5000 + 192), CTRL_WR(0, 1)       ; end_decay_tok[g]
    S_LDS R57, R50, (0x5000 + 224), CTRL_WR(1, 1)       ; end_decay_tok[g+8]
    S_IMAD_WIDE_U32_I R12, R48, 16384, R92, CTRL_ALU(1) ; &sout[tok0, h, v_col_base]
    S_NOP CTRL_YLD(13)

    S_FADD_R R80, R80, R68, CTRL_ALU(1)
    S_FADD_R R81, R81, R69, CTRL_ALU(1)
    S_FADD_R R82, R82, R70, CTRL_ALU(1)
    S_FADD_R R83, R83, R71, CTRL_ALU(6)
    S_STG_E_64 R12, 0,      R80, CTRL_RD(4, 1), PRED_P5
    S_STG_E_64 R12, 131072, R82, CTRL_RD(4, 2), PRED_P6

    ; Unpack SOL (R84..R87) * end_decay_tok -> WY_PACK -> LAST in per-warp SMEM!
    S_SHL_I  R52, R84, 16, CTRL_ALU(1)
    S_SHL_I  R53, R85, 16, CTRL_ALU(1)
    S_SHL_I  R54, R86, 16, CTRL_ALU(1)
    S_SHL_I  R55, R87, 16, CTRL_ALU(1)
    S_LOP3_I R84, R84, 0xffff0000, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I R85, R85, 0xffff0000, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I R86, R86, 0xffff0000, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I R87, R87, 0xffff0000, LOP3_AND, CTRL_ALU(6)
    S_FADD_R R52, R84, R52, CTRL_WAIT(1, 1)             ; wait end_decay_tok[g]
    S_FADD_R R53, R85, R53, CTRL_ALU(1)
    S_FADD_R R54, R86, R54, CTRL_WAIT(2, 1)             ; wait end_decay_tok[g+8]
    S_FADD_R R55, R87, R55, CTRL_ALU(6)
    S_FMUL_R R52, R52, R56, CTRL_ALU(1)
    S_FMUL_R R53, R53, R56, CTRL_ALU(1)
    S_FMUL_R R54, R54, R57, CTRL_ALU(1)
    S_FMUL_R R55, R55, R57, CTRL_ALU(6)
    WY_PACK R52, R52
    WY_PACK R53, R53
    WY_PACK R54, R54
    WY_PACK R55, R55
    S_BAR_SYNC CTRL_WAIT(16, 6)                         ; wait STG RD bar 4 & SOL readers
    S_STS 134, 0,  R52, CTRL_RD(5, 1)                   ; LAST -> per-warp SMEM
    S_STS 134, 64, R53, CTRL_RD(5, 1)
    S_STS 134, 32, R54, CTRL_RD(5, 1)
    S_STS 134, 96, R55, CTRL_RD(5, 2)
    S_BAR_SYNC CTRL_WAIT(32, 6)

    ; ---- STAGE 4: UPDATE (S = end_decay * S + KT @ LAST^T, directly in R96..R127!) ----
    S_LDS R58, RZ, 0x5100, CTRL_WR(1, 1)                ; end_decay
    WYR_LOAD_B_SM 0                                     ; LAST -> R40..R43 (reused x8!)
    S_NOP CTRL_WAIT(2, 1)
    %assign _kb 0
    %rep 8
        S_FMUL_R (96 + 4*_kb + 0), (96 + 4*_kb + 0), R58, CTRL_ALU(1)
        S_FMUL_R (96 + 4*_kb + 1), (96 + 4*_kb + 1), R58, CTRL_ALU(1)
        S_FMUL_R (96 + 4*_kb + 2), (96 + 4*_kb + 2), R58, CTRL_ALU(1)
        S_FMUL_R (96 + 4*_kb + 3), (96 + 4*_kb + 3), R58, CTRL_ALU(1)
        WYR_LOAD_A_SM 137, (_kb * 1024)                 ; KT[_kb]
        WY_PRODUCT (96 + 4*_kb)
        %assign _kb _kb + 1
    %endrep
    S_NOP CTRL_YLD(13)

    ; Advance chunk += 1, rec_ptr += 32 * 65536 (2 MiB)
    S_IADD3_I R2, R2, 1, RZ, CTRL_ALU(1)
    S_MOV_I   R18, 2097152, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I R4, R18, 1, R4, CTRL_ALU(1)
    S_ISETP_U32_R CMP_LT, P0, R2, R60, CTRL_YLD(13)
    S_BRA .wyr_done, PRED_NP0, CTRL_ALU(5)
    S_BAR_SYNC CTRL_ALU(6)
    S_BRA .wyr_chunk, PRED_PT, CTRL_ALU(5)

.wyr_done:
    ; Write updated ssm_state[8, 128] back ONCE!
    %assign _kb 0
    %rep 8
        S_STG_E R88, (_kb*64 + 0),   (96 + 4*_kb + 0), CTRL_RD(5, 1)
        S_STG_E R88, (_kb*64 + 512), (96 + 4*_kb + 1), CTRL_RD(5, 1)
        S_STG_E R88, (_kb*64 + 32),  (96 + 4*_kb + 2), CTRL_RD(5, 1)
        S_STG_E R88, (_kb*64 + 544), (96 + 4*_kb + 3), CTRL_RD(5, 2)
        %assign _kb _kb + 1
    %endrep
    S_NOP CTRL_WAIT(32, 1)
    FINISH
%endif
