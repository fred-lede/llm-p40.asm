; One warp per (row, token). Consume the 256-element chunks in the
; supplied Stream-K or mmq_few order, keeping the 32-element IMMA scale
; groups strictly sequential within each partial. Integer DP4A sums are exact.
; %3 = 0: wide Stream-K (mmq.cuh); %3 = 1: mmq_few (block-factored d/dmin).
; args: Y, planar Q8/IQ4 or GGUF K weights, Q, D4/DS4, plan, N, K,
; pitch, optional gate, flags. Register limit 64.
%macro GSQ_STREAM 3
KERNEL %1
    SPECIAL R0,SR_LANEID
    SPECIAL R1,SR_CTAID_X
    SPECIAL R2,SR_CTAID_Y
    PTR R4,0
    PTR R6,1
    PTR R8,2
    PTR R10,3
    PTR R12,4
    ARG32 R14,5
    ARG32 R3,6
    ARG32 R15,7
    S_IMAD_R R19,R2,R14,R1,ALU
    ADDR R4,R4,R19,4
    S_IMAD_WIDE_U32_R R6,R1,R15,R6,ALU
    S_IMAD_WIDE_U32_R R8,R2,R3,R8,ALU
    S_SHF_R_U32_I R16,R3,8,ALU
    S_SHF_R_U32_I R17,R0,2,ALU
    ARG32 R20,10
    ARG32 R21,11
    S_ISETP_U32_I CMP_EQ,P0,R21,0,CTRL_YLD(13)
    S_BRA %%plan_ready,PRED_P0
    S_MOV_I R22,0,ALU
    S_MOV_R R23,R2,ALU
%%div_j:
    S_ISETP_U32_R CMP_LT,P0,R23,R20,CTRL_YLD(13)
    S_BRA %%div_done,PRED_P0
    S_ISUB_R R23,R23,R20,ALU
    S_IADD3_I R22,R22,1,RZ,ALU
    S_BRA %%div_j,PRED_PT
%%div_done:
    S_SHF_R_U32_I R19,R1,7,ALU
    S_IMAD_R R19,R19,R21,R22,ALU
    S_IMAD_R R19,R19,R16,RZ,ALU
    ADDR R12,R12,R19,4
%%plan_ready:
    S_SHF_R_U32_I R19,R3,3,ALU
    S_IMAD_WIDE_U32_R R10,R2,R19,R10,ALU
    ADDR R10,R10,R17,4
%if %2 < 12
    ADDR R24,R6,R3,1
    ADDR R24,R24,R17,%2
    ADDR R6,R6,R0,8
%endif
    ADDR R8,R8,R0,8
    S_MOV_I R18,0,ALU
    S_MOV_I R40,0,ALU
    S_MOV_I R41,0,ALU
%%step:
    ADDR R28,R12,R18,4
    LOAD R42,R28,0
    S_LOP3_I R19,R42,127,LOP3_AND,ALU
    ADDR R22,R8,R19,256
    ADDR R26,R10,R19,32
%if %2 < 12
    ADDR R20,R6,R19,256
    ADDR R28,R24,R19,8*%2
    S_LDG_E_64 R32,R20,0,CTRL_WR(0,1)
    S_LDG_E_64 R34,R22,0,CTRL_WR(0,1)
    S_LDG_E R31,R26,0,CTRL_WR(0,1)
%if %2 = 2
    S_LDG_E_U16 R36,R28,0,CTRL_WR(0,2)
%else
    S_LDG_E R36,R28,0,CTRL_WR(0,2)
%endif
%if %2 = 4 && %3 = 1
    ; k_gsq_xs_planar packs lo(H0)=ls, hi(H1)=d_block.
    S_F16_TO_F32_H0 R45,R36,READY
    S_F16_TO_F32_H1 R30,R36,ALU
%else
    S_F16_TO_F32_H0 R30,R36,READY
%if %2 = 4
    S_F16_TO_F32_H1 R37,R36,ALU
    S_FMUL_R R30,R30,R37,ALU
%endif
%endif
%else
    LOAD R34,R22,0,S_LDG_E_64
    LOAD R31,R26,0
    S_LOP3_I R43,R0,3,LOP3_AND,ALU
%if %2 = 14
    ; Q6_K blocks are 210 bytes. Even addresses are not necessarily
    ; word aligned, including when a row starts on a cache line.
    ADDR R20,R6,R19,210
    LOAD R30,R20,208,S_LDG_E_U16
    HALF R30,R30
    S_SHF_R_U32_I R44,R0,1,ALU
    ADDR R24,R20,R44,1
    LOAD R45,R24,192,S_LDG_E_S8
    S_SHF_R_U32_I R46,R17,2,ALU
    S_LOP3_I R47,R17,1,LOP3_AND,ALU
    ADDR R24,R20,R43,8
    ADDR R26,R24,R46,32
    ADDR R24,R24,R46,64
    ADDR R24,R24,R47,32
    S_LOP3_I R46,R17,2,LOP3_AND,ALU
    S_SHL_I R46,R46,1,ALU
    S_LOP3_I R47,R17,3,LOP3_AND,ALU
    S_SHL_I R47,R47,1,ALU
    %assign j 0
    %rep 2
        LOAD R48,R24,4*j,S_LDG_E_U16
        LOAD R49,R24,4*j+2,S_LDG_E_U16
        LOAD R50,R26,128+4*j,S_LDG_E_U16
        LOAD R51,R26,130+4*j,S_LDG_E_U16
        S_IMAD_I R48,R49,65536,R48,ALU
        S_IMAD_I R50,R51,65536,R50,ALU
        S_SHF_R_U32_R R48,R48,R46,ALU
        S_SHF_R_U32_R R50,R50,R47,ALU
        S_LOP3_I R48,R48,0x0f0f0f0f,LOP3_AND,ALU
        S_LOP3_I R50,R50,0x03030303,LOP3_AND,ALU
        S_IMAD_I R48,R50,16,R48,ALU
        S_LOP3_I R48,R48,0x80808080,LOP3_OR,ALU
        S_IADD3_I R48,R48,-0x20202020,RZ,ALU
        S_LOP3_I (R32+j),R48,0x80808080,LOP3_XOR,ALU
        %assign j j+1
    %endrep
%else
    %assign bytes 144+32*(%2=13)
    ADDR R20,R6,R19,bytes
    LOAD R44,R20,0
    S_LOP3_I R45,R17,3,LOP3_AND,ALU
    ADDR R24,R20,R45,1
    LOAD R46,R24,4,S_LDG_E_U8
    LOAD R47,R24,8,S_LDG_E_U8
    LOAD R48,R24,12,S_LDG_E_U8
    S_ISETP_U32_I CMP_GE,P2,R17,4,CTRL_YLD(13)
    S_SHF_R_U32_I R49,R46,6,ALU
    S_SHF_R_U32_I R50,R47,6,ALU
    S_LOP3_I R46,R46,63,LOP3_AND,ALU
    S_LOP3_I R47,R47,63,LOP3_AND,ALU
    S_LOP3_I R51,R48,15,LOP3_AND,ALU
    S_SHF_R_U32_I R48,R48,4,ALU
    S_IMAD_I R46,R49,16,R51,ALU,PRED_P2
    S_IMAD_I R47,R50,16,R48,ALU,PRED_P2
    TOFLOAT R46,R46
    TOFLOAT R47,R47
%if %3 = 1
    ; mmq_few_vec_dot_q45_K keeps FP32 d/dmin outside the 8-sub-block sums.
    S_F16_TO_F32_H0 R54,R44,ALU
    S_F16_TO_F32_H1 R55,R44,ALU
    S_MOV_R R30,R46,ALU
    S_MOV_R R46,R47,ALU
    S_F16_TO_F32_H1 R47,R31,ALU
    S_F16_TO_F32_H0 R31,R31,ALU
%else
    S_F16_TO_F32_H0 R48,R44,ALU
    S_F16_TO_F32_H1 R49,R44,ALU
    S_FMUL_R R46,R46,R48,ALU
    S_FMUL_R R47,R47,R49,ALU
    S_F32_TO_F16_PACK R44,R47,R46,ALU
    S_F16_TO_F32_H0 R30,R44,ALU
    S_F16_TO_F32_H1 R46,R44,ALU
    S_LOP3_I R46,R46,0x80000000,LOP3_XOR,ALU
    S_F16_TO_F32_H1 R47,R31,ALU
    S_F16_TO_F32_H0 R31,R31,ALU
    S_FMUL_R R30,R30,R31,ALU
%endif
    ADDR R24,R20,R43,8
    S_SHF_R_U32_I R48,R17,1,ALU
    ADDR R26,R24,R48,32
    LOAD R32,R26,bytes-128,S_LDG_E_64
    S_LOP3_I R48,R17,1,LOP3_AND,ALU
    S_SHL_I R48,R48,2,ALU
%if %2 = 13
    LOAD R50,R24,16,S_LDG_E_64
%endif
    %assign j 0
    %rep 2
        S_SHF_R_U32_R (R32+j),(R32+j),R48,ALU
        S_LOP3_I (R32+j),(R32+j),0x0f0f0f0f,LOP3_AND,ALU
%if %2 = 13
        S_SHF_R_U32_R (R50+j),(R50+j),R17,ALU
        S_LOP3_I (R50+j),(R50+j),0x01010101,LOP3_AND,ALU
        S_IMAD_I (R32+j),(R50+j),16,(R32+j),ALU
%endif
        %assign j j+1
    %endrep
%endif
%endif
    S_IDP4A_S8 R36,R32,R34,RZ,ALU
    S_IDP4A_S8 R36,R33,R35,R36,ALU
    S_SHFL_BFLY R37,R36,1,WRITE0
    S_IADD3_R R36,R36,R37,RZ,READY
%if %2 = 14
    S_IMAD_R R36,R36,R45,RZ,ALU
%endif
    S_SHFL_BFLY R37,R36,2,WRITE0
    S_IADD3_R R36,R36,R37,RZ,READY
    TOFLOAT R36,R36
%if %2 < 12
%if %2 = 4 && %3 = 1
    S_FMUL_R R36,R36,R45,ALU
    S_MOV_I R52,0,ALU
%else
    S_FMUL_R R36,R36,R30,ALU
%endif
%elif (%2 = 12 || %2 = 13) && %3 = 1
    S_FMUL_R R36,R36,R30,ALU
    S_MOV_I R52,0,ALU
    S_MOV_I R53,0,ALU
%elif %2 = 14
    S_MOV_I R52,0,ALU
%endif
    %assign ss 0
    %rep 8
        S_SHFL_IDX R38,R36,4*ss,CTRL_WR(0,1)
%if %2 = 12 || %2 = 13
%if %3 = 1
        S_SHFL_IDX R39,R31,4*ss,CTRL_WR(0,2)
        S_FFMA_R R52,R38,R39,R52,READY
        S_SHFL_IDX R38,R46,4*ss,CTRL_WR(0,1)
        S_SHFL_IDX R39,R47,4*ss,CTRL_WR(0,2)
        S_FFMA_R R53,R38,R39,R53,READY
%else
        S_SHFL_IDX R39,R30,4*ss,CTRL_WR(0,2)
        S_FFMA_R R40,R38,R39,R40,READY
        S_SHFL_IDX R38,R46,4*ss,CTRL_WR(0,1)
        S_SHFL_IDX R39,R47,4*ss,CTRL_WR(0,2)
        S_FFMA_R R40,R38,R39,R40,READY
%endif
%elif %2 = 14
        S_SHFL_IDX R39,R31,4*ss,CTRL_WR(0,2)
        S_FFMA_R R52,R38,R39,R52,READY
%if %3 = 1
        %if ss = 7
            S_FFMA_R R40,R52,R30,R40,ALU
        %endif
%else
        %if (ss&3) = 3
            S_FFMA_R R40,R52,R30,R40,ALU
            S_MOV_I R52,0,ALU
        %endif
%endif
%elif %2 = 4 && %3 = 1
        S_SHFL_IDX R39,R31,4*ss,CTRL_WR(0,2)
        S_FFMA_R R52,R38,R39,R52,READY
%else
        S_SHFL_IDX R39,R31,4*ss,CTRL_WR(0,2)
        S_FFMA_R R40,R38,R39,R40,READY
%endif
        %assign ss ss+1
    %endrep
%if %2 = 4 && %3 = 1
    S_FFMA_R R40,R52,R30,R40,ALU
%elif (%2 = 12 || %2 = 13) && %3 = 1
    S_FMUL_R R53,R55,R53,ALU
    S_LOP3_I R53,R53,0x80000000,LOP3_XOR,ALU
    S_FFMA_R R52,R54,R52,R53,ALU
    S_FADD_R R40,R40,R52,ALU
%endif
    S_ISETP_U32_I CMP_GE,P0,R42,128,CTRL_YLD(13)
    S_FADD_R R41,R41,R40,ALU,PRED_P0
    S_MOV_I R40,0,ALU,PRED_P0
    S_IADD3_I R18,R18,1,RZ,ALU
    S_ISETP_U32_R CMP_LT,P1,R18,R16,CTRL_YLD(13)
    S_BRA %%step,PRED_P1
    S_ISETP_U32_I CMP_NE,P0,R0,0,CTRL_YLD(13)
    S_EXIT PRED_P0,ALU
%if %2 = 2
    ARG32 R19,9
    S_ISETP_U32_I CMP_NE,P0,R19,3,CTRL_YLD(13)
    S_BRA %%store,PRED_P0
    PTR R6,8
    ADDR R6,R6,R2,4
    LOAD R8,R6,0
    LOAD R9,R4,0
    SIGMOID R8,R10
    S_FMUL_R R41,R41,R10,ALU
    S_FADD_R R41,R41,R9,ALU
%%store:
%endif
    PUT R4,0,R41
    FINISH
%endmacro
GSQ_STREAM k_gsq_stream_q8,2,0
GSQ_STREAM k_gsq_stream_xs,4,0
GSQ_STREAM k_gsq_stream_q4k,12,0
GSQ_STREAM k_gsq_stream_q5k,13,0
GSQ_STREAM k_gsq_stream_q6k,14,0
GSQ_STREAM k_gsq_few_xs,4,1
GSQ_STREAM k_gsq_few_q4k,12,1
GSQ_STREAM k_gsq_few_q5k,13,1
GSQ_STREAM k_gsq_few_q6k,14,1

; One 16x8 MMA tile per warp. Arg 4: contiguous split length in MMA
; steps; BF16 bit 8 selects alternating strips of 32 K elements.
%macro GSQ_STREAM_FLOAT 2
KERNEL %1
    SPECIAL R0,SR_LANEID
    SPECIAL R1,SR_CTAID_X
    SPECIAL R2,SR_CTAID_Y
    PTR R4,0
    PTR R6,1
    PTR R8,2
    ARG32 R10,3
    ARG32 R15,4
    S_SHF_R_U32_I R3,R0,2,ALU
    S_LOP3_I R11,R0,3,LOP3_AND,ALU
    S_IMAD_I R1,R1,16,R3,ALU
    S_IMAD_I R12,R2,8,R3,ALU
    ADDR R4,R4,R1,2048*%2
    ADDR R4,R4,R11,4
    ADDR R6,R6,R12,8192
    ADDR R6,R6,R11,16/%2
    S_SHL_I R11,R11,1,ALU
    S_IMAD_I R12,R2,8,R11,ALU
    S_IMAD_R R12,R12,R10,R1,ALU
    ADDR R8,R8,R12,4
    S_MOV_I R13,1,ALU
%if %2 = 2
    S_ISETP_U32_I CMP_GE,P3,R15,256,CTRL_YLD(13)
    S_LOP3_I R15,R15,255,LOP3_AND,ALU
    ADDR R40,R4,R13,64
    ADDR R42,R6,R13,128
%endif
    S_MOV_R R14,R15,ALU
    S_MOV_I R16,64*%2,ALU
    %assign q 0
    %rep 8
        S_MOV_I (R32+q),0,CTRL_ALU(1)
        %assign q q+1
    %endrep
%%next:
    S_LDG_E R20,R4,0,CTRL_WR(0,1)
    S_LDG_E R21,R4,16384*%2,CTRL_WR(0,1)
    S_LDG_E R22,R4,16,CTRL_WR(0,1)
    S_LDG_E R23,R4,16384*%2+16,CTRL_WR(0,1)
%if %2 = 2
    S_LDG_E_64 R24,R6,0,CTRL_WR(0,1)
    S_LDG_E_64 R26,R6,32,CTRL_WR(0,2)
    S_PRMT_I R28,R24,0x7632,R25,READY
    S_PRMT_I R29,R26,0x7632,R27,ALU
    GSQ_BF_MMA R32,R20,R28,R32
    ; Striped path walks 0,1,4,5,... then 2,3,6,7,... .
    S_LOP3_I R17,R14,1,LOP3_AND,ALU
    S_IMAD_I R13,R17,2,RZ,ALU,PRED_P3
    S_IADD3_I R13,R13,1,RZ,ALU,PRED_P3
%else
    S_LDG_E R24,R6,0,CTRL_WR(0,1)
    S_LDG_E R25,R6,16,CTRL_WR(0,2)
    S_NOP READY
    %assign q 0
    %rep 6
        S_IADD3_I (R20+q),(R20+q),4096,RZ,CTRL_ALU(1)
        %assign q q+1
    %endrep
    S_NOP ALU
    GSQ_TF_MMA R32,R20,R24,CTRL_ALU(10)
%endif
    ADDR R4,R4,R13,32
    ADDR R6,R6,R13,128/%2
    S_IADD3_I R14,R14,-1,RZ,ALU
    S_IADD3_I R16,R16,-1,RZ,ALU
    S_ISETP_U32_I CMP_NE,P0,R14,0,CTRL_YLD(13)
    S_ISETP_U32_I CMP_NE,P1,R16,0,CTRL_YLD(13)
    S_BRA %%fold,PRED_NP1
    S_BRA %%next,PRED_P0
%%fold:
    %assign q 0
    %rep 4
        S_FADD_R (R36+q),(R36+q),(R32+q),CTRL_ALU(1)
        %assign q q+1
    %endrep
    S_MOV_R R14,R15,ALU
%if %2 = 2
    S_MOV_R R4,R40,CTRL_ALU(1),PRED_P3
    S_MOV_R R5,R41,CTRL_ALU(1),PRED_P3
    S_MOV_R R6,R42,CTRL_ALU(1),PRED_P3
    S_MOV_R R7,R43,ALU,PRED_P3
%endif
    %assign q 0
    %rep 4
        S_MOV_I (R32+q),0,CTRL_ALU(1)
        %assign q q+1
    %endrep
    S_BRA %%next,PRED_P1
    ADDR R12,R8,R10,4
    S_STG_E R8,0,R36,CTRL_RD(0,1)
    S_STG_E R12,0,R37,CTRL_RD(0,1)
    S_STG_E R8,32,R38,CTRL_RD(0,1)
    S_STG_E R12,32,R39,CTRL_RD(0,2)
    S_NOP READY
    FINISH
%endmacro
GSQ_STREAM_FLOAT k_gsq_stream_bf16,2
GSQ_STREAM_FLOAT k_gsq_stream_tf32,4

; ============================================================================
; Pillar 4: Double-buffered SMEM-tiled 4-warp BF16 & TF32 GEMM (K = 2048)
; 100% bit-exact split-K fold order (matching arg4 & BF16 striped bit 8).
; Row stride in SMEM = 80 B (64 B data + 16 B pad) -> 0 bank conflicts on LDS!
; Args: 0=W, 1=X, 2=Y, 3=N, 4=sp_raw, 5=B
; ============================================================================
%macro GSQ_TILED_FLOAT_32 2
; %1 = kernel name, %2 = 2 (BF16, BK=32) or 4 (TF32, BK=16)
; grid=(N/32, ceil(B/32), 1), block=128, regs=72 (max R63), smem=10240 (cfg=17)
KERNEL %1
    S_S2R R0,  SR_TID_X,   CTRL_WR(0, 1)                ; tid (0..127)
    S_S2R R1,  SR_CTAID_X, CTRL_WR(1, 1)                ; bx
    S_S2R R2,  SR_CTAID_Y, CTRL_WR(2, 1)                ; by
    S_MOV_C0 R4,  0x160, CTRL_ALU(1)                    ; W
    S_MOV_C0 R5,  0x164, CTRL_ALU(1)
    S_MOV_C0 R6,  0x168, CTRL_ALU(1)                    ; X
    S_MOV_C0 R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0 R18, 0x180, CTRL_ALU(1)                    ; sp_raw (arg 4)
    S_MOV_C0 R19, 0x188, CTRL_ALU(6)                    ; B (arg 5)

    ; Wait S2R bars 0..2 (mask 7)
    S_SHF_R_U32_I R3,  R0, 5, CTRL_WAIT(7, 1)           ; warp (0..3)
    S_LOP3_I      R12, R0, 31, LOP3_AND, CTRL_ALU(1)    ; lane (0..31)
    S_SHF_R_U32_I R13, R0, 2, CTRL_ALU(1)               ; ld_r = tid >> 2 (0..31)
    S_LOP3_I      R14, R0, 3, LOP3_AND, CTRL_ALU(3)     ; ld_c = tid & 3 (0..3)
    S_SHF_R_U32_I R15, R12, 2, CTRL_ALU(1)              ; g = lane >> 2 (0..7)
    S_LOP3_I      R12, R12, 3, LOP3_AND, CTRL_ALU(5)    ; t = lane & 3 (0..3)
    S_SHF_R_U32_I R16, R3, 1, CTRL_ALU(1)               ; wm = warp >> 1 (0..1)
    S_LOP3_I      R17, R3, 1, LOP3_AND, CTRL_ALU(1)     ; wn = warp & 1 (0..1)

    ; W_ptr = W + (bx*32 + ld_r) * (2048*%2) + ld_c * 16
    ; X_ptr = X + (by*32 + ld_r) * 8192      + ld_c * (64/%2)
    S_IMAD_I R1, R1, 32, R13, CTRL_ALU(1)               ; row_ld = bx*32 + ld_r
    S_IMAD_I R2, R2, 32, R13, CTRL_ALU(6)               ; tok_ld = by*32 + ld_r
    S_ISETP_U32_R CMP_LT, P2, R2, R19, CTRL_ALU(1)      ; P2 = (tok_ld < B)
    S_IMAD_WIDE_U32_I R4, R1,  (2048*%2), R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R6, R2,  8192,      R6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R4, R14, 16,        R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R6, R14, (64/%2),   R6, CTRL_ALU(1)

    ; SMEM write/read offsets (row stride = 80 B, X starts at +2560)
    S_IMAD_I  R13, R13, 80, RZ, CTRL_ALU(1)             ; ld_r * 80
    S_IMAD_I  R15, R15, 80, RZ, CTRL_ALU(1)             ; g * 80
    S_SHL_I   R19, R12, 2,  CTRL_ALU(5)                 ; t * 4
    S_IMAD_I  R12, R14, 16, R13, CTRL_ALU(1)            ; sm_w_wr = ld_r*80 + ld_c*16
    S_IADD3_R R15, R15, R19, RZ, CTRL_ALU(5)            ; g*80 + t*4
    S_IADD3_I R13, R12, 2560, RZ, CTRL_ALU(1)           ; sm_x_wr = sm_w_wr + 2560
    S_IMAD_I  R14, R16, 1280, R15, CTRL_ALU(1)          ; sm_w_rd = wm*1280 + g*80 + t*4
    S_IMAD_I  R15, R17, 1280, R15, CTRL_ALU(5)          ; wn*1280 + g*80 + t*4
    S_IADD3_I R15, R15, 2560, RZ, CTRL_ALU(1)           ; sm_x_rd = 2560 + wn*1280 + g*80 + t*4

    ; Split-K & striped parameters
%if %2 = 2
    S_ISETP_U32_I CMP_GE, P3, R18, 256, CTRL_YLD(13)    ; P3 = striped
    S_LOP3_I      R1, R18, 255, LOP3_AND, CTRL_ALU(5)
    S_SHF_R_U32_I R1, R1, 1, CTRL_ALU(1)                ; sp_tiles = (sp_raw & 255) >> 1
    S_MOV_I R16, 64,  CTRL_ALU(1)
    S_MOV_I R17, 128, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I R8,  R16, 1, R4, CTRL_ALU(1)      ; W_odd = W_ptr + 64
    S_IMAD_WIDE_U32_I R10, R17, 1, R6, CTRL_ALU(1)      ; X_odd = X_ptr + 128
    S_MOV_I R16, 128, CTRL_ALU(1), PRED_P3              ; striped step_w = 128
    S_MOV_I R17, 256, CTRL_ALU(5), PRED_P3              ; striped step_x = 256
    S_MOV_I R0,  64,  CTRL_ALU(1)                       ; rem_tiles = 64
%else
    S_SHF_R_U32_I R1, R18, 1, CTRL_ALU(1)               ; sp_tiles = sp_raw >> 1
    S_MOV_I R16, 64, CTRL_ALU(1)                        ; step_w = 64
    S_MOV_I R17, 64, CTRL_ALU(1)                        ; step_x = 64
    S_MOV_I R0, 128, CTRL_ALU(1)                        ; rem_tiles = 128
%endif
    S_MOV_R R2, R1, CTRL_ALU(1)                         ; rem_sp = sp_tiles

    ; Zero acc0..1, out0..1 (R48..R63) and X_pf (R24..R31, stays 0 forever for !P2!)
    %assign _z 24
    %rep 8
        S_MOV_I _z, 0, CTRL_ALU(1)
        %assign _z _z + 1
    %endrep
    %assign _z 48
    %rep 16
        S_MOV_I _z, 0, CTRL_ALU(1)
        %assign _z _z + 1
    %endrep
    S_NOP CTRL_ALU(5)

    ; ---- PROLOGUE: load tile 0 into buf 0 ----
    S_LDG_E_128 R20, R4, 0, CTRL_WR(0, 1)
%if %2 = 2
    S_LDG_E_128 R24, R6, 0,  CTRL_WR(1, 1), PRED_P2
    S_LDG_E_128 R28, R6, 16, CTRL_WR(2, 2), PRED_P2
%else
    S_LDG_E_128 R24, R6, 0,  CTRL_WR(1, 2), PRED_P2
%endif
    S_MOV_I R18, 0,    CTRL_ALU(1)                      ; buf_rd = 0
    S_MOV_I R3,  5120, CTRL_ALU(5)                      ; buf_wr = 5120
%if %2 = 2
    S_STS_128 R12, 0, R20, CTRL_RD_WAIT(5, 1, 1)
    S_PRMT_I R24, R24, 0x7632, R25, CTRL_WAIT(2, 1)
    S_PRMT_I R25, R26, 0x7632, R27, CTRL_ALU(1)
    S_PRMT_I R26, R28, 0x7632, R29, CTRL_WAIT(4, 1)
    S_PRMT_I R27, R30, 0x7632, R31, CTRL_ALU(6)
    S_STS_128 R13, 0, R24, CTRL_RD(5, 2)
%else
    S_NOP CTRL_WAIT(1, 1)
    S_IADD3_I R20, R20, 4096, RZ, CTRL_ALU(1)
    S_IADD3_I R21, R21, 4096, RZ, CTRL_ALU(1)
    S_IADD3_I R22, R22, 4096, RZ, CTRL_ALU(1)
    S_IADD3_I R23, R23, 4096, RZ, CTRL_ALU(6)
    S_STS_128 R12, 0, R20, CTRL_RD(5, 1)
    S_NOP CTRL_WAIT(2, 1)
    S_IADD3_I R24, R24, 4096, RZ, CTRL_ALU(1), PRED_P2
    S_IADD3_I R25, R25, 4096, RZ, CTRL_ALU(1), PRED_P2
    S_IADD3_I R26, R26, 4096, RZ, CTRL_ALU(1), PRED_P2
    S_IADD3_I R27, R27, 4096, RZ, CTRL_ALU(6), PRED_P2
    S_STS_128 R13, 0, R24, CTRL_RD(5, 2)
%endif
    ; All prologue LDGs completed — safe to advance R4/R6 to tile 1!
    S_IMAD_WIDE_U32_I R4, R16, 1, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R6, R17, 1, R6, CTRL_ALU(1)
    S_BAR_SYNC CTRL_WAIT(32, 6)

%%lp:
    ; 1) Async prefetch next tile if rem_tiles > 1 (do NOT touch R4/R6 while LDG in flight!)
    S_ISETP_U32_I CMP_GT, P1, R0, 1, CTRL_YLD(13)
    S_BRA %%nopf, PRED_NP1, CTRL_ALU(5)
    S_LDG_E_128 R20, R4, 0, CTRL_WR(0, 1)
%if %2 = 2
    S_LDG_E_128 R24, R6, 0,  CTRL_WR(1, 1), PRED_P2
    S_LDG_E_128 R28, R6, 16, CTRL_WR(2, 2), PRED_P2
%else
    S_LDG_E_128 R24, R6, 0,  CTRL_WR(1, 2), PRED_P2
%endif
%%nopf:

    ; 2) Compute current tile from buf_rd (2 HMMA steps: ks=0 @ +0, ks=1 @ +32)
    S_IADD3_R R40, R14, R18, RZ, CTRL_ALU(1)            ; sm_w_cur
    S_IADD3_R R41, R15, R18, RZ, CTRL_ALU(6)            ; sm_x_cur
    %assign _ks 0
    %rep 2
        S_LDS R32, R40, (_ks*32 + 0),   CTRL_WR(3, 1)
        S_LDS R33, R40, (_ks*32 + 640), CTRL_WR(3, 1)
        S_LDS R34, R40, (_ks*32 + 16),  CTRL_WR(3, 1)
        S_LDS R35, R40, (_ks*32 + 656), CTRL_WR(3, 1)
        S_LDS R36, R41, (_ks*32 + 0),   CTRL_WR(3, 1)
        S_LDS R37, R41, (_ks*32 + 16),  CTRL_WR(3, 1)
        S_LDS R38, R41, (_ks*32 + 640), CTRL_WR(4, 1)
        S_LDS R39, R41, (_ks*32 + 656), CTRL_WR(4, 2)
        S_NOP CTRL_WAIT(8, 1)
%if %2 = 2
        GSQ_BF_MMA R48, R32, R36, R48
        S_NOP CTRL_WAIT(16, 1)
        GSQ_BF_MMA R52, R32, R38, R52
%else
        GSQ_TF_MMA R48, R32, R36, CTRL_ALU(10)
        S_NOP CTRL_WAIT(16, 1)
        GSQ_TF_MMA R52, R32, R38, CTRL_ALU(10)
%endif
        %assign _ks _ks + 1
    %endrep

    ; 3) Decrement rem_sp & rem_tiles; fold if rem_sp==0 or rem_tiles==0
    S_IADD3_I R2, R2, -1, RZ, CTRL_ALU(1)
    S_IADD3_I R0, R0, -1, RZ, CTRL_ALU(5)
    S_ISETP_U32_I CMP_EQ, P0, R2, 0, CTRL_ALU(1)
    S_ISETP_U32_I CMP_EQ, P5, R0, 0, CTRL_YLD(13)
    S_BRA %%fold, PRED_P0, CTRL_ALU(5)
    S_BRA %%nofold, PRED_NP5, CTRL_ALU(5)
%%fold:
    S_NOP CTRL_YLD(13)
    %assign _f 0
    %rep 8
        S_FADD_R (R56+_f), (R56+_f), (R48+_f), CTRL_ALU(1)
        %assign _f _f + 1
    %endrep
    S_MOV_R R2, R1, CTRL_ALU(5)
    %assign _f 0
    %rep 8
        S_MOV_I (R48+_f), 0, CTRL_ALU(1)
        %assign _f _f + 1
    %endrep
%%nofold:
    S_BRA %%epi, PRED_P5, CTRL_ALU(5)

    ; 4) Commit prefetched tile to buf_wr, THEN advance R4/R6 (all LDGs completed!), swap, barrier
    S_IADD3_R R42, R12, R3, RZ, CTRL_ALU(1)
    S_IADD3_R R43, R13, R3, RZ, CTRL_ALU(6)
%if %2 = 2
    S_STS_128 R42, 0, R20, CTRL_RD_WAIT(5, 1, 1)
    S_PRMT_I R24, R24, 0x7632, R25, CTRL_WAIT(2, 1)
    S_PRMT_I R25, R26, 0x7632, R27, CTRL_ALU(1)
    S_PRMT_I R26, R28, 0x7632, R29, CTRL_WAIT(4, 1)
    S_PRMT_I R27, R30, 0x7632, R31, CTRL_ALU(6)
    S_STS_128 R43, 0, R24, CTRL_RD(5, 2)
    S_ISETP_U32_I CMP_EQ, P4, R2, 1, CTRL_YLD(13)       ; if striped && rem_sp==1 -> next is odd!
    S_IMAD_WIDE_U32_I R4, R16, 1, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R6, R17, 1, R6, CTRL_ALU(5)
    S_BRA %%adv_done, PRED_NP3, CTRL_ALU(5)
    S_MOV_R R4, R8,  CTRL_ALU(1), PRED_P4
    S_MOV_R R5, R9,  CTRL_ALU(1), PRED_P4
    S_MOV_R R6, R10, CTRL_ALU(1), PRED_P4
    S_MOV_R R7, R11, CTRL_ALU(5), PRED_P4
%%adv_done:
%else
    S_NOP CTRL_WAIT(1, 1)
    S_IADD3_I R20, R20, 4096, RZ, CTRL_ALU(1)
    S_IADD3_I R21, R21, 4096, RZ, CTRL_ALU(1)
    S_IADD3_I R22, R22, 4096, RZ, CTRL_ALU(1)
    S_IADD3_I R23, R23, 4096, RZ, CTRL_ALU(6)
    S_STS_128 R42, 0, R20, CTRL_RD(5, 1)
    S_NOP CTRL_WAIT(2, 1)
    S_IADD3_I R24, R24, 4096, RZ, CTRL_ALU(1), PRED_P2
    S_IADD3_I R25, R25, 4096, RZ, CTRL_ALU(1), PRED_P2
    S_IADD3_I R26, R26, 4096, RZ, CTRL_ALU(1), PRED_P2
    S_IADD3_I R27, R27, 4096, RZ, CTRL_ALU(6), PRED_P2
    S_STS_128 R43, 0, R24, CTRL_RD(5, 2)
    S_IMAD_WIDE_U32_I R4, R16, 1, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R6, R17, 1, R6, CTRL_ALU(1)
%endif
    S_LOP3_I R18, R18, 5120, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I R3,  R3,  5120, LOP3_XOR, CTRL_ALU(1)
    S_BAR_SYNC CTRL_WAIT(32, 6)
    S_BRA %%lp, PRED_PT, CTRL_ALU(5)

%%epi:
    ; Store out0 (n0 = by*32 + wn*16) and out1 (n1 = n0 + 8) to Y[tok, row]
    S_S2R R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0 R8,  0x170, CTRL_ALU(1)                    ; Y
    S_MOV_C0 R9,  0x174, CTRL_ALU(1)
    S_MOV_C0 R10, 0x178, CTRL_ALU(1)                    ; N
    S_MOV_C0 R11, 0x188, CTRL_ALU(6)                    ; B
    S_SHF_R_U32_I R3,  R0, 5, CTRL_WAIT(7, 1)           ; warp
    S_LOP3_I      R12, R0, 31, LOP3_AND, CTRL_ALU(1)    ; lane
    S_SHF_R_U32_I R16, R3, 1, CTRL_ALU(1)               ; wm
    S_LOP3_I      R17, R3, 1, LOP3_AND, CTRL_ALU(3)     ; wn
    S_SHF_R_U32_I R15, R12, 2, CTRL_ALU(1)              ; g
    S_LOP3_I      R12, R12, 3, LOP3_AND, CTRL_ALU(5)    ; t
    S_SHL_I  R12, R12, 1, CTRL_ALU(1)                   ; 2*t
    S_IMAD_I R1,  R1, 32, R15, CTRL_ALU(1)              ; bx*32 + g
    S_IMAD_I R2,  R2, 32, R12, CTRL_ALU(5)              ; by*32 + 2*t
    S_IMAD_I R1,  R16, 16, R1, CTRL_ALU(1)              ; row0 = bx*32 + wm*16 + g
    S_IMAD_I R2,  R17, 16, R2, CTRL_ALU(5)              ; tok0 = by*32 + wn*16 + 2*t
    S_IADD3_I R3, R2, 1, RZ, CTRL_ALU(1)                ; tok0 + 1
    S_IADD3_I R4, R2, 8, RZ, CTRL_ALU(1)                ; tok1 = tok0 + 8
    S_IADD3_I R5, R2, 9, RZ, CTRL_ALU(5)                ; tok1 + 1
    S_ISETP_U32_R CMP_LT, P0, R2, R11, CTRL_ALU(1)
    S_ISETP_U32_R CMP_LT, P1, R3, R11, CTRL_ALU(1)
    S_ISETP_U32_R CMP_LT, P2, R4, R11, CTRL_ALU(1)
    S_ISETP_U32_R CMP_LT, P3, R5, R11, CTRL_ALU(1)
    S_IMAD_R R14, R2, R10, R1, CTRL_ALU(5)              ; tok0*N + row0
    S_IMAD_R R15, R3, R10, R1, CTRL_ALU(1)              ; (tok0+1)*N + row0
    S_IMAD_R R16, R4, R10, R1, CTRL_ALU(1)              ; tok1*N + row0
    S_IMAD_R R17, R5, R10, R1, CTRL_ALU(6)              ; (tok1+1)*N + row0
    S_IMAD_WIDE_U32_I R20, R14, 4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R22, R15, 4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R24, R16, 4, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R26, R17, 4, R8, CTRL_ALU(6)
    S_STG_E R20, 0,  R56, CTRL_RD(0, 1), PRED_P0
    S_STG_E R22, 0,  R57, CTRL_RD(0, 1), PRED_P1
    S_STG_E R20, 32, R58, CTRL_RD(0, 1), PRED_P0
    S_STG_E R22, 32, R59, CTRL_RD(0, 1), PRED_P1
    S_STG_E R24, 0,  R60, CTRL_RD(0, 1), PRED_P2
    S_STG_E R26, 0,  R61, CTRL_RD(0, 1), PRED_P3
    S_STG_E R24, 32, R62, CTRL_RD(0, 1), PRED_P2
    S_STG_E R26, 32, R63, CTRL_RD(0, 2), PRED_P3
    S_NOP READY
    FINISH
%endmacro

GSQ_TILED_FLOAT_32 k_gsq_tiled_bf16_32, 2
GSQ_TILED_FLOAT_32 k_gsq_tiled_tf32_32, 4

; 64x64 double-buffered BF16 GEMM (K = 2048, BK = 32, N % 64 == 0)
; grid=(N/64, ceil(B/64), 1), block=128, regs=128 (max R123), smem=20480 (cfg=17)
KERNEL k_gsq_tiled_bf16_64
    S_S2R R0,  SR_TID_X,   CTRL_WR(0, 1)                ; tid (0..127)
    S_S2R R1,  SR_CTAID_X, CTRL_WR(1, 1)                ; bx
    S_S2R R2,  SR_CTAID_Y, CTRL_WR(2, 1)                ; by
    S_MOV_C0 R4,  0x160, CTRL_ALU(1)                    ; W
    S_MOV_C0 R5,  0x164, CTRL_ALU(1)
    S_MOV_C0 R6,  0x168, CTRL_ALU(1)                    ; X
    S_MOV_C0 R7,  0x16c, CTRL_ALU(1)
    S_MOV_C0 R18, 0x180, CTRL_ALU(1)                    ; sp_raw (arg 4)
    S_MOV_C0 R19, 0x188, CTRL_ALU(6)                    ; B (arg 5)

    S_SHF_R_U32_I R3,  R0, 5, CTRL_WAIT(7, 1)           ; warp (0..3)
    S_LOP3_I      R12, R0, 31, LOP3_AND, CTRL_ALU(1)    ; lane (0..31)
    S_SHF_R_U32_I R13, R0, 2, CTRL_ALU(1)               ; ld_r = tid >> 2 (0..31)
    S_LOP3_I      R14, R0, 3, LOP3_AND, CTRL_ALU(3)     ; ld_c = tid & 3 (0..3) == t
    S_SHF_R_U32_I R15, R12, 2, CTRL_ALU(1)              ; g = lane >> 2 (0..7)
    S_SHF_R_U32_I R16, R3, 1, CTRL_ALU(1)               ; wm = warp >> 1 (0..1)
    S_LOP3_I      R17, R3, 1, LOP3_AND, CTRL_ALU(5)     ; wn = warp & 1 (0..1)

    ; W_ptr = W + (bx*64 + ld_r)*4096 + ld_c*16 (+131072 for row+32)
    ; X_ptr = X + (by*64 + ld_r)*8192 + ld_c*32 (+262144 for tok+32)
    S_IMAD_I  R1,  R1, 64, R13, CTRL_ALU(1)             ; row_ld0 = bx*64 + ld_r
    S_IMAD_I  R2,  R2, 64, R13, CTRL_ALU(5)             ; tok_ld0 = by*64 + ld_r
    S_IADD3_I R20, R2, 32, RZ,  CTRL_ALU(5)             ; tok_ld1 = tok_ld0 + 32
    S_ISETP_U32_R CMP_LT, P2, R2,  R19, CTRL_ALU(1)     ; P2 = (tok_ld0 < B)
    S_ISETP_U32_R CMP_LT, P4, R20, R19, CTRL_ALU(1)     ; P4 = (tok_ld1 < B)
    S_IMAD_WIDE_U32_I R4, R1,  4096, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R6, R2,  8192, R6, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I R4, R14, 16,   R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R6, R14, 32,   R6, CTRL_ALU(1)

    ; SMEM offsets (row stride 80 B, W = 5120 B, X = 5120 B, buf_stride = 10240 B)
    S_IMAD_I  R13, R13, 80, RZ, CTRL_ALU(1)             ; ld_r * 80
    S_IMAD_I  R15, R15, 80, RZ, CTRL_ALU(1)             ; g * 80
    S_SHL_I   R19, R14, 2,  CTRL_ALU(5)                 ; t * 4
    S_IMAD_I  R12, R14, 16, R13, CTRL_ALU(1)            ; sm_w_wr = ld_r*80 + ld_c*16 (+2560 for +32)
    S_IADD3_R R15, R15, R19, RZ, CTRL_ALU(5)            ; g*80 + t*4
    S_IADD3_I R13, R12, 5120, RZ, CTRL_ALU(1)           ; sm_x_wr = sm_w_wr + 5120 (+2560 for +32)
    S_IMAD_I  R14, R16, 2560, R15, CTRL_ALU(1)          ; sm_w_rd = wm*2560 + g*80 + t*4 (m1 @ +1280)
    S_IMAD_I  R15, R17, 2560, R15, CTRL_ALU(5)          ; wn*2560 + g*80 + t*4
    S_IADD3_I R15, R15, 5120, RZ, CTRL_ALU(1)           ; sm_x_rd = 5120 + wn*2560 + g*80 + t*4

    ; Split-K & striped parameters
    S_ISETP_U32_I CMP_GE, P3, R18, 256, CTRL_YLD(13)    ; P3 = striped
    S_LOP3_I      R1, R18, 255, LOP3_AND, CTRL_ALU(5)
    S_SHF_R_U32_I R1, R1, 1, CTRL_ALU(1)                ; sp_tiles = (sp_raw & 255) >> 1
    S_MOV_I R16, 64,  CTRL_ALU(1)
    S_MOV_I R17, 128, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I R8,  R16, 1, R4, CTRL_ALU(1)      ; W_odd
    S_IMAD_WIDE_U32_I R10, R17, 1, R6, CTRL_ALU(1)      ; X_odd
    S_MOV_I R16, 128, CTRL_ALU(1), PRED_P3
    S_MOV_I R17, 256, CTRL_ALU(5), PRED_P3
    S_MOV_I R0,  64,  CTRL_ALU(1)                       ; rem_tiles = 64
    S_MOV_R R2,  R1,  CTRL_ALU(1)                       ; rem_sp = sp_tiles

    ; Zero X_pf (R32..R47, stays 0 forever for !P2 / !P4!) and acc/out (R60..R123)
    %assign _z 32
    %rep 16
        S_MOV_I _z, 0, CTRL_ALU(1)
        %assign _z _z + 1
    %endrep
    %assign _z 60
    %rep 64
        S_MOV_I _z, 0, CTRL_ALU(1)
        %assign _z _z + 1
    %endrep
    S_NOP CTRL_ALU(5)

    ; ---- PROLOGUE: load tile 0 into buf 0 ----
    S_LDG_E_128 R24, R4, 0,      CTRL_WR(0, 1)
    S_LDG_E_128 R28, R4, 131072, CTRL_WR(0, 1)
    S_LDG_E_128 R32, R6, 0,      CTRL_WR(1, 1), PRED_P2
    S_LDG_E_128 R36, R6, 16,     CTRL_WR(1, 1), PRED_P2
    S_LDG_E_128 R40, R6, 262144, CTRL_WR(2, 1), PRED_P4
    S_LDG_E_128 R44, R6, 262160, CTRL_WR(2, 2), PRED_P4
    S_MOV_I R18, 0,     CTRL_ALU(1)                     ; buf_rd = 0
    S_MOV_I R3,  10240, CTRL_ALU(5)                     ; buf_wr = 10240
    S_STS_128 R12, 0,    R24, CTRL_RD_WAIT(5, 1, 1)
    S_STS_128 R12, 2560, R28, CTRL_RD(5, 1)
    S_PRMT_I R32, R32, 0x7632, R33, CTRL_WAIT(2, 1)
    S_PRMT_I R33, R34, 0x7632, R35, CTRL_ALU(1)
    S_PRMT_I R34, R36, 0x7632, R37, CTRL_ALU(1)
    S_PRMT_I R35, R38, 0x7632, R39, CTRL_ALU(6)
    S_STS_128 R13, 0, R32, CTRL_RD(5, 1)
    S_PRMT_I R40, R40, 0x7632, R41, CTRL_WAIT(4, 1)
    S_PRMT_I R41, R42, 0x7632, R43, CTRL_ALU(1)
    S_PRMT_I R42, R44, 0x7632, R45, CTRL_ALU(1)
    S_PRMT_I R43, R46, 0x7632, R47, CTRL_ALU(6)
    S_STS_128 R13, 2560, R40, CTRL_RD(5, 2)
    ; All prologue LDGs completed — safe to advance R4/R6 to tile 1!
    S_IMAD_WIDE_U32_I R4, R16, 1, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R6, R17, 1, R6, CTRL_ALU(1)
    S_BAR_SYNC CTRL_WAIT(32, 6)

.t64_lp:
    ; 1) Async prefetch next tile if rem_tiles > 1 (do NOT touch R4/R6 while LDG in flight!)
    S_ISETP_U32_I CMP_GT, P1, R0, 1, CTRL_YLD(13)
    S_BRA .t64_nopf, PRED_NP1, CTRL_ALU(5)
    S_LDG_E_128 R24, R4, 0,      CTRL_WR(0, 1)
    S_LDG_E_128 R28, R4, 131072, CTRL_WR(0, 1)
    S_LDG_E_128 R32, R6, 0,      CTRL_WR(1, 1), PRED_P2
    S_LDG_E_128 R36, R6, 16,     CTRL_WR(1, 1), PRED_P2
    S_LDG_E_128 R40, R6, 262144, CTRL_WR(2, 1), PRED_P4
    S_LDG_E_128 R44, R6, 262160, CTRL_WR(2, 2), PRED_P4
.t64_nopf:

    ; 2) Compute 2x4 = 8 HMMA tiles per ks step (16 HMMAs total!)
    S_IADD3_R R20, R14, R18, RZ, CTRL_ALU(1)            ; sm_w_cur
    S_IADD3_R R21, R15, R18, RZ, CTRL_ALU(6)            ; sm_x_cur
    %assign _ks 0
    %rep 2
        ; Load A0 (m0: +0..656), A1 (m1: +1280..1936), B0 (n0: +0,16), B1 (n1: +640,656)
        S_LDS R48, R20, (_ks*32 + 0),    CTRL_WR(3, 1)
        S_LDS R49, R20, (_ks*32 + 640),  CTRL_WR(3, 1)
        S_LDS R50, R20, (_ks*32 + 16),   CTRL_WR(3, 1)
        S_LDS R51, R20, (_ks*32 + 656),  CTRL_WR(3, 1)
        S_LDS R52, R20, (_ks*32 + 1280), CTRL_WR(3, 1)
        S_LDS R53, R20, (_ks*32 + 1920), CTRL_WR(3, 1)
        S_LDS R54, R20, (_ks*32 + 1296), CTRL_WR(3, 1)
        S_LDS R55, R20, (_ks*32 + 1936), CTRL_WR(3, 1)
        S_LDS R56, R21, (_ks*32 + 0),    CTRL_WR(3, 1)
        S_LDS R57, R21, (_ks*32 + 16),   CTRL_WR(3, 1)
        S_LDS R58, R21, (_ks*32 + 640),  CTRL_WR(4, 1)
        S_LDS R59, R21, (_ks*32 + 656),  CTRL_WR(4, 2)
        S_NOP CTRL_WAIT(8, 1)
        GSQ_BF_MMA 60, R48, R56, 60                     ; m0, n0
        GSQ_BF_MMA 76, R52, R56, 76                     ; m1, n0
        S_LDS R56, R21, (_ks*32 + 1280), CTRL_WR(3, 1)  ; preload B2 (n2)
        S_LDS R57, R21, (_ks*32 + 1296), CTRL_WR(3, 1)
        S_NOP CTRL_WAIT(16, 1)
        GSQ_BF_MMA 64, R48, R58, 64                     ; m0, n1
        GSQ_BF_MMA 80, R52, R58, 80                     ; m1, n1
        S_LDS R58, R21, (_ks*32 + 1920), CTRL_WR(4, 1)  ; preload B3 (n3)
        S_LDS R59, R21, (_ks*32 + 1936), CTRL_WR(4, 2)
        S_NOP CTRL_WAIT(8, 1)
        GSQ_BF_MMA 68, R48, R56, 68                     ; m0, n2
        GSQ_BF_MMA 84, R52, R56, 84                     ; m1, n2
        S_NOP CTRL_WAIT(16, 1)
        GSQ_BF_MMA 72, R48, R58, 72                     ; m0, n3
        GSQ_BF_MMA 88, R52, R58, 88                     ; m1, n3
        %assign _ks _ks + 1
    %endrep

    ; 3) Decrement rem_sp & rem_tiles; fold if rem_sp==0 or rem_tiles==0
    S_IADD3_I R2, R2, -1, RZ, CTRL_ALU(1)
    S_IADD3_I R0, R0, -1, RZ, CTRL_ALU(5)
    S_ISETP_U32_I CMP_EQ, P0, R2, 0, CTRL_ALU(1)
    S_ISETP_U32_I CMP_EQ, P6, R0, 0, CTRL_YLD(13)
    S_BRA .t64_fold, PRED_P0, CTRL_ALU(5)
    S_BRA .t64_nofold, PRED_NP6, CTRL_ALU(5)
.t64_fold:
    S_NOP CTRL_YLD(13)
    %assign _f 0
    %rep 32
        S_FADD_R (92+_f), (92+_f), (60+_f), CTRL_ALU(1)
        %assign _f _f + 1
    %endrep
    S_MOV_R R2, R1, CTRL_ALU(5)
    %assign _f 0
    %rep 32
        S_MOV_I (60+_f), 0, CTRL_ALU(1)
        %assign _f _f + 1
    %endrep
.t64_nofold:
    S_BRA .t64_epi, PRED_P6, CTRL_ALU(5)

    ; 4) Commit prefetched tile to buf_wr, THEN advance R4/R6 (all LDGs completed!), swap, barrier
    S_IADD3_R R22, R12, R3, RZ, CTRL_ALU(1)
    S_IADD3_R R23, R13, R3, RZ, CTRL_ALU(6)
    S_STS_128 R22, 0,    R24, CTRL_RD_WAIT(5, 1, 1)
    S_STS_128 R22, 2560, R28, CTRL_RD(5, 1)
    S_PRMT_I R32, R32, 0x7632, R33, CTRL_WAIT(2, 1)
    S_PRMT_I R33, R34, 0x7632, R35, CTRL_ALU(1)
    S_PRMT_I R34, R36, 0x7632, R37, CTRL_ALU(1)
    S_PRMT_I R35, R38, 0x7632, R39, CTRL_ALU(6)
    S_STS_128 R23, 0, R32, CTRL_RD(5, 1)
    S_PRMT_I R40, R40, 0x7632, R41, CTRL_WAIT(4, 1)
    S_PRMT_I R41, R42, 0x7632, R43, CTRL_ALU(1)
    S_PRMT_I R42, R44, 0x7632, R45, CTRL_ALU(1)
    S_PRMT_I R43, R46, 0x7632, R47, CTRL_ALU(6)
    S_STS_128 R23, 2560, R40, CTRL_RD(5, 2)
    S_ISETP_U32_I CMP_EQ, P5, R2, 1, CTRL_YLD(13)       ; if striped && rem_sp==1 -> next is odd!
    S_IMAD_WIDE_U32_I R4, R16, 1, R4, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R6, R17, 1, R6, CTRL_ALU(5)
    S_BRA .t64_adv_done, PRED_NP3, CTRL_ALU(5)
    S_MOV_R R4, R8,  CTRL_ALU(1), PRED_P5
    S_MOV_R R5, R9,  CTRL_ALU(1), PRED_P5
    S_MOV_R R6, R10, CTRL_ALU(1), PRED_P5
    S_MOV_R R7, R11, CTRL_ALU(5), PRED_P5
.t64_adv_done:
    S_LOP3_I R18, R18, 10240, LOP3_XOR, CTRL_ALU(1)
    S_LOP3_I R3,  R3,  10240, LOP3_XOR, CTRL_ALU(1)
    S_BAR_SYNC CTRL_WAIT(32, 6)
    S_BRA .t64_lp, PRED_PT, CTRL_ALU(5)

.t64_epi:
    ; Store 2 M-tiles (row0, row0+16) x 4 N-tiles (tok0 + {0,8,16,24}) to Y[tok, row]
    S_S2R R0, SR_TID_X,   CTRL_WR(0, 1)
    S_S2R R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0 R8,  0x170, CTRL_ALU(1)                    ; Y
    S_MOV_C0 R9,  0x174, CTRL_ALU(1)
    S_MOV_C0 R10, 0x178, CTRL_ALU(1)                    ; N
    S_MOV_C0 R11, 0x188, CTRL_ALU(6)                    ; B
    S_SHF_R_U32_I R3,  R0, 5, CTRL_WAIT(7, 1)           ; warp
    S_LOP3_I      R12, R0, 31, LOP3_AND, CTRL_ALU(1)    ; lane
    S_SHF_R_U32_I R16, R3, 1, CTRL_ALU(1)               ; wm
    S_LOP3_I      R17, R3, 1, LOP3_AND, CTRL_ALU(3)     ; wn
    S_SHF_R_U32_I R15, R12, 2, CTRL_ALU(1)              ; g
    S_LOP3_I      R12, R12, 3, LOP3_AND, CTRL_ALU(5)    ; t
    S_SHL_I  R12, R12, 1, CTRL_ALU(1)                   ; 2*t
    S_IMAD_I R1,  R1, 64, R15, CTRL_ALU(1)              ; bx*64 + g
    S_IMAD_I R2,  R2, 64, R12, CTRL_ALU(5)              ; by*64 + 2*t
    S_IMAD_I R1,  R16, 32, R1, CTRL_ALU(1)              ; row0 = bx*64 + wm*32 + g
    S_IMAD_I R2,  R17, 32, R2, CTRL_ALU(6)              ; tok0 = by*64 + wn*32 + 2*t

    %assign _nt 0
    %rep 4
        S_IADD3_I R4, R2, (_nt*8 + 0), RZ, CTRL_ALU(1)
        S_IADD3_I R5, R2, (_nt*8 + 1), RZ, CTRL_ALU(5)
        S_ISETP_U32_R CMP_LT, P0, R4, R11, CTRL_ALU(1)
        S_ISETP_U32_R CMP_LT, P1, R5, R11, CTRL_ALU(1)
        S_IMAD_R R14, R4, R10, R1, CTRL_ALU(1)
        S_IMAD_R R15, R5, R10, R1, CTRL_ALU(6)
        S_IMAD_WIDE_U32_I R20, R14, 4, R8, CTRL_ALU(1)
        S_IMAD_WIDE_U32_I R22, R15, 4, R8, CTRL_ALU(6)
        ; m0 (row0, row0+8)
        S_STG_E R20, 0,  (92 + _nt*4 + 0), CTRL_RD(0, 1), PRED_P0
        S_STG_E R22, 0,  (92 + _nt*4 + 1), CTRL_RD(0, 1), PRED_P1
        S_STG_E R20, 32, (92 + _nt*4 + 2), CTRL_RD(0, 1), PRED_P0
        S_STG_E R22, 32, (92 + _nt*4 + 3), CTRL_RD(0, 1), PRED_P1
        ; m1 (row0+16, row0+24)
        S_STG_E R20, 64, (108 + _nt*4 + 0), CTRL_RD(0, 1), PRED_P0
        S_STG_E R22, 64, (108 + _nt*4 + 1), CTRL_RD(0, 1), PRED_P1
        S_STG_E R20, 96, (108 + _nt*4 + 2), CTRL_RD(0, 1), PRED_P0
        S_STG_E R22, 96, (108 + _nt*4 + 3), CTRL_RD(0, 2), PRED_P1
        S_NOP READY
        %assign _nt _nt + 1
    %endrep
    FINISH

; A single warp owns an expert, appending matches in token/slot order.
; The distinct top-8 IDs bound each list by B, never by 8*B.
KERNEL k_gsq_bucket128
    SPECIAL R0,SR_LANEID
    SPECIAL R1,SR_CTAID_X
    PTR R4,0
    PTR R6,1
    PTR R8,2
    ARG32 R10,3
    ARG32 R15,4
    ADDR R6,R6,R1,4
    S_IMAD_WIDE_U32_R R8,R1,R15,R8,ALU
    S_MOV_I R11,1,ALU
    S_SHF_L_U32_R R11,R11,R0,RZ,ALU
    S_IADD3_I R11,R11,-1,RZ,ALU
    S_MOV_I R12,0,ALU
    S_MOV_I R13,0,ALU
.ballot:
    S_IADD3_R R14,R13,R0,RZ,ALU
    ADDR R16,R4,R14,4
    S_ISETP_U32_R CMP_LT,P0,R14,R10,CTRL_YLD(13)
    S_MOV_I R15,-1,ALU
    S_LDG_E R15,R16,0,CTRL_WR(0,2),PRED_P0
    S_NOP READY
    S_ISETP_U32_R CMP_EQ,P1,R15,R1,CTRL_YLD(13)
    S_VOTE_ANY R18,P2,P1,CTRL_YLD(13)
    S_LOP3_R R19,R18,R11,LOP3_AND,ALU
    S_POPC R20,R18,CTRL_WR(0,1)
    S_POPC R21,R19,CTRL_WR(1,2)
    S_IADD3_R R21,R21,R12,RZ,CTRL_WAIT(3,6)
    S_IADD3_R R12,R12,R20,RZ,ALU
    ADDR R16,R8,R21,4
    S_STG_E R16,0,R14,CTRL_RD(0,2),PRED_P1
    S_IADD3_I R13,R13,32,RZ,READY
    S_ISETP_U32_R CMP_LT,P0,R13,R10,CTRL_YLD(13)
    S_BRA .ballot,PRED_P0
    S_ISETP_U32_I CMP_NE,P1,R12,0,CTRL_YLD(13)
    S_ISETP_U32_I CMP_EQ,P0,R0,0,CTRL_YLD(13)
    S_IMAD_I R14,R12,256,R1,ALU
    S_SEL_R R14,R14,RZ,P1,ALU
    S_STG_E R6,0,R14,CTRL_RD(0,2),PRED_P0
    S_NOP READY
    FINISH

; ============================================================================
; k_gsq_q8_n4: Exact 0-ULP Q8_0 Stream-K kernel for N == 4 (e.g. HC inj 4x8192).
; Grid: (ceil(B/4), 1, 1), Block: 128 (4 warps = 1 warp per token), Regs: 80.
; Reads Q once per token across all 4 rows; W (32 KB) stays L1/L2 resident.
; ABI matches k_gsq_stream_q8 (args 0..12).
; ============================================================================
KERNEL k_gsq_q8_n4
    S_S2R               R0, SR_LANEID,  CTRL_WR(0, 1)
    S_S2R               R1, SR_TID_X,   CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_X, CTRL_WR(2, 2)

    S_MOV_C0            R3,  0x190, CTRL_ALU(1)             ; K
    S_MOV_C0            R15, 0x198, CTRL_ALU(1)             ; pitch
    S_MOV_C0            R20, 0x1b0, CTRL_ALU(1)             ; J_best
    S_MOV_C0            R21, 0x1b8, CTRL_ALU(1)             ; ntj
    S_MOV_C0            R22, 0x1c0, CTRL_ALU(1)             ; B
    S_MOV_C0            R4,  0x160, CTRL_ALU(1)             ; Y
    S_MOV_C0            R5,  0x164, CTRL_ALU(1)
    S_MOV_C0            R6,  0x170, CTRL_ALU(1)             ; Q
    S_MOV_C0            R7,  0x174, CTRL_ALU(1)
    S_MOV_C0            R8,  0x178, CTRL_ALU(1)             ; D4
    S_MOV_C0            R9,  0x17c, CTRL_ALU(1)
    S_MOV_C0            R10, 0x180, CTRL_ALU(1)             ; plan
    S_MOV_C0            R11, 0x184, CTRL_ALU(1)
    S_MOV_C0            R44, 0x168, CTRL_ALU(1)             ; W
    S_MOV_C0            R45, 0x16c, CTRL_ALU(1)

    ; Zero acc_p (R36..R39) and acc_t (R40..R43)
    %assign _z 36
    %rep 8
        S_MOV_I         _z, F32_ZERO, CTRL_ALU(1)
        %assign _z _z + 1
    %endrep

    ; Wait S2R (bars 0..2 = mask 7); compute b = ctaid_x * 4 + (tid >> 5)
    S_SHF_R_U32_I       R1, R1, 5, CTRL_WAIT(7, 6)          ; warp (0..3)
    S_IMAD_I            R2, R2, 4, R1, CTRL_ALU(6)          ; b
    S_ISETP_U32_R       CMP_GE, P0, R2, R22, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)

    S_SHF_R_U32_I       R12, R3, 8, CTRL_ALU(1)             ; nchunks = K >> 8
    S_SHF_R_U32_I       R16, R0, 2, CTRL_ALU(6)             ; sub_idx = lane >> 2 (0..7)

    ; Plan offset for (ti = 0, tj = b / J_best) if ntj != 0
    S_ISETP_U32_I       CMP_EQ, P0, R21, 0, CTRL_YLD(13)
    S_BRA               .n4_plan_ok, PRED_P0, CTRL_ALU(5)
    S_MOV_I             R23, 0, CTRL_ALU(1)                 ; tj = 0
    S_MOV_R             R24, R2, CTRL_ALU(6)                ; rem = b
.n4_div_j:
    S_ISETP_U32_R       CMP_LT, P0, R24, R20, CTRL_YLD(13)
    S_BRA               .n4_div_done, PRED_P0, CTRL_ALU(5)
    S_ISUB_R            R24, R24, R20, CTRL_ALU(1)
    S_IADD3_I           R23, R23, 1, RZ, CTRL_ALU(6)
    S_BRA               .n4_div_j, PRED_PT, CTRL_ALU(5)
.n4_div_done:
    S_IMAD_R            R23, R23, R12, RZ, CTRL_ALU(6)      ; tj * nchunks
    S_IMAD_WIDE_U32_I   R10, R23, 4, R10, CTRL_ALU(6)       ; plan_ptr
.n4_plan_ok:

    ; Base pointers: &Y[b,0], Q_base, D4_base, W0..W3_base, Wsc0..Wsc3_base
    S_IMAD_WIDE_U32_I   R4,  R2,  16,  R4,  CTRL_ALU(1)     ; &Y[b, 0]
    S_IMAD_WIDE_U32_R   R6,  R2,  R3,  R6,  CTRL_ALU(1)     ; Q + b*K
    S_SHF_R_U32_I       R17, R3,  3,   CTRL_ALU(1)          ; K/8 bytes per token D4
    S_MOV_I             R18, 1,   CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R52, R3,  R18, R44, CTRL_ALU(1)     ; W + K
    S_IMAD_WIDE_U32_I   R44, R0,  8,   R44, CTRL_ALU(1)     ; W0_base
    S_IMAD_WIDE_U32_R   R8,  R2,  R17, R8,  CTRL_ALU(6)     ; D4 + b*(K/8)
    S_IMAD_WIDE_U32_I   R6,  R0,  8,   R6,  CTRL_ALU(1)     ; Q_base
    S_IMAD_WIDE_U32_I   R8,  R16, 4,   R8,  CTRL_ALU(1)     ; D4_base
    S_IMAD_WIDE_U32_I   R52, R16, 2,   R52, CTRL_ALU(1)     ; Wsc0_base
    S_IMAD_WIDE_U32_R   R46, R15, R18, R44, CTRL_ALU(6)     ; W1_base
    S_IMAD_WIDE_U32_R   R54, R15, R18, R52, CTRL_ALU(1)     ; Wsc1_base
    S_IMAD_WIDE_U32_R   R48, R15, R18, R46, CTRL_ALU(6)     ; W2_base
    S_IMAD_WIDE_U32_R   R56, R15, R18, R54, CTRL_ALU(1)     ; Wsc2_base
    S_IMAD_WIDE_U32_R   R50, R15, R18, R48, CTRL_ALU(6)     ; W3_base
    S_IMAD_WIDE_U32_R   R58, R15, R18, R56, CTRL_ALU(6)     ; Wsc3_base

    S_MOV_I             R13, 0, CTRL_ALU(6)                 ; step = 0
.n4_lp:
    S_IMAD_WIDE_U32_I   R72, R13, 4, R10, CTRL_ALU(6)
    S_LDG_E             R14, R72, 0, CTRL_WR(0, 2)          ; entry = plan[step]
    S_LOP3_I            R15, R14, 127, LOP3_AND, CTRL_WAIT(1, 6) ; chunk

    ; Compute all 10 disjoint address pairs before issuing parallel LDGs
    S_IMAD_WIDE_U32_I   R16, R15, 256, R6,  CTRL_ALU(1)     ; Q
    S_IMAD_WIDE_U32_I   R18, R15, 32,  R8,  CTRL_ALU(1)     ; D4
    S_IMAD_WIDE_U32_I   R20, R15, 256, R44, CTRL_ALU(1)     ; W0
    S_IMAD_WIDE_U32_I   R22, R15, 256, R46, CTRL_ALU(1)     ; W1
    S_IMAD_WIDE_U32_I   R64, R15, 256, R48, CTRL_ALU(1)     ; W2
    S_IMAD_WIDE_U32_I   R66, R15, 256, R50, CTRL_ALU(1)     ; W3
    S_IMAD_WIDE_U32_I   R68, R15, 16,  R52, CTRL_ALU(1)     ; Wsc0
    S_IMAD_WIDE_U32_I   R70, R15, 16,  R54, CTRL_ALU(1)     ; Wsc1
    S_IMAD_WIDE_U32_I   R72, R15, 16,  R56, CTRL_ALU(1)     ; Wsc2
    S_IMAD_WIDE_U32_I   R74, R15, 16,  R58, CTRL_ALU(6)     ; Wsc3

    S_LDG_E_64          R24, R16, 0, CTRL_WR(0, 1)          ; Q_val
    S_LDG_E             R26, R18, 0, CTRL_WR(0, 1)          ; dx_val
    S_LDG_E_64          R28, R20, 0, CTRL_WR(0, 1)          ; W0_val
    S_LDG_E_64          R30, R22, 0, CTRL_WR(0, 1)          ; W1_val
    S_LDG_E_64          R32, R64, 0, CTRL_WR(0, 1)          ; W2_val
    S_LDG_E_64          R34, R66, 0, CTRL_WR(0, 1)          ; W3_val
    S_LDG_E_U16         R60, R68, 0, CTRL_WR_RD_WAIT(1, 4, 0, 1) ; wsc0
    S_LDG_E_U16         R61, R70, 0, CTRL_WR_RD_WAIT(1, 4, 0, 1) ; wsc1
    S_LDG_E_U16         R62, R72, 0, CTRL_WR_RD_WAIT(1, 4, 0, 1) ; wsc2
    S_LDG_E_U16         R63, R74, 0, CTRL_WR_RD_WAIT(1, 4, 0, 2) ; wsc3

    ; Wait Q + W + D4 (bar 0 = 1) + Wsc addr RD (bar 4 = 16) = mask 17 -> 8x DP4A
    S_IDP4A_S8          R68, R28, R24, RZ,  CTRL_WAIT(17, 1)
    S_IDP4A_S8          R69, R30, R24, RZ,  CTRL_ALU(1)
    S_IDP4A_S8          R70, R32, R24, RZ,  CTRL_ALU(1)
    S_IDP4A_S8          R71, R34, R24, RZ,  CTRL_ALU(3)
    S_IDP4A_S8          R68, R29, R25, R68, CTRL_ALU(1)
    S_IDP4A_S8          R69, R31, R25, R69, CTRL_ALU(1)
    S_IDP4A_S8          R70, R33, R25, R70, CTRL_ALU(1)
    S_IDP4A_S8          R71, R35, R25, R71, CTRL_ALU(4)

    ; 4-lane butterfly reduction (XOR 1, then XOR 2) for all 4 rows in parallel
    S_SHFL_BFLY         R16, R68, 1, CTRL_WR(0, 1)
    S_SHFL_BFLY         R17, R69, 1, CTRL_WR(0, 1)
    S_SHFL_BFLY         R18, R70, 1, CTRL_WR(0, 1)
    S_SHFL_BFLY         R19, R71, 1, CTRL_WR(0, 2)
    S_IADD3_R           R68, R68, R16, RZ, CTRL_WAIT(1, 1)
    S_IADD3_R           R69, R69, R17, RZ, CTRL_ALU(1)
    S_IADD3_R           R70, R70, R18, RZ, CTRL_ALU(1)
    S_IADD3_R           R71, R71, R19, RZ, CTRL_ALU(5)

    S_SHFL_BFLY         R16, R68, 2, CTRL_WR(0, 1)
    S_SHFL_BFLY         R17, R69, 2, CTRL_WR(0, 1)
    S_SHFL_BFLY         R18, R70, 2, CTRL_WR(0, 1)
    S_SHFL_BFLY         R19, R71, 2, CTRL_WR(0, 2)
    S_IADD3_R           R68, R68, R16, RZ, CTRL_WAIT(1, 1)
    S_IADD3_R           R69, R69, R17, RZ, CTRL_ALU(1)
    S_IADD3_R           R70, R70, R18, RZ, CTRL_ALU(1)
    S_IADD3_R           R71, R71, R19, RZ, CTRL_ALU(5)

    ; Convert wsc0..3 (wait bar 1 = mask 2; HADD2 is fixed-latency FMA) & dot0..3 -> float
    S_F16_TO_F32_H0     R60, R60, CTRL_WAIT(2, 1)
    S_F16_TO_F32_H0     R61, R61, CTRL_ALU(1)
    S_F16_TO_F32_H0     R62, R62, CTRL_ALU(1)
    S_F16_TO_F32_H0     R63, R63, CTRL_ALU(6)

    S_I2F_S32           R68, R68, CTRL_WR(2, 1)
    S_I2F_S32           R69, R69, CTRL_WR(3, 1)
    S_I2F_S32           R70, R70, CTRL_WR(4, 1)
    S_I2F_S32           R71, R71, CTRL_WR(5, 2)
    S_FMUL_R            R60, R68, R60, CTRL_WAIT(60, 1)     ; prod0 = float(dot0) * sw0
    S_FMUL_R            R61, R69, R61, CTRL_ALU(1)          ; prod1
    S_FMUL_R            R62, R70, R62, CTRL_ALU(1)          ; prod2
    S_FMUL_R            R63, R71, R63, CTRL_ALU(6)          ; prod3

    ; Exact sequential 8-subblock fold matching k_gsq_stream_q8
    %assign _ss 0
    %rep 8
        S_SHFL_IDX      R64, R26, 4*_ss, CTRL_WR(0, 1)      ; dx_ss
        S_SHFL_IDX      R68, R60, 4*_ss, CTRL_WR(0, 1)      ; p0_ss
        S_SHFL_IDX      R69, R61, 4*_ss, CTRL_WR(0, 1)      ; p1_ss
        S_SHFL_IDX      R70, R62, 4*_ss, CTRL_WR(0, 1)      ; p2_ss
        S_SHFL_IDX      R71, R63, 4*_ss, CTRL_WR(0, 2)      ; p3_ss
        S_FFMA_R        R36, R68, R64, R36, CTRL_WAIT(1, 1)
        S_FFMA_R        R37, R69, R64, R37, CTRL_ALU(1)
        S_FFMA_R        R38, R70, R64, R38, CTRL_ALU(1)
        S_FFMA_R        R39, R71, R64, R39, CTRL_ALU(1)
        %assign _ss _ss + 1
    %endrep

    ; Stream-K partial-sum boundary: entry >= 128
    S_ISETP_U32_I       CMP_GE, P0, R14, 128, CTRL_YLD(13)
    S_FADD_R            R40, R40, R36, CTRL_ALU(1), PRED_P0
    S_FADD_R            R41, R41, R37, CTRL_ALU(1), PRED_P0
    S_FADD_R            R42, R42, R38, CTRL_ALU(1), PRED_P0
    S_FADD_R            R43, R43, R39, CTRL_ALU(1), PRED_P0
    S_MOV_I             R36, F32_ZERO, CTRL_ALU(1), PRED_P0
    S_MOV_I             R37, F32_ZERO, CTRL_ALU(1), PRED_P0
    S_MOV_I             R38, F32_ZERO, CTRL_ALU(1), PRED_P0
    S_MOV_I             R39, F32_ZERO, CTRL_ALU(5), PRED_P0

    S_IADD3_I           R13, R13, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R13, R12, CTRL_YLD(13)
    S_BRA               .n4_lp, PRED_P1, CTRL_ALU(5)

    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_STG_E_128         R4, 0, R40, CTRL_RD(0, 2)
    S_NOP               CTRL_WAIT(1, 1)
    FINISH
