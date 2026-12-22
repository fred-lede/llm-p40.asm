; SM86 GSQ greedy verify only. Each entry specializes B, not the host's
; MTP_K: Linux adapters of different depths can share one kernels.o.
; MMVQ uses exactly the decode warp decomposition, never the prompt MMQ tree.
; The bottom 384*B bytes of SMEM hold the warp 1..3 partials.
; Args: B, accumulator base, warp, lane, y pair, N (constant byte offset).
%macro VERIFY_REDUCE 6
    S_ISETP_U32_I CMP_GT,P2,%3,0,CTRL_YLD(13)
    S_IADD3_I R19,%3,-1,RZ,ALU
    S_SHL_I R19,R19,7,CTRL_ALU(1)
    S_SHL_I R23,%4,2,ALU
    S_IADD3_R R19,R19,R23,RZ,ALU
    %assign %%b 0
    %rep %1
        S_STS R19,384*%%b,(%2+%%b),CTRL_RD(0,2),PRED_P2
        %assign %%b %%b+1
    %endrep
    S_BAR_SYNC CTRL_WAIT(1,6)
    S_EXIT PRED_P2,CTRL_ALU(5)
    %assign %%b 0
    %rep %1
        %assign %%t (R32+3*%%b)
        S_LDS %%t,R23,384*%%b,CTRL_WR(0,1)
        S_LDS (%%t+1),R23,(384*%%b+128),CTRL_WR(1,1)
        S_LDS (%%t+2),R23,(384*%%b+256),CTRL_WR(2,2)
        %assign %%b %%b+1
    %endrep
    %assign %%w 0
    %rep 3
        S_NOP CTRL_WAIT(1<<%%w,1)
        %assign %%b 0
        %rep %1
            S_FADD_R (%2+%%b),(%2+%%b),(R32+3*%%b+%%w),CTRL_ALU(2)
            %assign %%b %%b+1
        %endrep
        %assign %%w %%w+1
    %endrep
    S_NOP CTRL_ALU(4)
    VERIFY_SHFL %1,%2
    S_ISETP_U32_I CMP_NE,P0,%4,0,CTRL_YLD(13)
    S_EXIT PRED_P0,CTRL_ALU(5)
    S_MOV_C0 R2,%6,CTRL_ALU(1)
    S_IMAD_WIDE_U32_I %5,R1,4,%5,ALU
    %assign %%b 0
    %rep %1
        S_IMAD_WIDE_U32_I (R16+2*%%b),R2,(4*%%b),%5,ALU
        S_STG_E (R16+2*%%b),0,(%2+%%b),CTRL_RD(0,2)
        %assign %%b %%b+1
    %endrep
    S_NOP CTRL_WAIT(1,1)
    FINISH
%endmacro

%macro VERIFY_SHFL 2-3 R16
    %assign %%d 16
    %rep 5
        %assign %%b 0
        %rep %1
            S_SHFL_BFLY (%3+%%b),(%2+%%b),%%d,CTRL_WR(0,2)
            %assign %%b %%b+1
        %endrep
        %assign %%b 0
        %rep %1
            S_FADD_R (%2+%%b),(%2+%%b),(%3+%%b),CTRL_WAIT(1,2)
            %assign %%b %%b+1
        %endrep
        %assign %%d %%d/2
    %endrep
%endmacro

; Large Q8: R8 and R26 address row zero. R32..43 hold up to three
; additional pointer pairs, R44..47 are accumulators, R48..63 the X tiles.
%macro VERIFY_Q8 1
    S_SHF_R_U32_I R30,R3,2,ALU
    %assign %%b 1
    %rep %1-1
        S_IMAD_WIDE_U32_I (R28+4*%%b),R3,%%b,R8,CTRL_ALU(1)
        S_IMAD_WIDE_U32_I (R30+4*%%b),R30,%%b,R26,CTRL_ALU(1)
        %assign %%b %%b+1
    %endrep
    %assign %%b 0
    %rep %1
        S_MOV_I (R44+%%b),0,CTRL_ALU(1)
        %assign %%b %%b+1
    %endrep
    S_SHF_R_U32_I R3,R3,10,ALU
%%loop:
    S_LDG_E_64 R16,R6,0,CTRL_WR(0,1)
    S_LDG_E_U16 R20,R10,0,CTRL_WR(1,1)
    S_LDG_E_64 R48,R8,0,CTRL_WR(2,1)
    S_LDG_E R50,R26,0,CTRL_WR(2,1)
    %assign %%b 1
    %rep %1-1
        S_LDG_E_64 (R48+4*%%b),(R28+4*%%b),0,CTRL_WR(2+%%b,1)
        S_LDG_E (R50+4*%%b),(R30+4*%%b),0,CTRL_WR(2+%%b,2)
        %assign %%b %%b+1
    %endrep
    S_F16_TO_F32_H0 R20,R20,CTRL_WAIT(3,2)
    S_IADD3_I R3,R3,-1,RZ,CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R6,R28,1024,R6,CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R10,R28,64,R10,CTRL_ALU(1)
    %assign %%b 0
    %rep %1
        %assign %%x (R48+4*%%b)
        S_IDP4A_S8 (%%x+3),R16,%%x,RZ,CTRL_WAIT(4<<%%b,1)
        S_FMUL_R (%%x+2),R20,(%%x+2),CTRL_ALU(1)
        %assign %%b %%b+1
    %endrep
    S_IMAD_WIDE_U32_I R8,R28,1024,R8,CTRL_ALU(1)
    S_IMAD_WIDE_U32_I R26,R28,256,R26,CTRL_ALU(1)
    %assign %%b 0
    %rep %1
        %assign %%x (R48+4*%%b)
        S_IDP4A_S8 (%%x+3),R17,(%%x+1),(%%x+3),CTRL_ALU(2)
        %assign %%b %%b+1
    %endrep
    %assign %%b 1
    %rep %1-1
        S_IMAD_WIDE_U32_I (R28+4*%%b),R28,1024,(R28+4*%%b),CTRL_ALU(1)
        S_IMAD_WIDE_U32_I (R30+4*%%b),R28,256,(R30+4*%%b),CTRL_ALU(1)
        %assign %%b %%b+1
    %endrep
    %assign %%b 0
    %rep %1
        S_I2F_S32 (R51+4*%%b),(R51+4*%%b),CTRL_ALU(3)
        %assign %%b %%b+1
    %endrep
    ; Last conversion -> last FFMA is 3+(B-1) cycles. At B=2 a
    ; negative integer bit pattern can otherwise be consumed as a NaN.
    %if %1 < 4
        S_NOP CTRL_ALU(4-%1)
    %endif
    %assign %%b 0
    %rep %1
        S_FFMA_R (R44+%%b),(R50+4*%%b),(R51+4*%%b),(R44+%%b),CTRL_ALU(1)
        %assign %%b %%b+1
    %endrep
    S_ISETP_U32_I CMP_NE,P1,R3,0,CTRL_YLD(13)
    S_BRA %%loop,PRED_P1,CTRL_ALU(5)
    VERIFY_REDUCE %1,R44,R5,R12,R24,0x178
%endmacro

; Q4/5/6_K share the Q8_1 activation layout. R28 and R30 address
; the current lane in row zero; R3 is the number of 256-element blocks.
; Extra row pairs R48..59 stay live until both LDG barriers have retired.
%macro VERIFY_K_X 2
    %assign %%b 1
    %rep %1-1
        S_IMAD_WIDE_U32_I (R44+4*%%b),R3,(256*%%b),R28,CTRL_ALU(1)
        S_IMAD_WIDE_U32_I (R46+4*%%b),R3,(64*%%b),R30,CTRL_ALU(1)
        %assign %%b %%b+1
    %endrep
    S_NOP CTRL_ALU(6)
    %assign %%b 1
    %rep %1-1
        %assign %%x (R54+6*%%b)
        %assign %%p (R44+4*%%b)
        %if %2 = 6
            S_LDG_E_64 %%x,%%p,0,CTRL_WR(3,1)
            S_LDG_E_64 (%%x+2),%%p,64,CTRL_WR(3,1)
            S_LDG_E (%%x+4),(%%p+2),0,CTRL_WR(4,1)
            S_LDG_E (%%x+5),(%%p+2),16,CTRL_WR(4,2)
        %else
            S_LDG_E %%x,%%p,0,CTRL_WR(2,1)
            S_LDG_E (%%x+1),%%p,16,CTRL_WR(2,1)
            S_LDG_E (%%x+2),%%p,32,CTRL_WR(2,1)
            S_LDG_E (%%x+3),%%p,48,CTRL_WR(2,1)
            S_LDG_E (%%x+4),(%%p+2),0,CTRL_WR(3,1)
            S_LDG_E (%%x+5),(%%p+2),8,CTRL_WR(3,2)
        %endif
        %assign %%b %%b+1
    %endrep
%endmacro

; Q4_K / Q5_K: unpack each nibble pair once, then dot against all rows.
; Preserve separate dot and minimum paths through FMUL, FFMA, FFMA.NEGC, FADD.
%macro VERIFY_Q45_DOT 2
    %assign %%b 0
    %rep %1
        %assign %%x (R54+6*%%b+2*%2)
        %if %%b = 0
            %assign %%x (R38+2*%2)
        %endif
        S_IDP4A_S8 (R48+2*%%b),R28,%%x,RZ,CTRL_ALU(1)
        S_IDP4A_S8 (R49+2*%%b),R43,%%x,RZ,CTRL_ALU(1)
        %assign %%b %%b+1
    %endrep
    S_NOP CTRL_ALU(2)
    %assign %%b 0
    %rep %1
        %assign %%x (R55+6*%%b+2*%2)
        %if %%b = 0
            %assign %%x (R39+2*%2)
        %endif
        S_IDP4A_S8 (R48+2*%%b),R29,%%x,(R48+2*%%b),CTRL_ALU(1)
        S_IDP4A_S8 (R49+2*%%b),R43,%%x,(R49+2*%%b),CTRL_ALU(1)
        %assign %%b %%b+1
    %endrep
    S_NOP CTRL_ALU(2)
    %assign %%b 0
    %rep %1
        S_IMAD_R (R48+2*%%b),(R48+2*%%b),(R24+%2),RZ,CTRL_ALU(1)
        S_IMAD_R (R49+2*%%b),(R49+2*%%b),(R26+%2),RZ,CTRL_ALU(1)
        %assign %%b %%b+1
    %endrep
    S_NOP CTRL_ALU(2)
    %assign %%b 0
    %rep %1*2
        S_I2F_S32 (R48+%%b),(R48+%%b),CTRL_ALU(2)
        %assign %%b %%b+1
    %endrep
    %if %1 = 2
        S_NOP CTRL_ALU(1)
    %endif
    %assign %%b 0
    %rep %1
        %assign %%d (R58+6*%%b+%2)
        %if %%b = 0
            %assign %%d (R42-42*%2)
        %endif
        %if %2 = 0
            S_FMUL_R (R80+2*%%b),%%d,(R48+2*%%b),CTRL_ALU(1)
            S_FMUL_R (R81+2*%%b),%%d,(R49+2*%%b),CTRL_ALU(1)
        %else
            S_FFMA_R (R80+2*%%b),%%d,(R48+2*%%b),(R80+2*%%b),CTRL_ALU(1)
            S_FFMA_R (R81+2*%%b),%%d,(R49+2*%%b),(R81+2*%%b),CTRL_ALU(1)
        %endif
        %assign %%b %%b+1
    %endrep
%endmacro

%macro VERIFY_Q6_DOT 2
    %assign %%b 0
    %rep %1
        %assign %%x (R54+6*%%b+2*%2)
        %if %%b = 0
            %assign %%x (R20+2*%2)
        %endif
        S_IDP4A_S8 (R48+%%b),R26,%%x,RZ,CTRL_ALU(3)
        %assign %%b %%b+1
    %endrep
    %assign %%b 0
    %rep %1
        %assign %%x (R54+6*%%b+2*%2)
        %if %%b = 0
            %assign %%x (R20+2*%2)
        %endif
        S_IDP4A_S8 (R48+%%b),R41,%%x,(R48+%%b),CTRL_ALU(3)
        %assign %%b %%b+1
    %endrep
    %assign %%b 0
    %rep %1
        %assign %%x (R55+6*%%b+2*%2)
        %if %%b = 0
            %assign %%x (R21+2*%2)
        %endif
        S_IDP4A_S8 (R48+%%b),R28,%%x,(R48+%%b),CTRL_ALU(3)
        %assign %%b %%b+1
    %endrep
    %assign %%b 0
    %rep %1
        %assign %%x (R55+6*%%b+2*%2)
        %if %%b = 0
            %assign %%x (R21+2*%2)
        %endif
        S_IDP4A_S8 (R48+%%b),R41,%%x,(R48+%%b),CTRL_ALU(3)
        %assign %%b %%b+1
    %endrep
    %assign %%b 0
    %rep %1
        S_IMAD_R (R48+%%b),(R48+%%b),(R2+30*%2),RZ,CTRL_ALU(3)
        %assign %%b %%b+1
    %endrep
    %assign %%b 0
    %rep %1
        S_I2F_S32 (R48+%%b),(R48+%%b),CTRL_ALU(3)
        %assign %%b %%b+1
    %endrep
    %if %1 = 2
        S_NOP CTRL_ALU(1)
    %endif
    %assign %%b 0
    %rep %1
        %assign %%d (R58+6*%%b+%2)
        %if %%b = 0
            %assign %%d (R24+%2)
        %endif
        %if %2 = 0
            S_FMUL_R (R52+%%b),%%d,(R48+%%b),CTRL_ALU(2)
        %else
            S_FFMA_R (R52+%%b),%%d,(R48+%%b),(R52+%%b),CTRL_ALU(2)
        %endif
        %assign %%b %%b+1
    %endrep
%endmacro

; K=256 (HC up) and K=512 (shared down + sigmoid/residual). One warp
; owns a row. K=512 adds the second independent product before shuffling.
%macro VERIFY_SHORT 2
    S_S2R R0,SR_TID_X,CTRL_WR(0,1)
    S_S2R R1,SR_CTAID_X,CTRL_WR(1,1)
    PTR R4,0
    PTR R8,14
    PTR R10,15
    PTR R12,2
    S_MOV_C0 R2,0x178,CTRL_ALU(1)
    S_MOV_C0 R3,0x180,CTRL_ALU(1)
    S_SHF_R_U32_I R6,R0,5,CTRL_WAIT(3,1)
    S_LOP3_I R0,R0,31,LOP3_AND,ALU
    S_IMAD_I R1,R1,4,R6,ALU
    S_ISETP_U32_R CMP_GE,P0,R1,R2,CTRL_YLD(13)
    S_EXIT PRED_P0,CTRL_ALU(5)
    S_IMAD_WIDE_U32_R R4,R1,R3,R4,ALU
    S_SHF_R_U32_I R3,R0,2,ALU
    ADDR R6,R4,R3,2
    ADDR R4,R4,R0,8
    ADDR R8,R8,R0,8
    ADDR R10,R10,R3,8
    ADDR R12,R12,R1,4
    %assign %%j 0
    %rep %2/256
        S_LDG_E_64 (R20+2*%%j),R4,(256*%%j),CTRL_WR(0,1)
        S_LDG_E_U16 (R30+%%j),R6,(%2+16*%%j),CTRL_WR(1,1)
        %assign %%b 0
        %rep %1
            %assign %%x (R32+8*%%b+4*%%j)
            S_LDG_E_64 %%x,R8,(%2*%%b+256*%%j),CTRL_WR(2+%%j,1)
            S_LDG_E (%%x+2),R10,(%2/4*%%b+64*%%j),CTRL_WR(2+%%j,2)
            %assign %%b %%b+1
        %endrep
        %assign %%j %%j+1
    %endrep
    %assign %%j 0
    %rep %2/256
        S_F16_TO_F32_H0 (R30+%%j),(R30+%%j),CTRL_WAIT(3,4)
        %assign %%b 0
        %rep %1
            %assign %%x (R32+8*%%b+4*%%j)
            S_IDP4A_S8 (%%x+3),(R20+2*%%j),%%x,RZ,CTRL_WAIT(4<<%%j,2)
            S_FMUL_R (%%x+2),(R30+%%j),(%%x+2),CTRL_ALU(1)
            %assign %%b %%b+1
        %endrep
        %assign %%b 0
        %rep %1
            %assign %%x (R32+8*%%b+4*%%j)
            S_IDP4A_S8 (%%x+3),(R21+2*%%j),(%%x+1),(%%x+3),CTRL_ALU(3)
            %assign %%b %%b+1
        %endrep
        %assign %%b 0
        %rep %1
            %assign %%x (R32+8*%%b+4*%%j)
            S_I2F_S32 (%%x+3),(%%x+3),CTRL_ALU(3)
            %assign %%b %%b+1
        %endrep
        %assign %%b 0
        %rep %1
            %assign %%x (R32+8*%%b+4*%%j)
            S_FMUL_R (R24+4*%%j+%%b),(%%x+2),(%%x+3),CTRL_ALU(3)
            %assign %%b %%b+1
        %endrep
        %assign %%j %%j+1
    %endrep
    %if %2 = 512
        %assign %%b 0
        %rep %1
            S_FADD_R (R24+%%b),(R24+%%b),(R28+%%b),CTRL_ALU(3)
            %assign %%b %%b+1
        %endrep
    %endif
    VERIFY_SHFL %1,R24
    S_ISETP_U32_I CMP_NE,P0,R0,0,CTRL_YLD(13)
    S_EXIT PRED_P0,CTRL_ALU(5)
    %if %2 = 512
        PTR R14,5
    %endif
    %assign %%b 0
    %rep %1
        ADDR (R4+2*%%b),R12,R2,(4*%%b)
        %if %2 = 512
            S_LDG_E (R32+%%b),R14,(4*%%b),CTRL_WR(1,1)
            S_LDG_E (R36+%%b),(R4+2*%%b),0,CTRL_WR(2,2)
        %endif
        %assign %%b %%b+1
    %endrep
    %if %2 = 512
        S_NOP CTRL_WAIT(6,1)
        %assign %%b 0
        %rep %1
            SIGMOID (R32+%%b),R20
            S_FMUL_R (R24+%%b),(R24+%%b),R20,ALU
            S_FADD_R (R24+%%b),(R24+%%b),(R36+%%b),ALU
            %assign %%b %%b+1
        %endrep
    %endif
    %assign %%b 0
    %rep %1
        S_STG_E (R4+2*%%b),0,(R24+%%b),CTRL_RD(0,2)
        %assign %%b %%b+1
    %endrep
    S_NOP READY
    FINISH
%endmacro

; BF16 K=2048: eight ordered FFMA per thread, then two butterfly trees.
%macro VERIFY_BF16 1
    SPECIAL R0,SR_TID_X
    SPECIAL R1,SR_CTAID_X
    PTR R4,0
    PTR R6,1
    PTR R8,2
    ARG32 R2,3
    ADDR R4,R4,R1,4096
    ADDR R4,R4,R0,4
    ADDR R6,R6,R0,8
    ADDR R8,R8,R1,4
    %assign %%j 0
    %rep 4
        S_LDG_E (R20+%%j),R4,(1024*%%j),CTRL_WR(0,1)
        %assign %%b 0
        %rep %1
            S_LDG_E_64 (R32+8*%%b+2*%%j),R6,(8192*%%b+2048*%%j),CTRL_WR(1,2)
            %assign %%b %%b+1
        %endrep
        %assign %%j %%j+1
    %endrep
    S_SHF_R_U32_I R3,R0,5,CTRL_ALU(1)
    S_LOP3_I R10,R0,31,LOP3_AND,ALU
    S_SHL_I R3,R3,2,ALU
    S_ISETP_U32_I CMP_EQ,P0,R10,0,CTRL_YLD(13)
    S_NOP CTRL_WAIT(3,1)
    %assign %%j 0
    %rep 4
        S_SHL_I R14,(R20+%%j),16,CTRL_ALU(1)
        S_LOP3_I R15,(R20+%%j),0xffff0000,LOP3_AND,ALU
        %assign %%b 0
        %rep %1
            %if %%j = 0
                S_FFMA_R (R24+%%b),R14,(R32+8*%%b),RZ,CTRL_ALU(2)
            %else
                S_FFMA_R (R24+%%b),R14,(R32+8*%%b+2*%%j),(R24+%%b),CTRL_ALU(2)
            %endif
            %assign %%b %%b+1
        %endrep
        %assign %%b 0
        %rep %1
            S_FFMA_R (R24+%%b),R15,(R33+8*%%b+2*%%j),(R24+%%b),CTRL_ALU(2)
            %assign %%b %%b+1
        %endrep
        %assign %%j %%j+1
    %endrep
    VERIFY_SHFL %1,R24
    %assign %%b 0
    %rep %1
        S_STS R3,(32*%%b),(R24+%%b),CTRL_RD(0,2),PRED_P0
        %assign %%b %%b+1
    %endrep
    S_BAR_SYNC CTRL_WAIT(1,6)
    S_ISETP_U32_I CMP_GE,P0,R0,32,CTRL_YLD(13)
    S_EXIT PRED_P0,CTRL_ALU(5)
    S_ISETP_U32_I CMP_LT,P1,R0,8,CTRL_YLD(13)
    S_SHL_I R3,R0,2,ALU
    %assign %%b 0
    %rep %1
        S_MOV_I (R24+%%b),0,ALU
        S_LDS (R24+%%b),R3,(32*%%b),CTRL_WR(0,2),PRED_P1
        %assign %%b %%b+1
    %endrep
    S_NOP READY
    VERIFY_SHFL %1,R24
    S_ISETP_U32_I CMP_NE,P0,R0,0,CTRL_YLD(13)
    S_EXIT PRED_P0,CTRL_ALU(5)
    %assign %%b 0
    %rep %1
        ADDR R4,R8,R2,(4*%%b)
        PUT R4,0,(R24+%%b)
        %assign %%b %%b+1
    %endrep
    FINISH
%endmacro

; Mode 2 of GSQ_GROUP keeps (raw block d, integer ls) instead of the
; prefill product. Decode's signed truncations must precede the outer FMUL.
; R32..55 stay live across every routed slot. R16..23 hold the 8 scales.
; Each warp stages a 256-byte tile of 8 blocks x 8 weighted subdots:
; one GU row, or four independent down rows. No atomic accumulation.
%macro VERIFY_IQ_ROWS 2
    %if %2
        S_SHF_R_U32_I R1,R1,2,ALU
    %endif
    S_LOP3_I R1,R1,3,LOP3_AND,CTRL_ALU(1)
    S_LOP3_I R24,R0,3,LOP3_AND,ALU
    S_ISETP_U32_I CMP_EQ,P1,R24,0,CTRL_YLD(13)
    S_ISETP_U32_I CMP_LT,P2,R0,16,CTRL_YLD(13)
    S_IMAD_I R89,R1,256,R0,CTRL_ALU(1)
    S_SHL_I R88,R1,8,ALU
    S_IMAD_I R90,R0,4,R88,ALU
    %assign %%i 0
    %rep 8
        S_SHF_R_U32_I (R16+%%i),(R32+3*%%i),16,CTRL_ALU(1)
        S_F16_TO_F32_H0 (R32+3*%%i),(R32+3*%%i),CTRL_ALU(1)
        %assign %%i %%i+1
    %endrep
    %if %1 = 21 || %1 = 16
        S_MOV_I R24,1,ALU
        %assign %%i 0
        %rep 8
            S_IMAD_I (R16+%%i),(R16+%%i),2,R24,CTRL_ALU(1)
            %assign %%i %%i+1
        %endrep
    %endif
    S_MOV_I R14,1,ALU
%%slot:
    %if %2
        ADDR R30,R6,R2,1024
        ADDR R10,R8,R2,8192
        %assign %%n 2
    %else
        S_SHF_R_U32_I R15,R2,3,ALU
        ADDR R30,R6,R15,4096
        ADDR R10,R8,R2,2048
        %assign %%n 8
    %endif
    %assign %%i 0
    %rep %%n
        S_LDG_E_128 (R56+4*%%i),R30,(512*%%i),CTRL_WR(0,2)
        %assign %%i %%i+1
    %endrep
    S_ISETP_U32_R CMP_LT,P4,R14,R3,CTRL_YLD(13)
    ADDR R4,R12,R14,4
    S_LDG_E R2,R4,0,CTRL_WR(1,2),PRED_P4
    S_IADD3_I R14,R14,1,RZ,CTRL_ALU(1)
    S_NOP CTRL_WAIT(1,1)
    %assign %%i 0
    %rep 8
        S_IDP4A_S8 (R24+%%i),(R33+3*%%i),(R56+4*(%%i % %%n)),RZ,CTRL_ALU(1)
        %assign %%i %%i+1
    %endrep
    %assign %%i 0
    %rep 8
        S_IDP4A_S8 (R24+%%i),(R34+3*%%i),(R57+4*(%%i % %%n)),(R24+%%i),CTRL_ALU(1)
        %assign %%i %%i+1
    %endrep
    %assign %%i 0
    %rep 8
        S_FMUL_R (R59+4*%%i),(R32+3*%%i),(R58+4*(%%i % %%n)),CTRL_ALU(1)
        %assign %%i %%i+1
    %endrep
    ; For IQ2_XS/S scale each half separately, then combine the pair.
    %if %1 = 17 || %1 = 22
        VERIFY_IQ_ADD 1
        %assign %%i 0
        %rep 8
            S_IMAD_R (R56+4*%%i),(R24+%%i),(R16+%%i),RZ,CTRL_ALU(1)
            %assign %%i %%i+1
        %endrep
        VERIFY_IQ_ADD 2
        %assign %%i 0
        %rep 8
            S_SHFL_BFLY (R57+4*%%i),(R56+4*%%i),2,CTRL_WR(3,2)
            %assign %%i %%i+1
        %endrep
        S_NOP CTRL_WAIT(8,1)
        %assign %%i 0
        %rep 8
            S_IADD3_R (R56+4*%%i),(R56+4*%%i),(R57+4*%%i),RZ,CTRL_ALU(1)
            %assign %%i %%i+1
        %endrep
    %else
        VERIFY_IQ_ADD 2
        VERIFY_IQ_ADD 1
    %endif
    %if %1 = 21 || %1 = 16
        %assign %%i 0
        %rep 8
            S_IMAD_R (R24+%%i),(R24+%%i),(R16+%%i),RZ,CTRL_ALU(1)
            %assign %%i %%i+1
        %endrep
        %if %1 = 16
            VERIFY_IQ_TRUNC 0x3e000000
        %endif
    %else
        VERIFY_IQ_TRUNC 0x3f000000
        %assign %%i 0
        %rep 8
            %if %1 = 18
                S_IMAD_R (R24+%%i),(R24+%%i),(R16+%%i),(R57+4*%%i),CTRL_ALU(1)
            %else
                S_IADD3_R (R24+%%i),(R56+4*%%i),(R57+4*%%i),RZ,CTRL_ALU(1)
            %endif
            %assign %%i %%i+1
        %endrep
        %if %1 = 18
            VERIFY_IQ_TRUNC 0x3f000000
        %else
            VERIFY_IQ_TRUNC 0x3e800000
        %endif
    %endif
    %assign %%i 0
    %rep 8
        %if %1 = 21
            S_I2F_S32 (R24+%%i),(R24+%%i),CTRL_ALU(1)
        %else
            S_I2F_S32 (R24+%%i),(R57+4*%%i),CTRL_ALU(1)
        %endif
        %assign %%i %%i+1
    %endrep
    %assign %%i 0
    %rep 8
        S_FMUL_R (R24+%%i),(R59+4*%%i),(R24+%%i),CTRL_ALU(1)
        %assign %%i %%i+1
    %endrep
    %assign %%i 0
    %rep 8
        S_STS R89,(32*%%i),(R24+%%i),CTRL_RD(3,2),PRED_P1
        %assign %%i %%i+1
    %endrep
    S_NOP CTRL_WAIT(8,1)
    %if %2
        %assign %%i 0
        %rep 4
            S_MOV_I (R56+%%i),0,ALU
            S_LDS (R56+%%i),R90,(64*%%i),CTRL_WR(3,2),PRED_P2
            %assign %%i %%i+1
        %endrep
        S_NOP CTRL_WAIT(8,1)
        ; Inactive lanes 16..31 are zero, as in the indexed down kernel.
        VERIFY_SHFL 4,R56,R60
        S_STG_E_128 R10,0,R56,CTRL_RD(3,2),PRED_P5
    %else
        S_LDS R56,R90,0,CTRL_WR(3,1)
        S_LDS R57,R90,128,CTRL_WR(3,2)
        S_FADD_R R56,R56,R57,CTRL_WAIT(8,6)
        REDUCE R56,R57,S_FADD_R
        S_STG_E R10,0,R56,CTRL_RD(3,2),PRED_P5
    %endif
    S_NOP CTRL_WAIT(10,1)
    S_BRA %%slot,PRED_P4,CTRL_ALU(5)
%endmacro

%macro VERIFY_IQ_ADD 1
    %assign %%i 0
    %rep 8
        S_SHFL_BFLY (R57+4*%%i),(R24+%%i),%1,CTRL_WR(3,2)
        %assign %%i %%i+1
    %endrep
    S_NOP CTRL_WAIT(8,1)
    %assign %%i 0
    %rep 8
        S_IADD3_R (R24+%%i),(R24+%%i),(R57+4*%%i),RZ,CTRL_ALU(1)
        %assign %%i %%i+1
    %endrep
%endmacro

%macro VERIFY_IQ_TRUNC 1
    %assign %%i 0
    %rep 8
        S_I2F_S32 (R57+4*%%i),(R24+%%i),CTRL_ALU(1)
        %assign %%i %%i+1
    %endrep
    %assign %%i 0
    %rep 8
        S_FMUL_I (R57+4*%%i),(R57+4*%%i),%1,CTRL_ALU(1)
        %assign %%i %%i+1
    %endrep
    %assign %%i 0
    %rep 8
        ; R2's next-slot load owns SB1. XU conversions need distinct
        ; scoreboards, unlike a bundle of LDGs or shuffles.
        S_F2I_S32_RN (R57+4*%%i),(R57+4*%%i),(CTRL_WR(2+(%%i & 3),2) | 0xc000)
        %if (%%i & 3) = 3
            S_NOP CTRL_WAIT(60,1)
        %endif
        %assign %%i %%i+1
    %endrep
%endmacro
