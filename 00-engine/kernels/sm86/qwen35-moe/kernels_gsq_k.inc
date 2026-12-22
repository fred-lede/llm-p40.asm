; Short Qwen4 prefill: one 16x16 tile per 128-thread CTA. Four warps
; split K in 256-element units (pairs for the narrower Q4/5 output).
; Keep the integer subscales inside the dot, the block multipliers outside
; and finish the partials in warp order. A wide stream-K tile instead
; accumulates the minimum with TF32 and rounds at different boundaries.
; ABI: Y, raw GGUF W, int8 X, D4 or DS4, M. 128 registers, 4096 B SMEM.
%macro GSQ_K_TILE 3
    %assign kw %3
    %assign kb kw/256
    %assign bs 144
    %if %2 = 5
        %assign bs 176
    %elif %2 = 6
        %assign bs 210
    %endif
    %assign wp kb*bs
    %assign pair_k (kw = 4096 && %2 != 6)
KERNEL %1
    SPECIAL R0,SR_LANEID
    SPECIAL R1,SR_CTAID_X
    SPECIAL R13,SR_TID_X
    PTR R4,0
    PTR R6,1
    PTR R8,2
    PTR R10,3
    ARG32 R14,4
    S_SHL_I R18,R13,5,CTRL_ALU(1)
    S_SHF_R_U32_I R13,R13,5,CTRL_ALU(1)
    S_SHF_R_U32_I R2,R0,2,CTRL_ALU(1)
    S_LOP3_I R3,R0,3,LOP3_AND,CTRL_ALU(4)
    S_IMAD_I R12,R1,16,R2,CTRL_ALU(1)
    S_SHL_I R15,R13,pair_k,CTRL_ALU(4)
    ADDR R6,R6,R12,wp
    ADDR R6,R6,R15,bs
    ADDR R8,R8,R2,kw
    ADDR R8,R8,R15,256
    ADDR R8,R8,R3,4
    ADDR R16,R6,R3,4
    ADDR R10,R10,R3,kw/4
    ADDR R10,R10,R15,32
    S_SHL_I R3,R3,1,ALU
    S_IMAD_R R12,R3,R14,R12,ALU
    ADDR R4,R4,R12,4
    S_MOV_I R15,0,CTRL_ALU(1)
    %assign j 0
    %rep 8
        S_MOV_I (R24+j),0,CTRL_ALU(1)
        %assign j j+1
    %endrep
%%block:
    ; One d/s pair per K32 and output column, in IMMA fragment order.
    %assign j 0
    %rep 4
        S_LDG_E_128 (R32+8*j),R10,((j&1)+8*(j/2))*kw/8,CTRL_WR(2,1)
        S_LDG_E_128 (R36+8*j),R10,((j&1)+8*(j/2))*kw/8+16,CTRL_WR(2,2)
        %assign j j+1
    %endrep
%if %2 = 6
    S_LDG_E_U16 R20,R6,208,CTRL_WR(2,1)
    S_LDG_E_U16 R21,R6,8*wp+208,CTRL_WR(2,2)
%else
    S_LDG_E_128 R80,R6,0,CTRL_WR(2,1)
    S_LDG_E_128 R84,R6,8*wp,CTRL_WR(2,2)
%if %2 = 5
    %assign j 0
    %rep 4
        S_LDG_E (R88+j),R16,16+8*wp*(j&1)+16*(j/2),CTRL_WR(2,2)
        %assign j j+1
    %endrep
%endif
%endif
    %assign j 0
    %rep 16
        S_MOV_I (R64+j),0,CTRL_ALU(1)
        %assign j j+1
    %endrep
    %assign s 0
    %rep 8
        S_LDG_E R96,R8,s*32,CTRL_WR(0,1)
        S_LDG_E R97,R8,s*32+16,CTRL_WR(0,1)
        S_LDG_E R98,R8,s*32+8*kw,CTRL_WR(0,1)
        S_LDG_E R99,R8,s*32+8*kw+16,CTRL_WR(0,2)
%if %2 = 6
        ; 210-byte GGUF blocks are only halfword aligned.
        %assign j 0
        %rep 4
            %assign off 8*wp*(j&1)+16*(j/2)
            %assign lo off+64*(s/4)+32*(s&1)
            %assign hi off+128+32*(s/4)
            S_LDG_E_U16 (R92+j),R16,lo,CTRL_WR(1,1)
            S_LDG_E_U16 (R108+j),R16,lo+2,CTRL_WR(1,1)
            S_LDG_E_U16 (R116+j),R16,hi,CTRL_WR(1,1)
            S_LDG_E_U16 (R120+j),R16,hi+2,CTRL_WR(1,2)
            %assign j j+1
        %endrep
        S_LDG_E_U16 R80,R6,192+2*s,CTRL_WR(1,1)
        S_LDG_E_U16 R81,R6,8*wp+192+2*s,CTRL_WR(1,2)
%if s = 0
        S_F16_TO_F32_H0 R20,R20,CTRL_WAIT(4,1)
        S_F16_TO_F32_H0 R21,R21,CTRL_ALU(1)
%endif
        S_NOP CTRL_WAIT(2,1)
        %assign j 0
        %rep 4
            S_IMAD_I (R92+j),(R108+j),65536,(R92+j),CTRL_ALU(1)
            S_IMAD_I (R116+j),(R120+j),65536,(R116+j),CTRL_ALU(1)
            %assign j j+1
        %endrep
        S_PRMT_I R112,R80,0x8880,RZ,CTRL_ALU(1)
        S_PRMT_I R113,R81,0x8880,RZ,CTRL_ALU(1)
        S_PRMT_I R114,R80,0x9991,RZ,CTRL_ALU(1)
        S_PRMT_I R115,R81,0x9991,RZ,CTRL_ALU(1)
        %assign j 0
        %rep 4
            S_SHF_R_U32_I (R92+j),(R92+j),4*((s/2)&1),CTRL_ALU(1)
            S_SHF_R_U32_I (R116+j),(R116+j),2*(s&3),CTRL_ALU(1)
            %assign j j+1
        %endrep
        %assign j 0
        %rep 4
            S_LOP3_I (R92+j),(R92+j),0x0f0f0f0f,LOP3_AND,CTRL_ALU(1)
            S_LOP3_I (R116+j),(R116+j),0x03030303,LOP3_AND,CTRL_ALU(1)
            %assign j j+1
        %endrep
        %assign j 0
        %rep 4
            S_IMAD_I (R92+j),(R116+j),16,(R92+j),CTRL_ALU(1)
            %assign j j+1
        %endrep
        ; Set a guard bit in each byte so subtracting 32 cannot borrow.
        %assign j 0
        %rep 4
            S_LOP3_I (R92+j),(R92+j),0x80808080,LOP3_OR,CTRL_ALU(1)
            %assign j j+1
        %endrep
        %assign j 0
        %rep 4
            S_IADD3_I (R92+j),(R92+j),-0x20202020,RZ,CTRL_ALU(1)
            %assign j j+1
        %endrep
        %assign j 0
        %rep 4
            S_LOP3_I (R92+j),(R92+j),0x80808080,LOP3_XOR,CTRL_ALU(1)
            %assign j j+1
        %endrep
        S_NOP CTRL_ALU(4)
        S_IMMA_16816_S8 R100,R92,R96,RZ,CTRL_WAIT(1,10)
        S_IMMA_16816_S8 R104,R92,R98,RZ,CTRL_ALU(10)
        S_IMMA_16816_S8 R116,R94,R97,RZ,CTRL_ALU(10)
        S_IMMA_16816_S8 R120,R94,R99,RZ,CTRL_ALU(10)
%else
        %assign j 0
        %rep 4
            S_LDG_E (R92+j),R16,(bs-128)+32*(s/2)+8*wp*(j&1)+16*(j/2),CTRL_WR(1,2)
            %assign j j+1
        %endrep
%if s = 0
        S_F16_TO_F32_H0 R20,R80,CTRL_WAIT(4,1)
        S_F16_TO_F32_H0 R21,R84,CTRL_ALU(1)
        S_F16_TO_F32_H1 R22,R80,CTRL_ALU(1)
        S_F16_TO_F32_H1 R23,R84,CTRL_ALU(1)
%endif
        %assign j 0
        %rep 4
            S_PRMT_I (R112+j),(R81+4*(j&1)+j/2),0x4440+(s&3),RZ,CTRL_ALU(1)
            %assign j j+1
        %endrep
%if s < 4
        %assign j 0
        %rep 4
            S_LOP3_I (R112+j),(R112+j),63,LOP3_AND,CTRL_ALU(1)
            %assign j j+1
        %endrep
%else
        %assign j 0
        %rep 4
            S_SHF_R_U32_I (R108+j),(R83+4*(j&1)),8*(s&3)+4*(j/2),CTRL_ALU(1)
            S_SHF_R_U32_I (R112+j),(R112+j),6,CTRL_ALU(1)
            %assign j j+1
        %endrep
        %assign j 0
        %rep 4
            S_LOP3_I (R108+j),(R108+j),15,LOP3_AND,CTRL_ALU(1)
            %assign j j+1
        %endrep
        %assign j 0
        %rep 4
            S_IMAD_I (R112+j),(R112+j),16,(R108+j),CTRL_ALU(1)
            %assign j j+1
        %endrep
%endif
        S_NOP CTRL_ALU(4)
        S_I2F_S32 R114,R114,CTRL_ALU(1)
        S_I2F_S32 R115,R115,CTRL_ALU(1)
        S_NOP CTRL_WAIT(2,1)
        %assign j 0
        %rep 4
            S_SHF_R_U32_I (R92+j),(R92+j),4*(s&1),CTRL_ALU(1)
%if %2 = 5
            S_SHF_R_U32_I (R108+j),(R88+j),s,CTRL_ALU(1)
%endif
            %assign j j+1
        %endrep
        %assign j 0
        %rep 4
            S_LOP3_I (R92+j),(R92+j),0x0f0f0f0f,LOP3_AND,CTRL_ALU(1)
%if %2 = 5
            S_LOP3_I (R108+j),(R108+j),0x01010101,LOP3_AND,CTRL_ALU(1)
%endif
            %assign j j+1
        %endrep
%if %2 = 5
        %assign j 0
        %rep 4
            S_IMAD_I (R92+j),(R108+j),16,(R92+j),CTRL_ALU(1)
            %assign j j+1
        %endrep
%endif
        S_NOP CTRL_ALU(4)
        S_IMMA_16832_S8 R100,R92,R96,RZ,CTRL_WAIT(1,10)
        S_IMMA_16832_S8 R104,R92,R98,RZ,CTRL_ALU(10)
        %assign j 0
        %rep 4
            S_F16_TO_F32_H1 (R108+j),(R32+8*j+s),CTRL_ALU(1)
            S_F16_TO_F32_H0 (R32+8*j+s),(R32+8*j+s),CTRL_ALU(1)
            %assign j j+1
        %endrep
        %assign j 0
        %rep 8
            S_FFMA_R (R72+j),(R114+((j/2)&1)),(R108+(j&1)+2*(j/4)),(R72+j),CTRL_ALU(1)
            %assign j j+1
        %endrep
%endif
        %assign j 0
        %rep 8
            S_IMAD_R (R100+j),(R100+j),(R112+((j/2)&1)),RZ,CTRL_ALU(1)
            %assign j j+1
        %endrep
%if %2 = 6
        %assign j 0
        %rep 8
            S_IMAD_R (R100+j),(R116+j),(R114+((j/2)&1)),(R100+j),CTRL_ALU(1)
            %assign j j+1
        %endrep
%endif
        %assign j 0
        %rep 8
            S_I2F_S32 (R100+j),(R100+j),CTRL_ALU(1)
            %assign j j+1
        %endrep
        %assign j 0
        %rep 8
            S_FFMA_R (R64+j),(R100+j),(R32+8*((j&1)+2*(j/4))+s),(R64+j),CTRL_ALU(1)
            %assign j j+1
        %endrep
        %assign s s+1
    %endrep
%if %2 != 6
    %assign j 0
    %rep 8
        S_FMUL_R (R72+j),(R72+j),(R22+((j/2)&1)),CTRL_ALU(1)
        %assign j j+1
    %endrep
    %assign j 0
    %rep 8
        S_FFMA_NEGC_R (R64+j),(R64+j),(R20+((j/2)&1)),(R72+j),CTRL_ALU(1)
        %assign j j+1
    %endrep
%endif
    %assign j 0
    %rep 8
%if %2 = 6
        S_FFMA_R (R24+j),(R64+j),(R20+((j/2)&1)),(R24+j),CTRL_ALU(1)
%else
        S_FADD_R (R24+j),(R24+j),(R64+j),CTRL_ALU(1)
%endif
        %assign j j+1
    %endrep
%if pair_k
    S_LOP3_I R19,R15,1,LOP3_AND,CTRL_ALU(1)
    S_MOV_I R12,1,ALU
    S_IMAD_I R19,R19,6,R12,ALU
%else
    S_MOV_I R19,4,ALU
%endif
    S_IADD3_I R15,R15,1,RZ,ALU
    S_ISETP_U32_I CMP_LT,P0,R15,kb/4,CTRL_YLD(13)
    ADDR R6,R6,R19,bs
    ADDR R16,R16,R19,bs
    ADDR R8,R8,R19,256
    ADDR R10,R10,R19,32
    S_BRA %%block,PRED_P0
    S_STS_128 R18,0,R24,CTRL_RD(0,1)
    S_STS_128 R18,16,R28,CTRL_RD(0,2)
    S_BAR_SYNC CTRL_WAIT(1,6)
    S_ISETP_U32_I CMP_NE,P0,R13,0,CTRL_YLD(13)
    S_EXIT PRED_P0,ALU
    %assign w 1
    %rep 3
        S_LDS_128 (R32+8*w),R18,1024*w,CTRL_WR(w,1)
        S_LDS_128 (R36+8*w),R18,1024*w+16,CTRL_WR(w,2)
        %assign w w+1
    %endrep
    ADDR R6,R4,R14,4
    ADDR R8,R4,R14,32
    ADDR R10,R4,R14,36
    %assign w 1
    %rep 3
        S_NOP CTRL_WAIT(1<<w,1)
        %assign j 0
        %rep 8
            S_FADD_R (R24+j),(R24+j),(R32+8*w+j),CTRL_ALU(1)
            %assign j j+1
        %endrep
        %assign w w+1
    %endrep
    %assign j 0
    %rep 8
        S_STG_E (R4+2*(j&1)+4*(j/4)),32*((j/2)&1),(R24+j),CTRL_RD(0,2)
        %assign j j+1
    %endrep
    S_NOP READY
    FINISH
%endmacro
GSQ_K_TILE k_gsq_q4_2048,4,2048
GSQ_K_TILE k_gsq_q4_4096,4,4096
GSQ_K_TILE k_gsq_q5_2048,5,2048
GSQ_K_TILE k_gsq_q5_4096,5,4096
GSQ_K_TILE k_gsq_q6_2048,6,2048
GSQ_K_TILE k_gsq_q6_4096,6,4096
%unmacro GSQ_K_TILE 3
