; SiLU and optional Q/K normalization for one conv4 output in R24.
    ; SiLU(R24)
    S_FMUL_I            R25, R24, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R25, R25, CTRL_WR(3, 4)
    S_FADD_I            R25, R25, F32_ONE, CTRL_WAIT(8, 6)
    S_MUFU              MUFU_RCP, R25, R25, CTRL_WR(3, 4)
    S_FMUL_R            R24, R24, R25, CTRL_WAIT(8, 6)

    ; Optional fused head L2-norm (CTA-uniform P4!)
    S_BRA               C4_STORE, PRED_NP4, CTRL_ALU(5)
%ifdef GSQ_MMQ
    ; Match the float4 reduction in the Q/K prologue. The same input
    ; is read by all four warps after the CTA barrier; the loop already
    ; synchronizes before overwriting the buffer for the next token.
    S_SHL_I R25,R0,2,CTRL_ALU(1)
    S_SHL_I R26,R3,4,CTRL_ALU(4)
    S_STS R25,0,R24,CTRL_RD(3,2)
    S_BAR_SYNC CTRL_WAIT(8,6)
    S_LDS_128 R28,R26,0,CTRL_WR(3,2)
    S_FMUL_R R26,R29,R29,CTRL_WAIT(8,4)
    S_FFMA_R R26,R28,R28,R26,CTRL_ALU(4)
    S_FFMA_R R26,R30,R30,R26,CTRL_ALU(4)
    S_FFMA_R R26,R31,R31,R26,CTRL_ALU(4)
    REDUCE R26,R27,S_FADD_R
    S_FMUL_I R27,R15,0x3c000000,ALU
    S_FFMA_I R26,R26,0x3c000000,R27,ALU
    XU MUFU_RSQ,R26,R26
    S_FMUL_R R24,R24,R26,ALU
    S_FMUL_I R24,R24,F32_INV_SQRT128,ALU
%else
    S_FMUL_R            R26, R24, R24, CTRL_ALU(6)
    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R27, R26, _d, CTRL_WR(3, 4)
        S_FADD_R        R26, R26, R27, CTRL_WAIT(8, 6)
        %assign _d (_d >> 1)
    %endrep
    S_STS               R36, 0, R26, CTRL_RD(RB120(5), 4), PRED_P5
    S_BAR_SYNC          CTRL_WAIT(WB120(32), 6)         ; SM120: STS read R26 (3.8)
    S_LDS_128           R28, RZ, 0, CTRL_WR(3, 4)
    S_FADD_R            R26, R28, R29, CTRL_WAIT(8, 1)
    S_FADD_R            R27, R30, R31, CTRL_ALU(4)
    S_FADD_R            R26, R26, R27, CTRL_ALU(4)
    S_FADD_R            R26, R26, R15, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R26, R26, CTRL_WR(3, 4)
    S_FMUL_R            R24, R24, R26, CTRL_WAIT(8, 6)
%endif

C4_STORE:
    S_STG_E             R10, 0, R24, CTRL_RD(4, 2)
