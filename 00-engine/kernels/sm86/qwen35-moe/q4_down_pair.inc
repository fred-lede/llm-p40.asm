; Qwen4 ED: same arguments as k_moe_down_q4k_accum, no residual.
; Grid (256, batch), 128 threads, 64 registers, 1024 bytes shared.
; Each warp owns adjacent rows. R16..23 survive both uses of a block.
KERNEL k_q4_down_pair
%include "q4_down_setup.inc"
    S_LDS               R59, RZ, 0, CTRL_WR(5, 1)
    S_SHL_I             R1, R1, 1, CTRL_ALU(1)
    S_MOV_I             R8, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R9, F32_ZERO, CTRL_ALU(1)
    S_MOV_I             R38, 0, CTRL_ALU(3)           ; rank byte offset
    S_IMAD_R            R59, R59, R47, R1, CTRL_WAIT(32, 6)
    S_IMAD_WIDE_U32_R   R6, R59, R45, R54, ALU
    ADDR                R10, R6, R39, 1
    S_LDG_E_128         R12, R6, 0, CTRL_WR(1, 1)
    S_LDG_E             R30, R10, 0, CTRL_WR(1, 1)
.rank:
    S_LDG_E_128         R48, R6, 288, CTRL_WR(2, 1)
    S_LDG_E             R52, R10, 288, CTRL_WR(2, 1)
    S_LDG_E_128         R16, R56, 0, CTRL_WR(3, 1)
    S_LDG_E_128         R20, R56, 128, CTRL_WR(4, 1)
    S_LDS               R41, R38, 128, CTRL_WR(5, 1)

    ; Keep each dot in its own register across the two superblocks.
    ; Refill the even row's weights while the odd row uses the same X.
    EMIT_Q4K_COMPUTE_STAGE 12, 30, 2, 1, R29
    S_LDG_E_128         R12, R6, 144, CTRL_WR(1, 1)
    S_LDG_E             R30, R10, 144, CTRL_WR(1, 1)
    EMIT_Q4K_COMPUTE_STAGE 48, 52, 4, 1, R3
    S_LDG_E_128         R48, R6, 432, CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E             R52, R10, 432, CTRL_WR_RD_WAIT(2, 0, 0, 1)
    S_LDG_E_128         R16, R56, 1024, CTRL_WR(3, 1)
    S_LDG_E_128         R20, R56, 1152, CTRL_WR(4, 1)
    S_IADD3_I           R38, R38, 4, RZ, CTRL_WAIT(32, 6)
    S_ISETP_U32_I       CMP_LT, P1, R38, 32, CTRL_YLD(13)
    S_LDS               R59, R38, 0, CTRL_WR(5, 1), PRED_P1

    EMIT_Q4K_COMPUTE_STAGE 12, 30, 2, 0, R29
    ; Retire both address reads before advancing to the next expert.
    S_IMAD_R            R59, R59, R47, R1, CTRL_WAIT(33, 6), PRED_P1
    S_IMAD_WIDE_U32_R   R6, R59, R45, R54, ALU, PRED_P1
    S_IMAD_WIDE_U32_I   R10, R39, 1, R6, ALU, PRED_P1
    S_LDG_E_128         R12, R6, 0, CTRL_WR(1, 1), PRED_P1
    S_LDG_E             R30, R10, 0, CTRL_WR(1, 1), PRED_P1
    EMIT_Q4K_COMPUTE_STAGE 48, 52, 4, 0, R3
    S_IMAD_WIDE_U32_I   R56, R28, 2048, R56, CTRL_ALU(1)
    S_FFMA_R            R8, R29, R41, R8, CTRL_ALU(1)
    S_FFMA_R            R9, R3, R41, R9, ALU
    S_BRA               .rank, PRED_P1, CTRL_ALU(5)

    %assign _d 16
    %rep 5
        S_SHFL_BFLY     R20, R8, _d, CTRL_WR(1, 1)
        S_SHFL_BFLY     R21, R9, _d, CTRL_WR(2, 4)
        S_FADD_R        R8, R8, R20, CTRL_WAIT(2, 1)
        S_FADD_R        R9, R9, R21, CTRL_WAIT(4, 6)
        %assign _d (_d >> 1)
    %endrep
    S_ISETP_U32_I       CMP_NE, P0, R0, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(4)
    PTR                 R6, 2
    S_IMAD_R            R12, R44, R47, R1, ALU
    ADDR                R6, R6, R12, 4
    S_STG_E_64          R6, 0, R8, ALU
    FINISH
