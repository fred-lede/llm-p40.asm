; R13 = scaled inner product. R28 = gate (wait on barrier 0).
    ; signed sqrt: mag = sqrt(max(|s|, 1e-6)), restore sign (0 if |s| == 0)
    S_LOP3_I            R26, R13, 0x80000000, LOP3_AND, CTRL_ALU(1) ; sign_bit
    S_LOP3_I            R27, R13, 0x7fffffff, LOP3_AND, CTRL_ALU(6) ; abs_s
    S_ISETP_U32_I       CMP_EQ, P2, R27, 0, CTRL_ALU(1)
    S_MOV_I             R28, 0x358637bd, CTRL_ALU(5)   ; 1e-6f: FMNMX reads R28 five cycles after MOV
    S_FMAX_R            R28, R27, R28, CTRL_ALU(6)      ; clamped = max(|s|, 1e-6)
%ifdef GSQ_MMQ
    XU 8,R28,R28                       ; MUFU.SQRT, not x * rsqrt(x)
%else
    S_MUFU              MUFU_RSQ, R29, R28, CTRL_WR(0, 4)
    S_FMUL_R            R28, R28, R29, CTRL_WAIT(1, 6)  ; sqrt(clamped)
%endif
    S_LOP3_R            R28, R28, R26, LOP3_OR, CTRL_ALU(6) ; apply sign
    S_SEL_R             R28, RZ, R28, P2, CTRL_ALU(6)   ; 0 if s == 0

    ; g = sigmoid(R28)
    S_FMUL_I            R28, R28, F32_NEG_LOG2E, CTRL_ALU(6)
    S_MUFU              MUFU_EX2, R28, R28, CTRL_WR(0, 4)
    S_FADD_I            R28, R28, F32_ONE, CTRL_WAIT(1, 6)
    S_MUFU              MUFU_RCP, R28, R28, CTRL_WR(0, 4)
