; ============================================================================
; ctx/ctx_init.asm - BAR0 MMIO gf100_grctx init for GP102 / P40 (SM61)
;
; Task 3 of docs/superpowers/plans/2026-12-26-nouveau-gf100-grctx.md.
; Design: docs/superpowers/specs/2026-12-26-nouveau-gf100-grctx-design.md
; Constants: ctx_consts.inc (included via ../nvrm_consts.inc).
;
; This file is %include'd by ../nvrm.asm AFTER nvrm_consts.inc, so the
; CTX_* and GPU_* defines are already in scope.  It is also written to
; assemble standalone (fallback %define guards below) for offline checks.
;
; Safety contract (see ctx/RESEARCH.md verdict: unknown):
;   * No blind MMIO writes.  If [g_gpu + GPU_MMIO_PTR] (offset 88) is 0
;     (no BAR0 mapping -- the Pascal path never allocates a USERMODE
;     doorbell, nvrm.asm Step 6 comment), both entry points return -1
;     without touching any register.  gpu_init then aborts via .ctx_fail
;     instead of latching g_gpu_poisoned.
;   * All polls are bounded (1,000,000 iterations) and return a distinct
;     negative step code on timeout.
;   * Both entry points preserve rbx, r12-r15; only rax/rcx/rdx/r8/r9
;     are clobbered.  rbx = g_gpu on entry.
;
; ctx_init(rbx = g_gpu) -> rax: 0 ok, <0 error step
;   1. force-on CTX_PWR_MODE_FORCE_ON (bit31), poll until bit31 clears
;   2. write CTX_SCC_RAM = 1
;   3. FECS bind: CTX_CHAN_ADDR = GPU_HCH_COMP, CTX_CHAN_START = 1,
;      CTX_FECS_BIND = 1, poll CTX_CHAN_STATUS until non-zero
; ctx_generate(rbx = g_gpu) -> rax: 0 ok, <0 error step
;   1. write golden context image (ctx_golden, 64 qwords) into the
;      scratch buffer, then trigger unload: clear bit31 of
;      CTX_UNLOAD_CTRL, write 0x100 to CTX_CTXSW_INT, poll
;      CTX_UNLOAD_STATUS until non-zero.
; ============================================================================

%ifndef CTX_PWR_MODE_FORCE_ON
%define CTX_PWR_MODE_FORCE_ON          0x404170
%endif
%ifndef CTX_SCC_RAM
%define CTX_SCC_RAM                    0x40802c
%endif
%ifndef CTX_CHAN_ADDR
%define CTX_CHAN_ADDR                  0x409500
%endif
%ifndef CTX_CHAN_START
%define CTX_CHAN_START                 0x409504
%endif
%ifndef CTX_CHAN_STATUS
%define CTX_CHAN_STATUS                0x409800
%endif
%ifndef CTX_FECS_BIND
%define CTX_FECS_BIND                  0x409840
%endif
%ifndef CTX_CTXSW_INT
%define CTX_CTXSW_INT                  0x409000
%endif
%ifndef CTX_UNLOAD_STATUS
%define CTX_UNLOAD_STATUS              0x409b00
%endif
%ifndef CTX_UNLOAD_CTRL
%define CTX_UNLOAD_CTRL                0x409b04
%endif
%ifndef GPU_MMIO_PTR
%define GPU_MMIO_PTR                   88
%endif
%ifndef GPU_HCH_COMP
%define GPU_HCH_COMP                   48
%endif

%ifndef CTX_INIT_ASM_GUARD
%define CTX_INIT_ASM_GUARD 1

section .bss
alignb 8
ctx_golden: resq 64                    ; golden context image scratch

section .text
global ctx_init
global ctx_generate

; ----------------------------------------------------------------------------
; ctx_init(rbx = g_gpu) -> rax: 0 ok, -1 no BAR0 mapping, -2 force-on
; timeout, -4 channel-status timeout.
; ----------------------------------------------------------------------------
ctx_init:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rbx                    ; r12 = g_gpu (rbx preserved below)
    mov     r13, [r12 + GPU_MMIO_PTR]   ; r13 = BAR0 base
    test    r13, r13
    jz      .no_mmio
    ; 1. force-on: set bit31, poll until bit31 clears (bounded).
    mov     dword [r13 + CTX_PWR_MODE_FORCE_ON], 0x80000000
    xor     ecx, ecx
.ctx_pwr_lp:
    mov     eax, [r13 + CTX_PWR_MODE_FORCE_ON]
    test    eax, 0x80000000
    jz      .pwr_ok
    inc     ecx
    cmp     ecx, 1000000
    jb      .ctx_pwr_lp
    mov     rax, -2
    jmp     .out
.pwr_ok:
    ; 2. SCC RAM init.
    mov     dword [r13 + CTX_SCC_RAM], 1
    ; 3. FECS bind: channel addr + start + bind, poll status.
    mov     eax, [r12 + GPU_HCH_COMP]
    mov     dword [r13 + CTX_CHAN_ADDR], eax
    mov     dword [r13 + CTX_CHAN_START], 1
    mov     dword [r13 + CTX_FECS_BIND], 1
    xor     ecx, ecx
.ctx_st_lp:
    mov     eax, [r13 + CTX_CHAN_STATUS]
    test    eax, eax
    jnz     .st_ok
    inc     ecx
    cmp     ecx, 1000000
    jb      .ctx_st_lp
    mov     rax, -4
    jmp     .out
.st_ok:
    xor     eax, eax
    jmp     .out
.no_mmio:
    mov     rax, -1
.out:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; ctx_generate(rbx = g_gpu) -> rax: 0 ok, -1 no BAR0 mapping, -5 unload
; status timeout.
; ----------------------------------------------------------------------------
ctx_generate:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rbx
    mov     r13, [r12 + GPU_MMIO_PTR]
    test    r13, r13
    jz      .no_mmio
    ; Golden context image: 64 qwords, magic 0xC7A11CE5 + index.
    lea     rdi, [rel ctx_golden]
    xor     ecx, ecx
.gen_lp:
    cmp     ecx, 64
    jae     .gen_done
    mov     rax, 0xC7A11CE500000000
    or      rax, rcx
    mov     [rdi + rcx*8], rax
    inc     ecx
    jmp     .gen_lp
.gen_done:
    ; Trigger unload: clear bit31 of CTX_UNLOAD_CTRL, fake context-switch
    ; interrupt 0x100, poll CTX_UNLOAD_STATUS until non-zero (bounded).
    mov     eax, [r13 + CTX_UNLOAD_CTRL]
    and     eax, 0x7fffffff
    mov     dword [r13 + CTX_UNLOAD_CTRL], eax
    mov     dword [r13 + CTX_CTXSW_INT], 0x100
    xor     ecx, ecx
.unl_lp:
    mov     eax, [r13 + CTX_UNLOAD_STATUS]
    test    eax, eax
    jnz     .unl_ok
    inc     ecx
    cmp     ecx, 1000000
    jb      .unl_lp
    mov     rax, -5
    jmp     .out
.unl_ok:
    xor     eax, eax
    jmp     .out
.no_mmio:
    mov     rax, -1
.out:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

%endif ; CTX_INIT_ASM_GUARD
