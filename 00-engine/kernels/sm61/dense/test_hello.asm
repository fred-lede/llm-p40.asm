; ============================================================================
; test_hello.asm - SM61 (GP102 / Tesla P40) hardware smoke host driver.
; Mirrors 00-engine/kernels/sm70/dense/test_hello.asm, smoke-sized:
; ONE kernel (k_smoke: out[tid] = tid*3 + base), grid 1x1x1, block 128.
; Launch path per RESEARCH §1: Pascal classes (NVC0C0 compute, NVC0B5 DMA),
; QMD v02_01 (256 B), SET_QMD_VERSION issued once at gpu_init.
; Open §2 items exercised here: PROGRAM dispatch via CIRCULAR_QUEUE_ADDR/
; PROGRAM_OFFSET (dw8/9/10), CB0 param window, RELEASE0 semaphore.
; ============================================================================

%include "nvrm_consts_theirs.inc"
%include "nvrm_consts_sm61.inc"
%include "nvrm_defs.inc"
%include "sass_sm61.inc"

extern g_gpu
extern gpu_init
extern gpu_alloc
extern gpu_submit_compute
extern gpu_wait_u64
extern gpu_fill_qmd_base
extern gpu_dma_copy
extern sys_write_str
extern sys_print_u64
extern sys_print_hex64

BITS 64
DEFAULT rel

section .rodata
msg_banner:    db "sm61 test_hello: k_smoke out[tid]=tid*3+0x1000", 10, 0
msg_initfl:    db "gpu_init failed, err=", 0
msg_rmstat:    db " rmStatus=", 0
msg_initok:    db "gpu_init ok", 10, 0
msg_launch:    db "launching k_smoke...", 10, 0
msg_tout:      db "TIMEOUT, sem=", 0
msg_done:      db "semaphore ok", 10, 0
msg_dmaok:     db "dma readback ok", 10, 0
msg_pass1:     db "PASS out[0]=", 0
msg_pass2:     db " out[127]=", 0
msg_fail:      db "FAIL test=", 0
msg_tid:       db " tid=", 0
msg_got:       db " got=", 0
msg_exp:       db " exp=", 0
msg_nl:        db 10, 0

; k_smoke SASS image (same oracle stream as kernels_sm61.asm; verify-sass
; audits that object, this copy is what gets DMA'd into the VRAM prog buffer)
global k_smoke
k_smoke:
    K_SMOKE_SASS

section .text
global _start

_start:
    lea     rdi, [rel msg_banner]
    call    sys_write_str

    ; 1. Initialize GPU 0 (Tesla P40)
    xor     edi, edi
    call    gpu_init
    test    rax, rax
    jns     .init_ok

    neg     rax
    push    rax
    lea     rdi, [rel msg_initfl]
    call    sys_write_str
    pop     rdi
    call    sys_print_u64
    lea     rdi, [rel msg_rmstat]
    call    sys_write_str
    lea     rax, [rel g_gpu]
    mov     edi, [rax + 84]
    call    sys_print_hex64
    lea     rdi, [rel msg_nl]
    call    sys_write_str
    mov     edi, 1
    mov     eax, SYS_exit_group
    syscall

.init_ok:
    lea     rdi, [rel msg_initok]
    call    sys_write_str

    ; 2. Allocate 64KB VRAM for SM61 SASS code (CPU WC mapped), copy k_smoke
    mov     rdi, 0x10000
    mov     rsi, (GPU_ALLOC_CPU | GPU_ALLOC_WC)
    call    gpu_alloc
    mov     r12, rax                    ; r12 = prog_va

    mov     rdi, r12
    lea     rsi, [rel k_smoke]
    mov     rcx, SM61_K_SMOKE_SIZE
    rep     movsb
    sfence

    ; 3. Allocate 64KB low-VA Sysmem: QMD(+0x000), cbuf(+0x100),
    ;    pushbuf(+0x1000), sem(+0x2000), readback(+0x3000)
    mov     rdi, 0x10000
    mov     rsi, (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA)
    call    gpu_alloc
    mov     r13, rax

    ; 4. Allocate 64KB pure VRAM for out[] (128 u32 = 512 B used)
    mov     rdi, 0x10000
    xor     esi, esi
    call    gpu_alloc
    mov     r14, rax

    ; 5. Build QMD (Pascal NVC0C0 v02_01) at r13+0x000, cbuf at r13+0x100
    mov     rdi, r13
    mov     rsi, r12                    ; prog_va = k_smoke SASS buffer
    mov     rdx, 0x10000
    lea     rcx, [r13 + 0x100]
    mov     r8d, 24                     ; register count (kernel uses R0-R5)
    mov     r9d, 0x400                  ; shmem (unused; clamped to min)
    call    gpu_fill_qmd_base
    ; grid (1,1,1) is the fill default (dw12=1, dw13=1)
    mov     dword [r13 + 18*4], (128 << 16) | QMD_VERSION_V02_01   ; block_x=128
    ; Args at ptxas-assigned param offsets: p0 u64 out @0x140, p1 u32 base @0x148
    mov     [r13 + 0x100 + 0x140], r14
    mov     dword [r13 + 0x100 + 0x148], 0x1000

    ; 6. RELEASE0 -> semaphore at r13+0x2000 (v02_01: enable bit lives in dw4,
    ;    set by the fill; addr/payload dwords same as Volta: dw23/24/25)
    lea     rax, [r13 + 0x2000]
    mov     qword [rax], 0
    mov     qword [rax + 8], 0
    mov     [r13 + QMD_REL0_ADDR_LO_OFF], eax
    shr     rax, 32
    and     eax, 0xff
    or      eax, QMD_REL0_STRUCT_1W
    mov     [r13 + QMD_REL0_ADDR_HI_OFF], eax
    mov     dword [r13 + QMD_REL0_PAYLOAD_OFF], 0x12345678
    or      dword [r13 + 4*4], QMD_DW4_REL0_EN

    ; 7. Compute pushbuffer at r13+0x1000 (Pascal NVC0C0 methods, §1)
    lea     r8, [r13 + 0x1000]
    xor     ecx, ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_INV_SHADER_CACHES_NO_WFI, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC3C0_INV_ALL_CACHES_VAL
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_INVALIDATE_SKED_CACHES, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], 0
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_SEND_PCAS_A, 1)
    inc     ecx
    mov     rax, r13
    shr     rax, 8
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC3C0_SEND_SIGNALING_PCAS_B, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC3C0_PCAS_INVALIDATE_SCHEDULE
    inc     ecx

    lea     rdi, [rel msg_launch]
    call    sys_write_str

    lea     rdi, [r13 + 0x1000]
    mov     esi, 8
    call    gpu_submit_compute

    ; Spin on RELEASE0 semaphore (timeout inside gpu_wait_u64)
    lea     rdi, [r13 + 0x2000]
    mov     rsi, 0x12345678
    call    gpu_wait_u64
    test    rax, rax
    jz      .sem_ok

    lea     rdi, [rel msg_tout]
    call    sys_write_str
    mov     rdi, [r13 + 0x2000]
    call    sys_print_hex64
    lea     rdi, [rel msg_nl]
    call    sys_write_str
    mov     edi, 99
    mov     eax, SYS_exit_group
    syscall

.sem_ok:
    lea     rdi, [rel msg_done]
    call    sys_write_str

    ; 8. DMA readback 1KB (NVC0B5) pure VRAM -> Sysmem
    lea     rdi, [r13 + 0x3000]
    mov     rsi, r14
    mov     rdx, 0x400
    call    gpu_dma_copy
    test    rax, rax
    jns     .dma_ok
    push    rax
    lea     rdi, [rel msg_tout]
    call    sys_write_str
    pop     rdi
    call    sys_print_hex64
    lea     rdi, [rel msg_nl]
    call    sys_write_str
    mov     edi, 98
    mov     eax, SYS_exit_group
    syscall
.dma_ok:
    lea     rdi, [rel msg_dmaok]
    call    sys_write_str

    ; Verify: out[tid] == tid*3 + 0x1000 for tid in 0..127
    lea     r8, [r13 + 0x3000]
    xor     ecx, ecx
.v:
    cmp     ecx, 128
    jae     .v_ok
    mov     eax, [r8 + rcx*4]
    lea     edx, [rcx + rcx*2 + 0x1000]
    cmp     eax, edx
    jne     .fail
    inc     ecx
    jmp     .v
.v_ok:
    lea     rdi, [rel msg_pass1]
    call    sys_write_str
    mov     edi, [r8]
    call    sys_print_hex64
    lea     rdi, [rel msg_pass2]
    call    sys_write_str
    mov     edi, [r8 + 127*4]
    call    sys_print_hex64
    lea     rdi, [rel msg_nl]
    call    sys_write_str
    xor     edi, edi
    mov     eax, SYS_exit_group
    syscall

.fail:
    push    rdx
    push    rax
    push    rcx
    lea     rdi, [rel msg_fail]
    call    sys_write_str
    mov     edi, 1
    call    sys_print_u64
    lea     rdi, [rel msg_tid]
    call    sys_write_str
    pop     rdi
    call    sys_print_u64
    lea     rdi, [rel msg_got]
    call    sys_write_str
    pop     rdi
    call    sys_print_hex64
    lea     rdi, [rel msg_exp]
    call    sys_write_str
    pop     rdi
    call    sys_print_hex64
    lea     rdi, [rel msg_nl]
    call    sys_write_str
    mov     edi, 2
    mov     eax, SYS_exit_group
    syscall
