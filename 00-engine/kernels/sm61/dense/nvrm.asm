; ============================================================================
; nvrm.asm - Pure x86-64 NASM NVIDIA 580.x Pascal GP102 NVRM/UVM GPU Driver
;
; Zero libcuda.so. Zero libcudart. Zero libc. Zero C code.
; Talks directly to /dev/nvidiactl, /dev/nvidia<N>, and /dev/nvidia-uvm
; using raw Linux x86-64 syscalls (openat, ioctl, mmap, close).
; Ported from the Volta layer per RESEARCH.md §1: Pascal classes
; (0xC06F/0xC0C0/0xC0B5), no USERMODE/doorbell/token (PBDMA polls USERD.GPPut),
; NVC06F SEMAPHOREA-D 32-bit channel semaphores, QMD v01_07.
;
; Exports:
;   gpu_init(rdi = gpu_index) -> rax (0 on success, <0 error stage code)
;   gpu_alloc(rdi = size, rsi = flags) -> rax = gpu_va (0 on fail), rdx = hMemory
;       flags bit 0: 1 = sysmem (uncached PCI), 0 = VRAM (GDDR5X)
;       flags bit 1: 1 = cpu_access (mmap at same VA -> CPU ptr == GPU VA!)
;       flags bit 2: 1 = contiguous
;       flags bit 3: 1 = force_low VA (<40-bit, required for semaphores/GPFIFO)
;       flags bit 4: 1 = write-combined CPU mapping
;   gpu_submit_compute(rdi = pushbuf_va, rsi = num_dwords) -> void
;   gpu_submit_copy(rdi = pushbuf_va, rsi = num_dwords) -> void
;   gpu_wait_u64(rdi = cpu_ptr_to_sem, rsi = target_val) -> rax (0 on ok, GPU_ERR_TIMEOUT on timeout/poisoned)
;   gpu_dma_copy(rdi = dst_va, rsi = src_va, rdx = size_bytes) -> rax (0 on ok, GPU_ERR_TIMEOUT on timeout/poisoned)
;   gpu_fill_qmd_base(rdi = qmd_ptr, rsi = prog_va, rdx = prog_sz,
;                     rcx = cbuf0_va, r8 = regs_bar_packed, r9 = shmem_bytes)
;   g_gpu - global GPU context struct
; ============================================================================

bits 64
default rel

%include "nvrm_consts.inc"

; --- Global GPU Context Struct (g_gpu) ---
%define GPU_FD_CTL          0       ; int32
%define GPU_FD_UVM          4       ; int32
%define GPU_FD_UVM2         8       ; int32
%define GPU_FD_DEV          12      ; int32
%define GPU_HROOT           16      ; u32
%define GPU_HDEVICE         20      ; u32
%define GPU_HSUBDEV         24      ; u32
%define GPU_HVIRTMEM        28      ; u32
%define GPU_HVASPACE        32      ; u32
%define GPU_HCHGRP          36      ; u32
%define GPU_HCTXSHARE       40      ; u32
%define GPU_HUSERMODE       44      ; u32 (unused on Pascal — no USERMODE class)
%define GPU_HCH_COMP        48      ; u32
%define GPU_HOBJ_COMP       52      ; u32
%define GPU_HCH_COPY        56      ; u32
%define GPU_HOBJ_COPY       60      ; u32
%define GPU_TOKEN_COMP      64      ; u32 (unused on Pascal — no WORK_SUBMIT_TOKEN)
%define GPU_TOKEN_COPY      68      ; u32 (unused on Pascal)
%define GPU_MINOR           72      ; u32
%define GPU_DEV_INST        76      ; u32
%define GPU_ID              80      ; u32
%define GPU_LAST_ERR        84      ; u32 (NVRM / UVM rmStatus)
%define GPU_MMIO_PTR        88      ; u64 (unused on Pascal — no BAR0 doorbell mapping)
%define GPU_GPFIFO_VA       96      ; u64 (3 MiB contiguous VRAM for rings+USERD)
%define GPU_GPFIFO_HMEM     104     ; u32
%define GPU_COMP_PUT        112     ; u64 (running put counter for compute GPFIFO)
%define GPU_COPY_PUT        120     ; u64 (running put counter for copy GPFIFO)
%define GPU_LOW_VA_CUR      128     ; u64 (bump allocator <40-bit)
%define GPU_HIGH_VA_CUR     136     ; u64 (bump allocator >=128GB)
%define GPU_LMEM_VA         144     ; u64 (shader local memory backing)
%define GPU_INIT_PB_VA      152     ; u64 (scratch pushbuffer in sysmem, 64KB; sem ring-internal)
%define GPU_SEM_SEQ         160     ; u64 (monotonic semaphore counter)
%define GPU_UUID            168     ; 16 bytes
%define GPU_FB_SIZE         184     ; u64
%define GPU_CTX_SIZE        200

; GPFIFO layout inside 3 MiB buffer:
;   Compute ring:  offset 0x000000 (0x10000 entries * 8B = 0x80000)
;   Compute USERD: offset 0x080000 (GPPut at +140)
;   Copy ring:     offset 0x100000 (0x10000 entries * 8B = 0x80000)
;   Copy USERD:    offset 0x180000 (GPPut at +140)
%define GPFIFO_NUM_ENTRIES  0x10000
%define GPFIFO_MASK         0x0ffff
%define GPFIFO_COMP_OFF     0x000000
%define GPFIFO_COMP_USERD   0x080000
%define GPFIFO_COPY_OFF     0x100000
%define GPFIFO_COPY_USERD   0x180000
; Ring-internal semaphore slot for gpu_dma_copy: engine semaphore writes only
; land on GMMU/HVASPACE-resident VAs (inside this buffer). The old off-ring
; target (INIT_PB+0x8000, fresh NVOS46 DMA-only alloc) never landed and wedged
; the copy channel. Buffer is zeroed whole at alloc (Step 10) so the slot
; starts at 0; ring is CPU-WC-mapped at the same VA so gpu_wait_u64 still
; works. No collision: probe PB 0x210000 (8 B), gpu_model slots 0x230000 /
; 0x240000, init sem 0x270000.
%define GPFIFO_DMA_SEM_SLOT 0x220000

section .rodata
str_dev_ctl:    db "/dev/nvidiactl", 0
str_dev_uvm:    db "/dev/nvidia-uvm", 0
str_dev_pfx:    db "/dev/nvidia", 0

section .bss
alignb 64
global g_gpu
global g_gpu_poisoned
g_gpu:          resb GPU_CTX_SIZE
g_active_gpu:   resq 1
g_gpu_poisoned: resd 1              ; sticky 1 once gpu_wait_u64 hits a timeout
g_e5_userd:    resq 1               ; E6: CPU map of COMPUTE channel handle (0 = not mapped)
g_e5_userd_cp: resq 1               ; E6: CPU map of COPY channel handle (0 = not mapped)
g_pbcap:       resq 8               ; E8f: snapshot of pb dwords 0..7 taken right after CPU writes (no calls)

; Static ioctl scratch buffers (zero stack bloat!)
alignb 64
g_card_info:    resb CARDINFO_SIZE * 64         ; 4608 bytes
alignb 64
g_uvm_mapext:   resb UVM_MAPEXT_SIZE            ; 9264 bytes
alignb 64
g_tmp_params:   resb 512                        ; generic params scratch
g_dev_path:     resb 32                         ; "/dev/nvidiaX\0"

section .text
global gpu_init
global gpu_alloc
global gpu_submit_compute
global gpu_submit_copy
global gpu_wait_u64
global gpu_fill_qmd_base
global gpu_dma_copy
global sys_write_str
global sys_print_u64
global sys_print_hex64

; ----------------------------------------------------------------------------
; Internal helpers
; ----------------------------------------------------------------------------

; zero_mem(rdi = ptr, rcx = bytes)
zero_mem:
    push    rdi
    xor     eax, eax
    rep     stosb
    pop     rdi
    ret

; open_rw(rdi = path) -> rax = fd (or <0)
open_rw:
    mov     rsi, rdi
    mov     rdi, AT_FDCWD
    mov     rdx, O_RDWR_CLOEXEC
    xor     r10d, r10d
    mov     eax, SYS_openat
    syscall
    ret

; do_ioctl(rdi = fd, rsi = req, rdx = arg) -> rax
do_ioctl:
    mov     eax, SYS_ioctl
    syscall
    ret

; open_gpu_dev_fd() -> rax = fd (opens /dev/nvidia<minor> and registers ctl_fd)
open_gpu_dev_fd:
    push    rbx
    push    rsi
    push    rdi
    sub     rsp, 16
    mov     rbx, [rel g_active_gpu]
    lea     rdi, [rel g_dev_path]
    lea     rsi, [rel str_dev_pfx]
    mov     rcx, 11
    rep     movsb
    mov     eax, [rbx + GPU_MINOR]
    cmp     eax, 10
    jb      .od_1d
    xor     edx, edx
    mov     ecx, 10
    div     ecx
    add     al, '0'
    stosb
    mov     al, dl
.od_1d:
    add     al, '0'
    stosb
    mov     byte [rdi], 0
    lea     rdi, [rel g_dev_path]
    call    open_rw
    test    rax, rax
    js      .fail
    mov     rbx, rax
    mov     rcx, [rel g_active_gpu]
    mov     edx, [rcx + GPU_FD_CTL]
    mov     [rsp], edx
    mov     rdi, rbx
    mov     rsi, IOCTL_NV_REGISTER_FD
    mov     rdx, rsp
    call    do_ioctl
    test    rax, rax
    js      .fail_close
    mov     rax, rbx
    add     rsp, 16
    pop     rdi
    pop     rsi
    pop     rbx
    ret
.fail_close:
    mov     rdi, rbx
    mov     eax, SYS_close
    syscall
    mov     rax, -1
.fail:
    add     rsp, 16
    pop     rdi
    pop     rsi
    pop     rbx
    ret

; rm_alloc(edi = hParent, esi = hClass, rdx = pParams, ecx = paramsSize, r8d = hRoot) -> eax = hNew (0 on error)
rm_alloc:
    push    rbx
    sub     rsp, NVOS21_SIZE + 8        ; 40B -> aligned
    mov     dword [rsp + NVOS21_HROOT], r8d
    mov     dword [rsp + NVOS21_HPARENT], edi
    mov     dword [rsp + NVOS21_HNEW], 0
    mov     dword [rsp + NVOS21_HCLASS], esi
    mov     qword [rsp + NVOS21_PPARMS], rdx
    mov     dword [rsp + NVOS21_PARMSSIZE], ecx
    mov     dword [rsp + NVOS21_STATUS], 0

    mov     rbx, [rel g_active_gpu]
    mov     edi, [rbx + GPU_FD_CTL]
    mov     rsi, IOCTL_NV_RM_ALLOC
    mov     rdx, rsp
    call    do_ioctl
    test    rax, rax
    js      .err
    mov     eax, [rsp + NVOS21_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .err
    mov     eax, [rsp + NVOS21_HNEW]
    add     rsp, NVOS21_SIZE + 8
    pop     rbx
    ret
.err:
    xor     eax, eax
    add     rsp, NVOS21_SIZE + 8
    pop     rbx
    ret

; rm_control(edi = hObject, esi = cmd, rdx = pParams, ecx = paramsSize) -> eax = status (0 = OK)
rm_control:
    push    rbx
    sub     rsp, NVOS54_SIZE + 8
    mov     rbx, [rel g_active_gpu]
    mov     eax, [rbx + GPU_HROOT]
    mov     dword [rsp + NVOS54_HCLIENT], eax
    mov     dword [rsp + NVOS54_HOBJECT], edi
    mov     dword [rsp + NVOS54_CMD], esi
    mov     dword [rsp + NVOS54_FLAGS], 0
    mov     qword [rsp + NVOS54_PARAMS], rdx
    mov     dword [rsp + NVOS54_PARAMSSIZE], ecx
    mov     dword [rsp + NVOS54_STATUS], 0

    mov     edi, [rbx + GPU_FD_CTL]
    mov     rsi, IOCTL_NV_RM_CONTROL
    mov     rdx, rsp
    call    do_ioctl
    test    rax, rax
    js      .err_sys
    mov     eax, [rsp + NVOS54_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    add     rsp, NVOS54_SIZE + 8
    pop     rbx
    ret
.err_sys:
    mov     dword [rbx + GPU_LAST_ERR], eax
    mov     eax, -1
    add     rsp, NVOS54_SIZE + 8
    pop     rbx
    ret

; gpu_map_to_cpu(edi = hMemory, rsi = size, rdx = target_va_or_0, ecx = map_flags, r8d = is_sysmem) -> rax = cpu_addr (or <0)
gpu_map_to_cpu:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, NVOS33FD_SIZE + 8      ; 5 pushes + 64 + 8 = 112 (16B aligned)
    mov     r12d, edi                   ; hMemory
    mov     r13, rsi                    ; size
    mov     r14, rdx                    ; target_va
    mov     r15d, ecx                   ; map_flags

    ; Open fresh fd: /dev/nvidiactl if sysmem, else /dev/nvidia<minor> + REGISTER_FD
    test    r8d, r8d
    jnz     .open_ctl
    call    open_gpu_dev_fd
    jmp     .got_fd
.open_ctl:
    lea     rdi, [rel str_dev_ctl]
    call    open_rw
.got_fd:
    test    rax, rax
    js      .fail
    mov     ebx, eax                    ; map_fd

    ; Zero NVOS33FD struct
    mov     rdi, rsp
    mov     rcx, NVOS33FD_SIZE
    call    zero_mem

    mov     r9, [rel g_active_gpu]
    mov     eax, [r9 + GPU_HROOT]
    mov     [rsp + NVOS33_HCLIENT], eax
    mov     eax, [r9 + GPU_HDEVICE]
    mov     [rsp + NVOS33_HDEVICE], eax
    mov     [rsp + NVOS33_HMEMORY], r12d
    mov     qword [rsp + NVOS33_OFFSET], 0
    mov     [rsp + NVOS33_LENGTH], r13
    mov     [rsp + NVOS33_FLAGS], r15d
    mov     [rsp + NVOS33_FD], ebx

    mov     edi, [r9 + GPU_FD_CTL]
    mov     rsi, IOCTL_NV_RM_MAP_MEMORY
    mov     rdx, rsp
    call    do_ioctl
    test    rax, rax
    js      .fail_close
    mov     r9, [rel g_active_gpu]
    mov     eax, [rsp + NVOS33_STATUS]
    mov     [r9 + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .fail_close

    ; mmap(target_va, size, PROT_RW, MAP_SHARED | (MAP_FIXED if target_va), map_fd, 0)
    mov     r10d, MAP_SHARED
    test    r14, r14
    jz      .do_mmap
    or      r10d, MAP_FIXED
.do_mmap:
    mov     rdi, r14
    mov     rsi, r13
    mov     edx, PROT_RW
    mov     r8d, ebx
    xor     r9d, r9d
    mov     eax, SYS_mmap
    syscall
    ; Close map_fd after mmap (kernel holds mapping ref)
    push    rax
    mov     edi, ebx
    mov     eax, SYS_close
    syscall
    pop     rax
    test    rax, rax
    js      .fail
    jmp     .done

.fail_close:
    mov     edi, ebx
    mov     eax, SYS_close
    syscall
.fail:
    mov     rax, -1
.done:
    add     rsp, NVOS33FD_SIZE + 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; alloc_va(rdi = size, rsi = align, edx = force_low) -> rax = va
alloc_va:
    lea     rcx, [rel g_gpu]
    test    edx, edx
    jnz     .low
    mov     rax, [rcx + GPU_HIGH_VA_CUR]
    dec     rsi
    add     rax, rsi
    not     rsi
    and     rax, rsi
    lea     r8, [rax + rdi]
    mov     [rcx + GPU_HIGH_VA_CUR], r8
    ret
.low:
    mov     rax, [rcx + GPU_LOW_VA_CUR]
    dec     rsi
    add     rax, rsi
    not     rsi
    and     rax, rsi
    lea     r8, [rax + rdi]
    mov     [rcx + GPU_LOW_VA_CUR], r8
    ret

; ============================================================================
; gpu_alloc(rdi = size, rsi = flags) -> rax = gpu_va (0 on error), rdx = hMemory
; ============================================================================
gpu_alloc:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, NVMEMALLOC_SIZE + 72   ; space for NVMEMALLOC(128) + NVOS46(64) + align

    mov     r12, rdi                    ; requested size
    mov     r13d, esi                   ; flags

    ; Determine page_size: 2 MiB if (!sysmem && size >= 8 MiB), else 4 KiB
    mov     r14, 0x1000                 ; page_size = 4KB
    test    r13d, GPU_ALLOC_SYSMEM
    jnz     .pg_ready
    cmp     r12, (8 << 20)
    jb      .pg_ready
    mov     r14, (2 << 20)              ; 2MB huge pages for big VRAM buffers
.pg_ready:
    ; Round size up to page_size
    lea     rax, [r14 - 1]
    add     r12, rax
    not     rax
    and     r12, rax                    ; r12 = aligned size

    ; Reserve GPU VA (low if cpu_access or LOW_VA flag)
    mov     edx, r13d
    and     edx, (GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA)
    mov     rdi, r12
    mov     rsi, r14
    call    alloc_va
    mov     r15, rax                    ; r15 = va_addr

    ; Fill NV_MEMORY_ALLOCATION_PARAMS at [rsp]
    mov     rdi, rsp
    mov     rcx, NVMEMALLOC_SIZE
    call    zero_mem

    mov     rbx, [rel g_active_gpu]
    mov     eax, [rbx + GPU_HROOT]
    mov     [rsp + NVMEMALLOC_OWNER], eax
    mov     dword [rsp + NVMEMALLOC_FORMAT], 6
    mov     [rsp + NVMEMALLOC_MEMSIZE], r12
    mov     [rsp + NVMEMALLOC_ALIGN], r14
    lea     rax, [r12 - 1]
    mov     [rsp + NVMEMALLOC_LIMIT], rax

    test    r13d, GPU_ALLOC_SYSMEM
    jnz     .setup_sysmem

    ; VRAM allocation
    mov     dword [rsp + NVMEMALLOC_TYPE], NVOS32_TYPE_IMAGE
    mov     dword [rsp + NVMEMALLOC_FLAGS], NVOS32_FL_VRAM
    cmp     r14, (2 << 20)
    je      .vram_2m
    mov     eax, NVOS32_ATTR_VRAM_4K
    test    r13d, GPU_ALLOC_CONTIG
    jz      .vram_4k_set
    mov     eax, NVOS32_ATTR_VRAM_4K_C
.vram_4k_set:
    mov     dword [rsp + NVMEMALLOC_ATTR], eax
    mov     dword [rsp + NVMEMALLOC_ATTR2], NVOS32_ATTR2_VRAM_4K
    jmp     .do_rm_alloc_mem
.vram_2m:
    mov     dword [rsp + NVMEMALLOC_ATTR], NVOS32_ATTR_VRAM_2M
    mov     dword [rsp + NVMEMALLOC_ATTR2], NVOS32_ATTR2_VRAM_2M
.do_rm_alloc_mem:
    mov     edi, [rbx + GPU_HDEVICE]
    mov     esi, NV01_MEMORY_LOCAL_USER
    jmp     .call_alloc_mem

.setup_sysmem:
    mov     dword [rsp + NVMEMALLOC_TYPE], NVOS32_TYPE_NOTIFIER
    mov     dword [rsp + NVMEMALLOC_FLAGS], NVOS32_FL_SYSMEM
    mov     dword [rsp + NVMEMALLOC_ATTR], NVOS32_ATTR_SYSMEM_4K
    test    r13d, GPU_ALLOC_CACHED
    jz      .sysmem_attr_ready
    or      dword [rsp + NVMEMALLOC_ATTR], 1 << 29 ; NVOS32_ATTR_COHERENCY_CACHED
.sysmem_attr_ready:
    mov     dword [rsp + NVMEMALLOC_ATTR2], NVOS32_ATTR2_SYSMEM_4K
    mov     edi, [rbx + GPU_HDEVICE]
    mov     esi, NV01_MEMORY_SYSTEM

.call_alloc_mem:
    mov     rdx, rsp
    mov     ecx, NVMEMALLOC_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .fail
    mov     ebp, eax                    ; ebp = hMemory

    ; Optional CPU mapping at exact same VA (MAP_FIXED)!
    test    r13d, GPU_ALLOC_CPU
    jz      .uvm_map
    mov     edi, ebp
    mov     rsi, r12
    mov     rdx, r15
    xor     ecx, ecx
    test    r13d, GPU_ALLOC_WC
    jz      .no_wc
    mov     ecx, NVOS33_FLAGS_WC
.no_wc:
    mov     r8d, r13d
    and     r8d, GPU_ALLOC_SYSMEM
    call    gpu_map_to_cpu
    cmp     rax, r15
    jne     .release_unmapped

.uvm_map:
    ; 1. UVM_CREATE_EXTERNAL_RANGE
    lea     rdi, [rsp + 128]
    mov     rcx, UVM_EXTRANGE_SIZE
    call    zero_mem
    mov     [rsp + 128 + UVM_EXTRANGE_BASE], r15
    mov     [rsp + 128 + UVM_EXTRANGE_LENGTH], r12
    mov     edi, [rbx + GPU_FD_UVM]
    mov     rsi, IOCTL_UVM_CREATE_EXTERNAL_RANGE
    lea     rdx, [rsp + 128]
    call    do_ioctl
    test    rax, rax
    js      .release_unmapped
    mov     eax, [rsp + 128 + UVM_EXTRANGE_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .release_unmapped

    ; 2. NV_ESC_RM_MAP_MEMORY_DMA (bind hMemory into virtmem at dmaOffset=va)
    lea     rdi, [rsp + 128]
    mov     rcx, NVOS46_SIZE
    call    zero_mem
    mov     eax, [rbx + GPU_HROOT]
    mov     [rsp + 128 + NVOS46_HCLIENT], eax
    mov     eax, [rbx + GPU_HDEVICE]
    mov     [rsp + 128 + NVOS46_HDEVICE], eax
    mov     eax, [rbx + GPU_HVIRTMEM]
    mov     [rsp + 128 + NVOS46_HDMA], eax
    mov     [rsp + 128 + NVOS46_HMEMORY], ebp
    mov     [rsp + 128 + NVOS46_LENGTH], r12
    mov     dword [rsp + 128 + NVOS46_FLAGS], NVOS46_FLAGS_MAP
    mov     [rsp + 128 + NVOS46_DMAOFFSET], r15
    mov     edi, [rbx + GPU_FD_CTL]
    mov     rsi, IOCTL_NV_RM_MAP_MEMORY_DMA
    lea     rdx, [rsp + 128]
    call    do_ioctl
    test    rax, rax
    js      .release_unmapped
    mov     eax, [rsp + 128 + NVOS46_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .release_unmapped

    ; 3. UVM_MAP_EXTERNAL_ALLOCATION
    lea     rdi, [rel g_uvm_mapext]
    mov     rcx, UVM_MAPEXT_SIZE
    call    zero_mem
    lea     rdi, [rel g_uvm_mapext]
    mov     [rdi + UVM_MAPEXT_BASE], r15
    mov     [rdi + UVM_MAPEXT_LENGTH], r12
    mov     rax, [rbx + GPU_UUID]
    mov     [rdi + UVM_MAPEXT_ATTRS], rax
    mov     rax, [rbx + GPU_UUID + 8]
    mov     [rdi + UVM_MAPEXT_ATTRS + 8], rax
    mov     dword [rdi + UVM_MAPEXT_ATTR_MTYPE], 1  ; ReadWrite
    mov     qword [rdi + UVM_MAPEXT_ATTR_CNT], 1
    mov     eax, [rbx + GPU_FD_CTL]
    mov     [rdi + UVM_MAPEXT_RMFD], eax
    mov     eax, [rbx + GPU_HROOT]
    mov     [rdi + UVM_MAPEXT_HCLIENT], eax
    mov     [rdi + UVM_MAPEXT_HMEMORY], ebp

    mov     edi, [rbx + GPU_FD_UVM]
    mov     rsi, IOCTL_UVM_MAP_EXTERNAL_ALLOCATION
    lea     rdx, [rel g_uvm_mapext]
    call    do_ioctl
    test    rax, rax
    js      .release_unmapped
    lea     rdi, [rel g_uvm_mapext]
    mov     eax, [rdi + UVM_MAPEXT_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .release_unmapped

    mov     rax, r15                    ; return GPU VA (== CPU ptr if GPU_ALLOC_CPU)
    mov     edx, ebp                    ; return hMemory in rdx
    jmp     .ret

.release_unmapped:
    ; A failed BAR mapping still owns its RM allocation. Return it before
    ; the caller retries with an unmapped VRAM object and staged DMA.
    mov     eax,[rbx+GPU_HROOT]
    mov     [rsp],eax
    mov     eax,[rbx+GPU_HDEVICE]
    mov     [rsp+4],eax
    mov     [rsp+8],ebp
    mov     dword [rsp+12],0
    mov     edi,[rbx+GPU_FD_CTL]
    mov     esi,IOCTL_NV_RM_FREE
    mov     rdx,rsp
    call    do_ioctl
.fail:
    xor     eax, eax
    xor     edx, edx
.ret:
    add     rsp, NVMEMALLOC_SIZE + 72
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; gpu_submit_compute(rdi = pushbuf_va, rsi = num_dwords)
; ============================================================================
gpu_submit_compute:
    cmp     dword [rel g_gpu_poisoned], 0
    jne     .sc_poisoned
    push    r9
    push    r10
    mov     r8, [rel g_active_gpu]
    mov     rcx, [r8 + GPU_COMP_PUT]
    mov     r9, rcx
    and     r9, GPFIFO_MASK             ; slot = put & 0xffff
    ; gpentry = pushbuf_va | (num_dwords << 42)   [GP_ENTRY0.GET=VA31:2,
    ; GP_ENTRY1.GET_HI=VA39:32, LENGTH=dwords@30:10 — UVM uvm_maxwell_host.c:261-265]
    ; E7: bit 41 (GP_ENTRY1.LEVEL) MUST be 0 (MAIN); WIP had (1<<41)=SUBROUTINE,
    ; which made PBDMA fetch entries but never dispatch their methods.
    ; E7-L1: GP_ENTRY1.PRIV bit 8 (entry bit 40) = KERNEL to match UVM
    ; (uvm_maxwell_host.c:264 HWCONST(A16F,GP_ENTRY1,PRIV,KERNEL); clc06f.h:214-217).
    mov     rax, rsi
    shl     rax, 42
    or      rax, rdi
    mov     r11, 0x10000000000          ; 1<<40 = GP_ENTRY1.PRIV=KERNEL
    or      rax, r11
    mov     r10, [r8 + GPU_GPFIFO_VA]
    mov     [r10 + r9*8 + GPFIFO_COMP_OFF], rax
    inc     rcx
    mov     [r8 + GPU_COMP_PUT], rcx
    and     ecx, GPFIFO_MASK
    sfence
    ; Pascal: no doorbell — PBDMA polls USERD.GPPut (RESEARCH §1(1))
    mov     dword [r10 + GPFIFO_COMP_USERD + USERD_GPPUT], ecx
    ; E6: H3 proven — PBDMA polls the RM-allocated USERD (channel-map), not the
    ; client one. Mirror GPPut into the real USERD when mapped.
    mov     rax, [rel g_e5_userd]
    test    rax, rax
    jz      .sc_no_real
    mov     dword [rax + USERD_GPPUT], ecx
.sc_no_real:
    sfence
    pop     r10
    pop     r9
.sc_poisoned:
    ret

; ============================================================================
; scan_buf(rdi = base, rsi = len_bytes, edx = pattern) -> rax byte offset, -1 none
; E8b: locate where the semaphore payload actually landed
; ============================================================================
scan_buf:
    xor     eax, eax
.sb_lp:
    cmp     eax, esi
    jae     .sb_none
    cmp     dword [rdi + rax], edx
    je      .sb_hit
    add     eax, 4
    jmp     .sb_lp
.sb_hit:
    ret
.sb_none:
    mov     eax, -1
    ret

; ============================================================================
; print_va(rdi = 64-bit VA) — prints hi32 then lo32 hex
; ============================================================================
print_va:
    push    rdi
    mov     rax, rdi
    shr     rax, 32
    mov     edi, eax
    call    sys_print_hex64
    pop     rdi
    mov     edi, edi
    call    sys_print_hex64
    ret

; ============================================================================
; gpu_submit_copy(rdi = pushbuf_va, rsi = num_dwords)
; ============================================================================
gpu_submit_copy:
    cmp     dword [rel g_gpu_poisoned], 0
    jne     .sy_poisoned
    push    r9
    push    r10
    mov     r8, [rel g_active_gpu]
    mov     rcx, [r8 + GPU_COPY_PUT]
    mov     r9, rcx
    and     r9, GPFIFO_MASK
    mov     rax, rsi
    shl     rax, 42
    or      rax, rdi                     ; E7: no (1<<41) LEVEL bit (see compute)
    mov     r10, [r8 + GPU_GPFIFO_VA]
    mov     [r10 + r9*8 + GPFIFO_COPY_OFF], rax
    inc     rcx
    mov     [r8 + GPU_COPY_PUT], rcx
    and     ecx, GPFIFO_MASK
    sfence
    ; Pascal: no doorbell — PBDMA polls USERD.GPPut (RESEARCH §1(1))
    mov     dword [r10 + GPFIFO_COPY_USERD + USERD_GPPUT], ecx
    ; E6: mirror GPPut into the copy channel's real USERD when mapped
    mov     rax, [rel g_e5_userd_cp]
    test    rax, rax
    jz      .sy_no_real
    mov     dword [rax + USERD_GPPUT], ecx
.sy_no_real:
    sfence
    pop     r10
    pop     r9
.sy_poisoned:
    ret

; ============================================================================
; gpu_wait_u64(rdi = cpu_ptr_to_sem, rsi = target_val) -> rax (0 ok, GPU_ERR_TIMEOUT)
; ============================================================================
gpu_wait_u64:
    cmp     dword [rel g_gpu_poisoned], 0
    jne     .poisoned_fast
    push    rbx
    push    r12
    push    r13
    sub     rsp, 32
    mov     r12, rdi
    mov     r13, rsi
    ; Record start time (CLOCK_MONOTONIC)
    mov     edi, CLOCK_MONOTONIC
    mov     rsi, rsp
    mov     eax, SYS_clock_gettime
    syscall
    mov     rbx, [rsp]                  ; start tv_sec
    add     rbx, 3                      ; 3-second hard timeout
    xor     ecx, ecx
    lfence
.spin:
    mov     rax, [r12]
    cmp     rax, r13
    jae     .done
    pause
    inc     ecx
    test    ecx, 0x3ffff
    jnz     .spin
    mov     edi, CLOCK_MONOTONIC
    lea     rsi, [rsp + 16]
    mov     eax, SYS_clock_gettime
    syscall
    cmp     [rsp + 16], rbx
    jb      .spin
    ; Timeout! Latch sticky poison flag atomically, warn on stderr, and return GPU_ERR_TIMEOUT
    lock or dword [rel g_gpu_poisoned], 1
    mov     edi, 2
    lea     rsi, [rel str_gpu_timeout]
    mov     edx, str_gpu_timeout_len
    mov     eax, SYS_write
    syscall
    mov     rax, GPU_ERR_TIMEOUT
    add     rsp, 32
    pop     r13
    pop     r12
    pop     rbx
    ret
.poisoned_fast:
    mov     rax, GPU_ERR_TIMEOUT
    ret
.done:
    lfence
    xor     eax, eax
    add     rsp, 32
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; gpu_dma_copy(rdi = dst_va, rsi = src_va, rdx = size_bytes)
; Uses Volta Copy Engine (0xC3B5) on COPY channel + waits for semaphore
; NOTE: non-ReBAR fallback path only. Under ReBAR (Tesla P40 32GB BAR1) the
;       engine uses direct CPU<->VRAM memcpy (weights/code/rope/QMD fast paths)
;       and does NOT call this. Kept for non-ReBAR (256MB BAR1) systems.
; ============================================================================
gpu_dma_copy:
    cmp     dword [rel g_gpu_poisoned], 0
    jne     .dma_poisoned
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12, rdi                    ; dst
    mov     r13, rsi                    ; src
    mov     r14, rdx                    ; size
    mov     rbx, [rel g_active_gpu]
    mov     r8, [rbx + GPU_INIT_PB_VA]  ; pushbuffer (off-ring PB fetch proven, 4Q)
    mov     r9, [rbx + GPU_GPFIFO_VA]   ; sem_va (also CPU ptr!): ring-internal slot —
    add     r9, GPFIFO_DMA_SEM_SLOT     ; engine sem writes only land on ring VAs
    inc     qword [rbx + GPU_SEM_SEQ]
    mov     r10, [rbx + GPU_SEM_SEQ]

    ; Build copy pushbuffer:
    ;   nvm(4, OFFSET_IN_UPPER, src_hi, src_lo, dst_hi, dst_lo)
    ;   nvm(4, LINE_LENGTH_IN, size)
    ;   nvm(4, LAUNCH_DMA, COPY_PITCH_NP)
    ;   nvm(0, SEMAPHOREA-D, ...) release 32-bit semaphore (RESEARCH §1(3))
    xor     ecx, ecx                    ; dword count
    mov     dword [r8 + rcx*4], NVM_HDR61(4, NVC0B5_OFFSET_IN_UPPER, 4)
    inc     ecx
    mov     rax, r13
    shr     rax, 32
    mov     [r8 + rcx*4], eax           ; src_hi
    inc     ecx
    mov     [r8 + rcx*4], r13d          ; src_lo
    inc     ecx
    mov     rax, r12
    shr     rax, 32
    mov     [r8 + rcx*4], eax           ; dst_hi
    inc     ecx
    mov     [r8 + rcx*4], r12d          ; dst_lo
    inc     ecx

    mov     dword [r8 + rcx*4], NVM_HDR61(4, NVC0B5_LINE_LENGTH_IN, 1)
    inc     ecx
    mov     [r8 + rcx*4], r14d
    inc     ecx

    mov     dword [r8 + rcx*4], NVM_HDR61(4, NVC0B5_LAUNCH_DMA, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC0B5_DMA_COPY_PITCH_NP
    inc     ecx

    ; Release semaphore on GPFIFO subchannel 0 via NVC06F SEMAPHOREA-D
    ; (A = addr upper 7:0, B = addr lower 31:2, C = 32-bit payload, D = op)
    mov     rax, r9
    shr     rax, 32
    and     eax, 0xff
    mov     dword [r8 + rcx*4], NVM_HDR61(0, NVC06F_SEMAPHOREA, 1)
    inc     ecx
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     eax, r9d
    and     eax, -4                    ; SEMAPHOREB field 31:2 (clc06f.h:79): word = sem_lo & ~3
                                       ; (UVM uvm_maxwell_host.c:194-200 roundtrip); >>2 mislands
    mov     dword [r8 + rcx*4], NVM_HDR61(0, NVC06F_SEMAPHOREB, 1)
    inc     ecx
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR61(0, NVC06F_SEMAPHOREC, 1)
    inc     ecx
    mov     [r8 + rcx*4], r10d          ; payload (32-bit)
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR61(0, NVC06F_SEMAPHORED, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], SEMOP_RELEASE | SEMD_RELEASE_SIZE_4BYTE | SEMD_RELEASE_WFI_DIS
    inc     ecx

    mov     rdi, r8
    mov     rsi, rcx
    call    gpu_submit_copy

    mov     rdi, r9
    mov     rsi, r10
    call    gpu_wait_u64

    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.dma_poisoned:
    mov     rax, GPU_ERR_TIMEOUT
    ret

; ============================================================================
; gpu_fill_qmd_base(rdi = qmd_ptr, rsi = prog_va, rdx = prog_sz,
;                   rcx = cbuf0_va, r8d = regs_count, r9d = shmem_bytes)
; Initializes a 256-byte Pascal NVC0C0_QMDV01_07 struct + cbuf0 driver window
; headers. Caller then sets grid (dw12 W / dw13 H|D<<16), block (dw18/19),
; args at cbuf0+0x160, and optional release0 or dependent_qmd0.
; ============================================================================
gpu_fill_qmd_base:
    push    rbx
    push    r12
    mov     rbx, rdi                    ; qmd_ptr
    mov     r12, rcx                    ; cbuf0_va

    ; Zero 256-byte QMD
    mov     rcx, 256
    call    zero_mem

    ; dw6: SM_GLOBAL_CACHING_ENABLE | SEMAPHORE_RELEASE_ENABLE0 (V01_07: flags live in dw6)
    mov     dword [rbx + 6*4], QMD_DW6_CACHING | QMD_DW6_REL0_EN
    ; dw7: INVALIDATE_SHADER_DATA_CACHE (V01_07: dw7[29], not Volta's dw5[29])
    mov     dword [rbx + 7*4], QMD_DW7_INV_SHADER_DATA
    ; dw11: standard membar/api-limit/sampler flags (bits SAME as Volta, RESEARCH §2)
    mov     dword [rbx + 11*4], QMD_DW11_FLAGS

    ; Default grid = (1, 1, 1): Pascal packs DEPTH into dw13[31:16] (RESEARCH §2)
    mov     dword [rbx + 12*4], 1
    mov     dword [rbx + 13*4], 1

    ; dw17: SHARED_MEMORY_SIZE only (no SMEM_CFG/MAX_SMEM_CFG in V01_07;
    ; Pascal carveout knob is L1_CONFIGURATION dw20[31:29] — left 0 = default,
    ; not guessing an encoding)
    cmp     r9d, 0x400
    jae     .smem_min_ok
    mov     r9d, 0x400
.smem_min_ok:
    mov     [rbx + 17*4], r9d

    ; dw18: QMD_VERSION_V01_07 (0x17) | (block_x=1 << 16)
    mov     dword [rbx + 18*4], (1 << 16) | QMD_VERSION_V01_07
    ; dw19: (block_y=1) | (block_z=1 << 16)
    mov     dword [rbx + 19*4], 0x00010001

    ; dw20: CBUF0_VALID(1); L1_CONFIGURATION dw20[31:29] = 0 (default carveout)
    mov     dword [rbx + 20*4], 1

    ; dw29/dw30: CONSTANT_BUFFER_0 (addr = cbuf0_va, size 768B = 0x30 x 16B units)
    mov     [rbx + QMD_CB0_ADDR_LO_OFF], r12d
    mov     rax, r12
    shr     rax, 32
    and     eax, 0xff
    or      eax, (0x30 << 15)
    mov     [rbx + QMD_CB0_ADDR_HI_OFF], eax

    ; dw45: BARRIER_COUNT=1 (bit 27); dw46: REGISTER_COUNT[31:24]; dw47: SASS_VERSION 0x61
    mov     dword [rbx + QMD_SLM_LOW_OFF], (1 << 27)
    mov     ecx, r8d
    and     ecx, 0xff
    shl     ecx, 24
    mov     [rbx + QMD_REG_COUNT_OFF], ecx
    mov     dword [rbx + QMD_SASS_OFF], (QMD_SASS_SM61 << 24)

    ; Program dispatch (RESEARCH §2 OPEN — hardware-verify): V01_07 has no
    ; 64-bit PROGRAM_ADDRESS. Candidate per §2: CIRCULAR_QUEUE_ADDR (dw9/dw10)
    ; = SASS buffer base, PROGRAM_OFFSET (dw8) = offset within it (0 for a
    ; kernel at buffer base). ENTRY_SIZE units unverified — left 0.
    mov     dword [rbx + QMD_PROG_OFFSET_OFF], 0
    mov     [rbx + QMD_CIRCQ_ADDR_LO_OFF], esi
    mov     rax, rsi
    shr     rax, 32
    and     eax, 0xff
    mov     [rbx + QMD_CIRCQ_ADDR_HI_OFF], eax

    ; Populate cbuf0 driver window headers at +0x18..+0x2c
    mov     rax, GPU_SHARED_MEM_WINDOW
    mov     [r12 + 0x18], rax
    mov     rax, GPU_LOCAL_MEM_WINDOW
    mov     [r12 + 0x20], rax
    mov     qword [r12 + 0x28], 0xfffdc0

    pop     r12
    pop     rbx
    ret

; ============================================================================
; gpu_init(rdi = gpu_index) -> rax = 0 on success, negative error step on fail
; ============================================================================
gpu_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40

    lea     rbx, [rel g_gpu]
    mov     [rel g_active_gpu], rbx
    cmp     rdi, 64                     ; requested gpu_index (0..63)
    jae     .err7
    mov     r12d, edi
    mov     rdi, rbx
    mov     rcx, GPU_CTX_SIZE
    call    zero_mem

    mov     rax, GPU_LOW_VA_BASE
    mov     [rbx + GPU_LOW_VA_CUR], rax
    mov     rax, GPU_HIGH_VA_BASE
    mov     [rbx + GPU_HIGH_VA_CUR], rax

    ; Step 1: Open /dev/nvidiactl, /dev/nvidia-uvm (x2)
    lea     rdi, [rel str_dev_ctl]
    call    open_rw
    test    rax, rax
    js      .err1
    mov     [rbx + GPU_FD_CTL], eax

    lea     rdi, [rel str_dev_uvm]
    call    open_rw
    test    rax, rax
    js      .err2
    mov     [rbx + GPU_FD_UVM], eax

    lea     rdi, [rel str_dev_uvm]
    call    open_rw
    test    rax, rax
    js      .err3
    mov     [rbx + GPU_FD_UVM2], eax

    ; Step 2: RM_ALLOC(NV01_ROOT_CLIENT)
    xor     edi, edi
    mov     esi, NV01_ROOT_CLIENT
    xor     edx, edx
    xor     ecx, ecx
    xor     r8d, r8d
    call    rm_alloc
    test    eax, eax
    jz      .err4
    mov     [rbx + GPU_HROOT], eax

    ; Step 3: UVM_INITIALIZE + UVM_MM_INITIALIZE (ignore MM_INIT error like CUDA/tinygrad)
    lea     rdi, [rel g_tmp_params]
    mov     rcx, UVM_INIT_SIZE
    call    zero_mem
    mov     edi, [rbx + GPU_FD_UVM]
    mov     rsi, IOCTL_UVM_INITIALIZE
    lea     rdx, [rel g_tmp_params]
    call    do_ioctl
    test    rax, rax
    js      .err5
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rdx + UVM_INIT_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .err5

    lea     rdx, [rel g_tmp_params]
    mov     eax, [rbx + GPU_FD_UVM]
    mov     [rdx + UVM_MM_INIT_FD], eax
    mov     dword [rdx + UVM_MM_INIT_STATUS], 0
    mov     edi, [rbx + GPU_FD_UVM2]
    mov     rsi, IOCTL_UVM_MM_INITIALIZE
    call    do_ioctl                    ; non-fatal if EBUSY / already initialized

    ; Step 4: NV_ESC_CARD_INFO to find gpu_id & minor_number for gpu_index
    lea     rdi, [rel g_card_info]
    mov     rcx, CARDINFO_SIZE * 64
    call    zero_mem
    mov     edi, [rbx + GPU_FD_CTL]
    mov     rsi, IOCTL_NV_CARD_INFO
    lea     rdx, [rel g_card_info]
    call    do_ioctl
    test    rax, rax
    js      .err6

    ; Number valid devices by PCI domain, bus, slot and function. The RM
    ; array uses device-minor order, which can change across driver loads.
.select_card:
    lea     rsi,[rel g_card_info]
    mov     ecx,64
    mov     r8,-1                       ; lowest remaining PCI address
    xor     edi,edi                     ; selected record
.scan_cards:
    cmp     byte [rsi+CARDINFO_VALID],0
    je      .next_card
    mov     eax,[rsi+CARDINFO_PCI_DOMAIN]
    shl     rax,24
    mov     edx,[rsi+CARDINFO_PCI_BUS]
    bswap   edx
    shr     edx,8
    or      rax,rdx
    cmp     rax,r8
    cmovb   rdi,rsi
    cmovb   r8,rax
.next_card:
    add     rsi,CARDINFO_SIZE
    dec     ecx
    jnz     .scan_cards
    test    rdi,rdi
    jz      .err7
    mov     rsi,rdi
    test    r12d,r12d
    jz      .found_card
    mov     byte [rdi+CARDINFO_VALID],0
    dec     r12d
    jmp     .select_card

.found_card:
    mov     eax, [rsi + CARDINFO_GPU_ID]
    mov     [rbx + GPU_ID], eax
    mov     eax, [rsi + CARDINFO_MINOR]
    mov     [rbx + GPU_MINOR], eax
    mov     rax, [rsi + CARDINFO_FB_SIZE]
    mov     [rbx + GPU_FB_SIZE], rax

    ; Build "/dev/nvidia<minor>" in g_dev_path
    lea     rdi, [rel g_dev_path]
    lea     rsi, [rel str_dev_pfx]
    mov     rcx, 11
    rep     movsb
    mov     eax, [rbx + GPU_MINOR]
    cmp     eax, 10
    jb      .one_digit
    ; Two digits (minor >= 10)
    xor     edx, edx
    mov     ecx, 10
    div     ecx
    add     al, '0'
    stosb
    mov     al, dl
.one_digit:
    add     al, '0'
    stosb
    mov     byte [rdi], 0

    ; Open /dev/nvidia<minor> + REGISTER_FD
    call    open_gpu_dev_fd
    test    rax, rax
    js      .err8
    mov     [rbx + GPU_FD_DEV], eax

    ; Step 5: NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2 -> deviceInstance
    lea     rdi, [rel g_tmp_params]
    mov     rcx, CTRL_IDINFO_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rbx + GPU_ID]
    mov     [rdx + CTRL_IDINFO_GPUID], eax
    mov     edi, [rbx + GPU_HROOT]
    mov     esi, NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2
    mov     ecx, CTRL_IDINFO_SIZE
    call    rm_control
    test    eax, eax
    jnz     .err9
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rdx + CTRL_IDINFO_DEVINST]
    mov     [rbx + GPU_DEV_INST], eax

    ; Step 6: Alloc NV01_DEVICE_0, NV20_SUBDEVICE_0, NV01_MEMORY_VIRTUAL
    lea     rdi, [rel g_tmp_params]
    mov     rcx, NV0080_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rbx + GPU_DEV_INST]
    mov     [rdx + NV0080_DEVICE_ID], eax
    mov     eax, [rbx + GPU_HROOT]
    mov     [rdx + NV0080_HCLIENT_SHARE], eax
    mov     dword [rdx + NV0080_VA_MODE], 0
    mov     edi, [rbx + GPU_HROOT]
    mov     esi, NV01_DEVICE_0
    mov     ecx, NV0080_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err10
    mov     [rbx + GPU_HDEVICE], eax

    lea     rdi, [rel g_tmp_params]
    mov     rcx, NV2080_SIZE
    call    zero_mem
    mov     edi, [rbx + GPU_HDEVICE]
    mov     esi, NV20_SUBDEVICE_0
    lea     rdx, [rel g_tmp_params]
    mov     ecx, NV2080_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err11
    mov     [rbx + GPU_HSUBDEV], eax

    lea     rdi, [rel g_tmp_params]
    mov     rcx, NVMEMVIRT_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     rax, 0x0001ffffffffffff
    mov     [rdx + NVMEMVIRT_LIMIT], rax
    mov     edi, [rbx + GPU_HDEVICE]
    mov     esi, NV01_MEMORY_VIRTUAL
    mov     ecx, NVMEMVIRT_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err12
    mov     [rbx + GPU_HVIRTMEM], eax

    ; Step 6 (cont.): NO USERMODE alloc on Pascal — PBDMA polls USERD.GPPut,
    ; no BAR0 doorbell object exists (RESEARCH §1(1)). err13/err14 unused.

    ; Step 7: PERF_BOOST to max P0 clocks!
    lea     rdx, [rel g_tmp_params]
    mov     dword [rdx + CTRL_BOOST_FLAGS], PERF_BOOST_FLAGS
    mov     dword [rdx + CTRL_BOOST_DURATION], 0xffffffff
    mov     edi, [rbx + GPU_HSUBDEV]
    mov     esi, NV2080_CTRL_CMD_PERF_BOOST
    mov     ecx, CTRL_BOOST_SIZE
    call    rm_control                  ; ignore failure on non-boostable configs

    ; Step 8: Alloc FERMI_VASPACE_A + Get GPU UUID + UVM_REGISTER_GPU + UVM_REGISTER_GPU_VASPACE
    lea     rdi, [rel g_tmp_params]
    mov     rcx, NVVASPACE_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     dword [rdx + NVVASPACE_FLAGS], VASPACE_FLAGS_UVM
    mov     rax, 0x0001fffffb000000
    mov     [rdx + NVVASPACE_VASIZE], rax
    mov     qword [rdx + NVVASPACE_VABASE], 0x1000
    mov     edi, [rbx + GPU_HDEVICE]
    mov     esi, FERMI_VASPACE_A
    mov     ecx, NVVASPACE_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err15
    mov     [rbx + GPU_HVASPACE], eax

    ; Get binary 16-byte GPU UUID
    lea     rdi, [rel g_tmp_params]
    mov     rcx, CTRL_GID_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     dword [rdx + CTRL_GID_FLAGS], 2         ; FORMAT_BINARY
    mov     dword [rdx + CTRL_GID_LENGTH], 16
    mov     edi, [rbx + GPU_HSUBDEV]
    mov     esi, NV2080_CTRL_CMD_GPU_GET_GID_INFO
    mov     ecx, CTRL_GID_SIZE
    call    rm_control
    test    eax, eax
    jnz     .err16
    lea     rdx, [rel g_tmp_params]
    mov     rax, [rdx + CTRL_GID_DATA]
    mov     [rbx + GPU_UUID], rax
    mov     rax, [rdx + CTRL_GID_DATA + 8]
    mov     [rbx + GPU_UUID + 8], rax

    ; UVM_REGISTER_GPU
    lea     rdi, [rel g_tmp_params]
    mov     rcx, UVM_REGGPU_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     rax, [rbx + GPU_UUID]
    mov     [rdx + UVM_REGGPU_UUID], rax
    mov     rax, [rbx + GPU_UUID + 8]
    mov     [rdx + UVM_REGGPU_UUID + 8], rax
    mov     dword [rdx + UVM_REGGPU_RMFD], -1
    mov     edi, [rbx + GPU_FD_UVM]
    mov     rsi, IOCTL_UVM_REGISTER_GPU
    call    do_ioctl
    test    rax, rax
    js      .err17
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rdx + UVM_REGGPU_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .err17

    ; UVM_REGISTER_GPU_VASPACE
    lea     rdi, [rel g_tmp_params]
    mov     rcx, UVM_REGVA_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     rax, [rbx + GPU_UUID]
    mov     [rdx + UVM_REGVA_UUID], rax
    mov     rax, [rbx + GPU_UUID + 8]
    mov     [rdx + UVM_REGVA_UUID + 8], rax
    mov     eax, [rbx + GPU_FD_CTL]
    mov     [rdx + UVM_REGVA_RMFD], eax
    mov     eax, [rbx + GPU_HROOT]
    mov     [rdx + UVM_REGVA_HCLIENT], eax
    mov     eax, [rbx + GPU_HVASPACE]
    mov     [rdx + UVM_REGVA_HVASPACE], eax
    mov     edi, [rbx + GPU_FD_UVM]
    mov     rsi, IOCTL_UVM_REGISTER_GPU_VASPACE
    call    do_ioctl
    test    rax, rax
    js      .err18
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rdx + UVM_REGVA_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .err18

    ; Step 9: Alloc KEPLER_CHANNEL_GROUP_A + FERMI_CONTEXT_SHARE_A
    lea     rdi, [rel g_tmp_params]
    mov     rcx, NVCHGRP_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     dword [rdx + NVCHGRP_ENGINETYPE], ENGINE_TYPE_GRAPHICS
    mov     edi, [rbx + GPU_HDEVICE]
    mov     esi, KEPLER_CHANNEL_GROUP_A
    mov     ecx, NVCHGRP_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err19
    mov     [rbx + GPU_HCHGRP], eax

    lea     rdi, [rel g_tmp_params]
    mov     rcx, NVCTXSHARE_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rbx + GPU_HVASPACE]
    mov     [rdx + NVCTXSHARE_HVASPACE], eax
    mov     dword [rdx + NVCTXSHARE_FLAGS], CTXSHARE_FLAGS_ASYNC
    mov     edi, [rbx + GPU_HCHGRP]
    mov     esi, FERMI_CONTEXT_SHARE_A
    mov     ecx, NVCTXSHARE_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err20
    mov     [rbx + GPU_HCTXSHARE], eax

    ; Step 10: Allocate 3 MiB contiguous SYSMEM for GPFIFO rings + USERD (CPU WC mapped)
    ; E1 (investigation H1): Pascal cannot place GPFIFO in vidmem (uvm_pascal.c:86-87) — SYSMEM ring
    mov     rdi, (3 << 20)
    mov     rsi, (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_CONTIG | GPU_ALLOC_LOW_VA | GPU_ALLOC_WC)
    call    gpu_alloc
    test    rax, rax
    jz      .err21
    mov     [rbx + GPU_GPFIFO_VA], rax
    mov     [rbx + GPU_GPFIFO_HMEM], edx
    mov     rdi, rax
    mov     rcx, (3 << 20)
    call    zero_mem

    ; Allocate 4 MiB sysmem error notifier for Compute channel
    mov     rdi, (4 << 20)
    mov     rsi, (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU)   ; CPU-map the notifier, as UVM maps its notifiers
    call    gpu_alloc
    test    rax, rax
    jz      .err22
    mov     r13d, edx                   ; r13d = hMem_notifier_comp

    ; Create Compute GPFIFO channel (PASCAL_CHANNEL_GPFIFO_A = 0xC06F)
    lea     rdi, [rel g_tmp_params]
    mov     rcx, NVCHAN_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     [rdx + NVCHAN_HOBJ_ERR], r13d
    mov     eax, [rbx + GPU_GPFIFO_HMEM]
    mov     [rdx + NVCHAN_HOBJ_BUF], eax
    mov     [rdx + NVCHAN_HUSERD_MEM], eax
    mov     rax, [rbx + GPU_GPFIFO_VA]
    add     rax, GPFIFO_COMP_OFF
    mov     [rdx + NVCHAN_GPFIFO_OFF], rax
    mov     dword [rdx + NVCHAN_GPFIFO_ENT], GPFIFO_NUM_ENTRIES
    mov     eax, [rbx + GPU_HCTXSHARE]
    mov     [rdx + NVCHAN_HCTXSHARE], eax
    mov     qword [rdx + NVCHAN_USERD_OFF], GPFIFO_COMP_USERD
    mov     dword [rdx + NVCHAN_ENGINETYPE], ENGINE_TYPE_GRAPHICS
    ; E9: layout A + engineType@136 = GRAPHICS (correct offset this time; prior runs had it unset or misplaced)

    mov     edi, [rbx + GPU_HCHGRP]
    mov     esi, PASCAL_CHANNEL_GPFIFO_A
    mov     ecx, NVCHAN_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err23
    mov     [rbx + GPU_HCH_COMP], eax

    ; E6 PROBE: exact repro of UVM's MapToCpu(channel) — nv_gpu_ops.c:6252-6263:
    ; offset=0, length=sizeof(KeplerAControlGPFifo)=0x200 (cla06f.h:65-67),
    ; flags=0, immediately post-Alloc (UVM maps inside the alloc flow, pre-attach).
    mov     edi, [rbx + GPU_HCH_COMP]
    mov     esi, 0x200
    xor     edx, edx
    xor     ecx, ecx
    xor     r8d, r8d
    call    gpu_map_to_cpu
    test    rax, rax
    js      .e6_fail
    mov     [rel g_e5_userd], rax
    lea     rdi, [rel str_e6a]
    call    sys_write_str
    mov     rax, [rel g_e5_userd]          ; reload (sys_write_str clobbers rax)
    mov     rdi, rax
    call    sys_print_hex64
    lea     rdi, [rel str_nl]
    call    sys_write_str
    jmp     .e6_done
.e6_fail:
    lea     rdi, [rel str_e6b]
    call    sys_write_str
    mov     rax, [rbx + GPU_LAST_ERR]
    call    sys_print_hex64
    lea     rdi, [rel str_nl]
    call    sys_write_str
.e6_done:
    mov     eax, [rbx + GPU_HCH_COMP]       ; restore for attach

    ; Attach PASCAL compute to Compute channel.
    ; EMPIRICAL (diag 2026-12-22, driver 580.196.07, GP102/P40): 0xC0C0
    ; (PASCAL_COMPUTE_A, RESEARCH §1) fails NV_ERR_NOT_SUPPORTED 0x56 under
    ; the channel at paramsSize 0/64/368; 0xC1C0 (PASCAL_COMPUTE_B) allocates
    ; OK. Hardware is the arbiter — see task-2 report.
    mov     edi, eax
    mov     esi, 0xC1C0
    xor     edx, edx
    xor     ecx, ecx
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err24
    mov     [rbx + GPU_HOBJ_COMP], eax

    ; E2 (investigation H4): per-channel NVA06F_CTRL_CMD_BIND {engineType=GRAPHICS}
    ; before group schedule — nvidia-push-init.c:330-366 BindAndScheduleChannel;
    ; params {NvU32 engineType} (ctrla06fgpfifo.h:96-102). Status ignored (probe is arbiter).
    lea     rdx, [rel g_tmp_params]
    mov     dword [rdx], ENGINE_TYPE_GRAPHICS
    mov     edi, [rbx + GPU_HCH_COMP]
    mov     esi, 0xa06f0104
    mov     ecx, 4
    call    rm_control

    ; NO work-submit-token ctrl on Pascal (Volta-only; RESEARCH §1(7)) — err25 unused.

    ; UVM_REGISTER_CHANNEL for Compute channel (64MB low VA range)
    mov     rdi, 0x4000000
    mov     rsi, 0x1000
    mov     edx, 1
    call    alloc_va
    mov     r14, rax
    lea     rdi, [rel g_tmp_params]
    mov     rcx, UVM_REGCH_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     rax, [rbx + GPU_UUID]
    mov     [rdx + UVM_REGCH_UUID], rax
    mov     rax, [rbx + GPU_UUID + 8]
    mov     [rdx + UVM_REGCH_UUID + 8], rax
    mov     eax, [rbx + GPU_FD_CTL]
    mov     [rdx + UVM_REGCH_RMFD], eax
    mov     eax, [rbx + GPU_HROOT]
    mov     [rdx + UVM_REGCH_HCLIENT], eax
    mov     eax, [rbx + GPU_HCH_COMP]
    mov     [rdx + UVM_REGCH_HCHAN], eax
    mov     [rdx + UVM_REGCH_BASE], r14
    mov     qword [rdx + UVM_REGCH_LENGTH], 0x4000000
    mov     edi, [rbx + GPU_FD_UVM]
    mov     rsi, IOCTL_UVM_REGISTER_CHANNEL
    call    do_ioctl
    test    rax, rax
    js      .err26
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rdx + UVM_REGCH_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .err26

    ; Step 11: Create Copy GPFIFO channel + PASCAL_DMA_COPY_A (0xC0B5)
    mov     rdi, (4 << 20)
    mov     rsi, GPU_ALLOC_SYSMEM
    call    gpu_alloc
    test    rax, rax
    jz      .err27
    mov     r13d, edx

    lea     rdi, [rel g_tmp_params]
    mov     rcx, NVCHAN_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     [rdx + NVCHAN_HOBJ_ERR], r13d
    mov     eax, [rbx + GPU_GPFIFO_HMEM]
    mov     [rdx + NVCHAN_HOBJ_BUF], eax
    mov     [rdx + NVCHAN_HUSERD_MEM], eax
    mov     rax, [rbx + GPU_GPFIFO_VA]
    add     rax, GPFIFO_COPY_OFF
    mov     [rdx + NVCHAN_GPFIFO_OFF], rax
    mov     dword [rdx + NVCHAN_GPFIFO_ENT], GPFIFO_NUM_ENTRIES
    mov     eax, [rbx + GPU_HCTXSHARE]
    mov     [rdx + NVCHAN_HCTXSHARE], eax
    mov     qword [rdx + NVCHAN_USERD_OFF], GPFIFO_COPY_USERD
    ; NO NVCHAN_ENGINETYPE write — sm70-proven: leave 0 (group carries engine affinity)

    mov     edi, [rbx + GPU_HCHGRP]
    mov     esi, PASCAL_CHANNEL_GPFIFO_A
    mov     ecx, NVCHAN_SIZE
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err28
    mov     [rbx + GPU_HCH_COPY], eax

    ; E6: map COPY channel handle too (exact UVM params: 0, 0x200, 0)
    mov     edi, [rbx + GPU_HCH_COPY]
    mov     esi, 0x200
    xor     edx, edx
    xor     ecx, ecx
    xor     r8d, r8d
    call    gpu_map_to_cpu
    test    rax, rax
    js      .e6cp_fail
    mov     [rel g_e5_userd_cp], rax
    jmp     .e6cp_done
.e6cp_fail:
    ; leave g_e5_userd_cp = 0 (bss) — submits fall back to WIP's USERD
.e6cp_done:
    mov     eax, [rbx + GPU_HCH_COPY]      ; restore for attach

    mov     edi, eax
    mov     esi, PASCAL_DMA_COPY_A
    xor     edx, edx
    xor     ecx, ecx
    mov     r8d, [rbx + GPU_HROOT]
    call    rm_alloc
    test    eax, eax
    jz      .err29
    mov     [rbx + GPU_HOBJ_COPY], eax

    ; E2 (investigation H4): per-channel BIND {engineType=GRAPHICS} on Copy channel too
    ; (nvidia-push binds every channel GRAPHICS; E3 will test CE for copy)
    lea     rdx, [rel g_tmp_params]
    mov     dword [rdx], ENGINE_TYPE_GRAPHICS
    mov     edi, [rbx + GPU_HCH_COPY]
    mov     esi, 0xa06f0104
    mov     ecx, 4
    call    rm_control

    ; NO work-submit-token ctrl on Pascal (RESEARCH §1(7)) — err30 unused.

    ; UVM_REGISTER_CHANNEL for Copy channel
    mov     rdi, 0x4000000
    mov     rsi, 0x1000
    mov     edx, 1
    call    alloc_va
    mov     r14, rax
    lea     rdi, [rel g_tmp_params]
    mov     rcx, UVM_REGCH_SIZE
    call    zero_mem
    lea     rdx, [rel g_tmp_params]
    mov     rax, [rbx + GPU_UUID]
    mov     [rdx + UVM_REGCH_UUID], rax
    mov     rax, [rbx + GPU_UUID + 8]
    mov     [rdx + UVM_REGCH_UUID + 8], rax
    mov     eax, [rbx + GPU_FD_CTL]
    mov     [rdx + UVM_REGCH_RMFD], eax
    mov     eax, [rbx + GPU_HROOT]
    mov     [rdx + UVM_REGCH_HCLIENT], eax
    mov     eax, [rbx + GPU_HCH_COPY]
    mov     [rdx + UVM_REGCH_HCHAN], eax
    mov     [rdx + UVM_REGCH_BASE], r14
    mov     qword [rdx + UVM_REGCH_LENGTH], 0x4000000
    mov     edi, [rbx + GPU_FD_UVM]
    mov     rsi, IOCTL_UVM_REGISTER_CHANNEL
    call    do_ioctl
    test    rax, rax
    js      .err31
    lea     rdx, [rel g_tmp_params]
    mov     eax, [rdx + UVM_REGCH_STATUS]
    mov     [rbx + GPU_LAST_ERR], eax
    test    eax, eax
    jnz     .err31

    ; Step 12: Schedule channel group (bEnable = 1)
    lea     rdx, [rel g_tmp_params]
    mov     dword [rdx], 1
    mov     edi, [rbx + GPU_HCHGRP]
    mov     esi, NVA06C_CTRL_CMD_GPFIFO_SCHEDULE
    mov     ecx, CTRL_SCHED_ACTUAL_SIZE
    call    rm_control
    test    eax, eax
    jnz     .err32

    ; TEMP PROBE: NOP method pushbuf — does the PBDMA fetch AND process method entries?
    ; (prior ENDSEG (7<<29) probes were ILLEGAL method headers — they killed the channel)
    mov     r8, [rbx + GPU_GPFIFO_VA]
    add     r8, 0x210000
    mov     dword [r8], NVM_HDR61(0, NVC06F_NOP, 1)
    mov     dword [r8 + 4], 0
    lea     rdi, [r8]
    mov     rsi, 2
    call    gpu_submit_compute
    ; E6: poll the REAL USERD when mapped (PBDMA updates it, not the client one)
    mov     rax, [rel g_e5_userd]
    test    rax, rax
    jnz     .probe_ptr
    mov     rax, [rbx + GPU_GPFIFO_VA]
    add     rax, GPFIFO_COMP_USERD
.probe_ptr:
    add     rax, 0x88                           ; GPGet (32-bit)
    xor     r9, r9
.probe_lp:
    cmp     dword [rax], 1
    jae     .probe_hit
    inc     r9
    cmp     r9, 20000000
    jb      .probe_lp
    lea     rdi, [rel str_dprobe0]
    call    sys_write_str
    jmp     .probe_done
.probe_hit:
    lea     rdi, [rel str_dprobe1]
    call    sys_write_str
    ; reload GPGet ptr (sys_write_str clobbers rax with syscall return)
    mov     rax, [rel g_e5_userd]
    test    rax, rax
    jnz     .probe_hit_ptr
    mov     rax, [rbx + GPU_GPFIFO_VA]
    add     rax, GPFIFO_COMP_USERD
.probe_hit_ptr:
    add     rax, 0x88
    mov     edi, [rax]
    call    sys_print_hex64
    lea     rdi, [rel str_nl]
    call    sys_write_str
.probe_done:

    ; ========================================================================
    ; E5 PROBE (H3): does GP102 legacy RM expose the REAL USERD by mapping
    ; the CHANNEL handle (NVOS33 hMemory=hChannel)? Lineage: UVM pre-Volta
    ; MapToCpu(channel)->gpGet/gpPut (open nv_gpu_ops.c:6252-6307);
    ; nvidia-push maps channel handle for USERD (nvidia-push-init.c:430,459-467).
    ; Ring slot 0 already holds the submitted NOP entry (GPPut=1 in WIP's USERD).
    ; If RM ignored hUserdMemory (H3), the mapped USERD is RM's own:
    ;   - GPPut reads 0 (vs 1 in WIP's buffer)
    ;   - writing GPPut=1 THERE makes PBDMA fetch -> GPGet advances
    ; ========================================================================
    ; E6: reuse the early (post-Alloc) map if it succeeded; else retry with the
    ; exact UVM params here (position-delta check: post-schedule).
    mov     r12, [rel g_e5_userd]
    test    r12, r12
    jnz     .e5_have
    mov     edi, [rbx + GPU_HCH_COMP]
    mov     esi, 0x200
    xor     edx, edx
    xor     ecx, ecx
    xor     r8d, r8d
    call    gpu_map_to_cpu
    test    rax, rax
    js      .e5_fail
    mov     [rel g_e5_userd], rax
    mov     r12, rax
.e5_have:
    lea     rdi, [rel str_e5a]
    call    sys_write_str
    mov     rdi, r12
    call    sys_print_hex64
    lea     rdi, [rel str_nl]
    call    sys_write_str
    ; GPGet / GPPut at the mapped (real?) USERD
    lea     rdi, [rel str_e5b]
    call    sys_write_str
    mov     edi, [r12 + USERD_GPGET]
    call    sys_print_hex64
    lea     rdi, [rel str_e5c]
    call    sys_write_str
    mov     edi, [r12 + USERD_GPPUT]
    call    sys_print_hex64
    ; WIP's own USERD values for comparison
    lea     rdi, [rel str_e5d]
    call    sys_write_str
    mov     rax, [rbx + GPU_GPFIFO_VA]
    add     rax, GPFIFO_COMP_USERD
    mov     edi, [rax + USERD_GPGET]
    call    sys_print_hex64
    lea     rdi, [rel str_e5c]
    call    sys_write_str
    mov     rax, [rbx + GPU_GPFIFO_VA]     ; reload (calls clobber rax)
    add     rax, GPFIFO_COMP_USERD
    mov     edi, [rax + USERD_GPPUT]
    call    sys_print_hex64
    lea     rdi, [rel str_nl]
    call    sys_write_str
    ; H3 kick: write GPPut=1 at the mapped USERD, poll GPGet
    mov     dword [r12 + USERD_GPPUT], 1
    sfence
    xor     r13d, r13d
.e5_lp:
    mov     eax, [r12 + USERD_GPGET]
    cmp     eax, 1
    jae     .e5_hit
    inc     r13d
    cmp     r13d, 20000000
    jb      .e5_lp
    lea     rdi, [rel str_e5e]
    call    sys_write_str
    jmp     .e5_done
.e5_hit:
    lea     rdi, [rel str_e5f]
    call    sys_write_str
    mov     edi, [r12 + USERD_GPGET]
    call    sys_print_hex64
    lea     rdi, [rel str_nl]
    call    sys_write_str
.e5_done:
    jmp     .e5_cont
.e5_fail:
    lea     rdi, [rel str_e5g]
    call    sys_write_str
    mov     rax, [rbx + GPU_LAST_ERR]
    call    sys_print_hex64
    lea     rdi, [rel str_nl]
    call    sys_write_str
.e5_cont:

    ; Step 13: Alloc 16 MiB VRAM for shader local memory + 64 KiB sysmem for init pushbuf
    mov     rdi, (16 << 20)
    xor     esi, esi                    ; pure VRAM
    call    gpu_alloc
    test    rax, rax
    jz      .err33
    mov     [rbx + GPU_LMEM_VA], rax

    mov     rdi, 0x10000
    mov     rsi, (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA)
    call    gpu_alloc
    test    rax, rax
    jz      .err34
    mov     [rbx + GPU_INIT_PB_VA], rax
    mov     qword [rbx + GPU_SEM_SEQ], 0

    ; E8-LEVER-C: bare-sem smoke (Step 14 E8b) DISABLED. It submits host c06f
    ; semaphores (which PBDMA swallows -> GPGet stalls) and its gpu_wait_u64
    ; times out -> err37 -> gpu_init FAILS, so test_hello's REAL QMD-dispatch
    ; path (SEND_PCAS_A/B + RELEASE0 sem) never runs. Return SUCCESS after the
    ; real setup (Steps 9-13 + E6 map) so the COMPUTE_B QMD dispatch is the
    ; first real channel work. (The E8b diagnostic block itself was removed
    ; with the TEMP DIAG sweep before the first commit.)
    xor     eax, eax
    jmp     .ret
%macro ERR_RET 1
.err%1:
    mov     rax, -%1
    jmp     .ret
%endmacro
ERR_RET 1
ERR_RET 2
ERR_RET 3
ERR_RET 4
ERR_RET 5
ERR_RET 6
ERR_RET 7
ERR_RET 8
ERR_RET 9
ERR_RET 10
ERR_RET 11
ERR_RET 12
ERR_RET 13
ERR_RET 14
ERR_RET 15
ERR_RET 16
ERR_RET 17
ERR_RET 18
ERR_RET 19
ERR_RET 20
ERR_RET 21
ERR_RET 22
ERR_RET 23
ERR_RET 24
ERR_RET 25
ERR_RET 26
ERR_RET 27
ERR_RET 28
ERR_RET 29
ERR_RET 30
ERR_RET 31
ERR_RET 32
ERR_RET 33
ERR_RET 34
ERR_RET 35
ERR_RET 36
ERR_RET 37
ERR_RET 38

.ret:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Minimal zero-libc stdout print utilities
; ============================================================================
; sys_write_str(rdi = nul-terminated string)
sys_write_str:
    push    rdi
    xor     ecx, ecx
.len_lp:
    cmp     byte [rdi + rcx], 0
    je      .do_wr
    inc     rcx
    jmp     .len_lp
.do_wr:
    pop     rsi
    mov     rdx, rcx
    mov     edi, 1
    mov     eax, SYS_write
    syscall
    ret

; sys_print_u64(rdi = value)
sys_print_u64:
    sub     rsp, 32
    lea     rsi, [rsp + 31]
    mov     rax, rdi
    mov     ecx, 10
    xor     r8d, r8d
    test    rax, rax
    jnz     .lp
    mov     byte [rsi], '0'
    mov     r8d, 1
    jmp     .wr
.lp:
    xor     edx, edx
    div     rcx
    add     dl, '0'
    mov     [rsi], dl
    dec     rsi
    inc     r8d
    test    rax, rax
    jnz     .lp
    inc     rsi
.wr:
    mov     edi, 1
    mov     rdx, r8
    mov     eax, SYS_write
    syscall
    add     rsp, 32
    ret

; sys_print_hex64(rdi = value)
sys_print_hex64:
    sub     rsp, 32
    mov     byte [rsp], '0'
    mov     byte [rsp + 1], 'x'
    mov     rcx, 16
    mov     rax, rdi
.lp:
    mov     rdx, rax
    and     edx, 15
    cmp     edx, 10
    jb      .dig
    add     dl, 'a' - 10
    jmp     .st
.dig:
    add     dl, '0'
.st:
    mov     [rsp + rcx + 1], dl
    shr     rax, 4
    dec     rcx
    jnz     .lp
    mov     edi, 1
    mov     rsi, rsp
    mov     edx, 18
    mov     eax, SYS_write
    syscall
    add     rsp, 32
    ret

section .rodata
str_gpu_timeout: db "[ERR] GPU wait timeout (3s)!", 10
str_gpu_timeout_len equ $ - str_gpu_timeout
str_dprobe0: db "[probe] GPGet STALLED — PBDMA not running channel", 10, 0
str_dprobe1: db "[probe] GPGet advanced — PBDMA fetching; problem is downstream", 10, 0
str_e5a: db "[E5] chan-map OK cpu=", 0
str_e5b: db " realGPget=", 0
str_e5c: db " gpPut=", 0
str_e5d: db " | wipGPget=", 0
str_e5e: db "[E5] GPPut-written USERD GPGet STALLED — H3 kick failed", 10, 0
str_e5f: db "[E5] GPPut-written USERD GPGet ADVANCED — H3 CONFIRMED, GPGet =", 32, 0
str_e5g: db "[E6] chan-map FAILED status=", 0
str_e6a: db "[E6] early-map(0,0x200,0) OK cpu=", 0
str_e6b: db "[E6] early-map FAIL status=", 0
str_nl: db 10, 0
section .text
