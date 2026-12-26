; ============================================================================
; nvrm_consts.inc - Exact NVIDIA 580.196.07 + UVM + Pascal QMDv01_07
;                   constants, ioctl numbers, and struct offsets for GP102 (P40)
; Pure x86-64 NASM assembly (zero libc, zero libcuda.so)
; Deltas vs the Volta layer (sm70/dense) per RESEARCH.md §1/§2:
;   - Pascal classes 0xC06F/0xC0C0/0xC0B5; NO USERMODE (PBDMA polls USERD.GPPut)
;   - NO WORK_SUBMIT_TOKEN; channel semaphores = NVC06F SEMAPHOREA-D (32-bit)
;   - DMA method header re-split for NVC06F (count 28:16, SEC_OP 31:29 NONINC=3)
;   - QMD V01_07 dw layout (DEP dw5, REL0/DEP dw6, CB0 dw29/30, SASS dw47)
; ============================================================================

; --- Linux x86-64 syscalls ---
%define SYS_read                0
%define SYS_write               1
%define SYS_close               3
%define SYS_fstat               5
%define SYS_mmap                9
%define SYS_munmap              11
%define SYS_ioctl               16
%define SYS_sched_yield         24
%define SYS_clock_gettime       228
%define SYS_exit_group          231
%define SYS_openat              257

; --- GPU Alloc Flags (gpu_alloc rsi) ---
%define GPU_ALLOC_SYSMEM    1
%define GPU_ALLOC_CPU       2
%define GPU_ALLOC_CONTIG    4
%define GPU_ALLOC_LOW_VA    8
%define GPU_ALLOC_WC        16
%define GPU_ALLOC_CACHED    32

%define AT_FDCWD                -100
%define O_RDONLY                0
%define O_RDWR                  2
%define O_CLOEXEC               0x80000
%define O_RDWR_CLOEXEC          0x80002

%define PROT_READ               1
%define PROT_WRITE              2
%define PROT_RW                 3
%define MAP_SHARED              1
%define MAP_PRIVATE             2
%define MAP_FIXED               0x10
%define MAP_ANONYMOUS           0x20
%define MAP_PRIV_ANON           0x22
%define MAP_SHARED_FIXED        0x11
%define CLOCK_MONOTONIC         1

; --- NVRM ioctl command numbers (verified identical in 580.196.07 & 610.43.02) ---
%define IOCTL_NV_CARD_INFO          0xd20046c8  ; _IOWR('F', 200, nv_ioctl_card_info_t[64])
%define IOCTL_NV_REGISTER_FD        0xc00446c9  ; _IOWR('F', 201, nv_ioctl_register_fd_t)
%define IOCTL_NV_RM_FREE            0xc0104629  ; _IOWR('F', 0x29, NVOS00_PARAMETERS)
%define IOCTL_NV_RM_CONTROL         0xc020462a  ; _IOWR('F', 0x2a, NVOS54_PARAMETERS)
%define IOCTL_NV_RM_ALLOC           0xc020462b  ; _IOWR('F', 0x2b, NVOS21_PARAMETERS)
%define IOCTL_NV_RM_MAP_MEMORY      0xc038464e  ; _IOWR('F', 0x4e, nv_ioctl_nvos33_parameters_with_fd)
%define IOCTL_NV_RM_MAP_MEMORY_DMA  0xc0404657  ; _IOWR('F', 0x57, NVOS46_PARAMETERS)

; --- UVM ioctl command numbers (verified identical in 580.196.07) ---
%define IOCTL_UVM_INITIALIZE                0x30000001
%define IOCTL_UVM_MM_INITIALIZE             0x0000004b
%define IOCTL_UVM_REGISTER_GPU              0x00000025
%define IOCTL_UVM_REGISTER_GPU_VASPACE      0x00000019
%define IOCTL_UVM_REGISTER_CHANNEL          0x0000001b
%define IOCTL_UVM_CREATE_EXTERNAL_RANGE     0x00000049
%define IOCTL_UVM_MAP_EXTERNAL_ALLOCATION   0x00000021
%define IOCTL_UVM_FREE                      0x00000022

; --- NVRM Class IDs (Pascal GP102 / sm_61; RESEARCH.md §1) ---
%define NV01_ROOT_CLIENT            0x00000041
%define NV01_DEVICE_0               0x00000080
%define NV20_SUBDEVICE_0            0x00002080
%define NV01_MEMORY_VIRTUAL         0x00000070
%define NV01_MEMORY_LOCAL_USER      0x00000040
%define NV01_MEMORY_SYSTEM          0x0000003e
%define FERMI_VASPACE_A             0x000090f1
%define FERMI_CONTEXT_SHARE_A       0x00009067
%define KEPLER_CHANNEL_GROUP_A      0x0000a06c
; NO USERMODE class on Pascal (0xC361 is Volta+ only) — PBDMA polls USERD.GPPut
%define PASCAL_CHANNEL_GPFIFO_A     0x0000c06f
%define PASCAL_COMPUTE_A            0x0000c0c0
%define PASCAL_DMA_COPY_A           0x0000c0b5

; --- NVRM Control Command IDs ---
%define NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2           0x00000205
%define NV2080_CTRL_CMD_GPU_GET_GID_INFO             0x2080014a
%define NV2080_CTRL_CMD_PERF_BOOST                   0x2080200a
%define NV2080_CTRL_CMD_FB_FLUSH_GPU_CACHE           0x2080130e
%define NVA06C_CTRL_CMD_GPFIFO_SCHEDULE              0xa06c0101
%define NVA06F_CTRL_CMD_GPFIFO_SCHEDULE              0xa06f0103
; NO WORK_SUBMIT_TOKEN on Pascal (Volta-only, NVC36F ctrlc36f.h:79) — RESEARCH §1(7)

; --- Struct Sizes & Field Offsets (580.196.07 verified) ---

; nv_ioctl_card_info_t (72 bytes)
%define CARDINFO_SIZE           72
%define CARDINFO_VALID          0
%define CARDINFO_PCI_DOMAIN     4
%define CARDINFO_PCI_BUS        8
%define CARDINFO_GPU_ID         16
%define CARDINFO_FB_SIZE        48
%define CARDINFO_MINOR          56

; NVOS21_PARAMETERS (32 bytes)
%define NVOS21_SIZE             32
%define NVOS21_HROOT            0
%define NVOS21_HPARENT          4
%define NVOS21_HNEW             8
%define NVOS21_HCLASS           12
%define NVOS21_PPARMS           16
%define NVOS21_PARMSSIZE        24
%define NVOS21_STATUS           28

; NVOS54_PARAMETERS (32 bytes)
%define NVOS54_SIZE             32
%define NVOS54_HCLIENT          0
%define NVOS54_HOBJECT          4
%define NVOS54_CMD              8
%define NVOS54_FLAGS            12
%define NVOS54_PARAMS           16
%define NVOS54_PARAMSSIZE       24
%define NVOS54_STATUS           28

; nv_ioctl_nvos33_parameters_with_fd (56 bytes)
%define NVOS33FD_SIZE           56
%define NVOS33_HCLIENT          0
%define NVOS33_HDEVICE          4
%define NVOS33_HMEMORY          8
%define NVOS33_OFFSET           16
%define NVOS33_LENGTH           24
%define NVOS33_PLINEAR          32
%define NVOS33_STATUS           40
%define NVOS33_FLAGS            44
%define NVOS33_FD               48

; NVOS46_PARAMETERS (64 bytes)
%define NVOS46_SIZE             64
%define NVOS46_HCLIENT          0
%define NVOS46_HDEVICE          4
%define NVOS46_HDMA             8
%define NVOS46_HMEMORY          12
%define NVOS46_OFFSET           16
%define NVOS46_LENGTH           24
%define NVOS46_FLAGS            32
%define NVOS46_DMAOFFSET        48
%define NVOS46_STATUS           56

; NV0080_ALLOC_PARAMETERS (56 bytes)
%define NV0080_SIZE             56
%define NV0080_DEVICE_ID        0
%define NV0080_HCLIENT_SHARE    4
%define NV0080_VA_MODE          48

; NV2080_ALLOC_PARAMETERS (4 bytes)
%define NV2080_SIZE             4

; NV_MEMORY_VIRTUAL_ALLOCATION_PARAMS (24 bytes)
%define NVMEMVIRT_SIZE          24
%define NVMEMVIRT_OFFSET        0
%define NVMEMVIRT_LIMIT         8
%define NVMEMVIRT_HVASPACE      16

; NV_VASPACE_ALLOCATION_PARAMETERS (56 bytes)
%define NVVASPACE_SIZE          56
%define NVVASPACE_INDEX         0
%define NVVASPACE_FLAGS         4
%define NVVASPACE_VASIZE        8
%define NVVASPACE_VABASE        40

; NV_MEMORY_ALLOCATION_PARAMS (128 bytes)
%define NVMEMALLOC_SIZE         128
%define NVMEMALLOC_OWNER        0
%define NVMEMALLOC_TYPE         4
%define NVMEMALLOC_FLAGS        8
%define NVMEMALLOC_ATTR         24
%define NVMEMALLOC_ATTR2        28
%define NVMEMALLOC_FORMAT       32
%define NVMEMALLOC_MEMSIZE      64
%define NVMEMALLOC_ALIGN        72
%define NVMEMALLOC_OFFSET       80
%define NVMEMALLOC_LIMIT        88

; NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS (20 bytes)
%define NVCHGRP_SIZE            20
%define NVCHGRP_ENGINETYPE      12

; NV_CTXSHARE_ALLOCATION_PARAMETERS (12 bytes)
%define NVCTXSHARE_SIZE         12
%define NVCTXSHARE_HVASPACE     0
%define NVCTXSHARE_FLAGS        4

; NV_CHANNEL_ALLOC_PARAMS — E1 layout B (investigation H2): GP102 legacy CPU-RM predates
; hHandleVASpace → sm70-proven: hUserdMemory[8]@32, userdOffset[8]@64 (u64), engineType@128, size 368
%define NVCHAN_SIZE             368
%define NVCHAN_HOBJ_ERR         0
%define NVCHAN_HOBJ_BUF         4
%define NVCHAN_GPFIFO_OFF       8
%define NVCHAN_GPFIFO_ENT       16
%define NVCHAN_FLAGS            20
%define NVCHAN_HCTXSHARE        24
%define NVCHAN_HVASPACE         28
%define NVCHAN_HUSERD_MEM       32
%define NVCHAN_USERD_OFF        64
%define NVCHAN_ENGINETYPE       128

; Control param sizes & offsets
%define CTRL_IDINFO_SIZE        32
%define CTRL_IDINFO_GPUID       0
%define CTRL_IDINFO_DEVINST     8

%define CTRL_GID_SIZE           268
%define CTRL_GID_INDEX          0
%define CTRL_GID_FLAGS          4
%define CTRL_GID_LENGTH         8
%define CTRL_GID_DATA           12

%define CTRL_BOOST_SIZE         8
%define CTRL_BOOST_FLAGS        0
%define CTRL_BOOST_DURATION     4

%define CTRL_SCHED_SIZE         4
%define CTRL_SCHED_ACTUAL_SIZE  3

; PascalAControlGPFifo (USERD) — GPGet/GPPut offsets identical to Volta (RESEARCH §1(1))
%define USERD_GPGET             136
%define USERD_GPPUT             140
; NO usermode doorbell on Pascal — PBDMA polls USERD.GPPut (RESEARCH §1(1))

; --- UVM Struct Sizes & Offsets (580.196.07 verified) ---
%define UVM_INIT_SIZE           16
%define UVM_INIT_FLAGS          0
%define UVM_INIT_STATUS         8

%define UVM_MM_INIT_SIZE        8
%define UVM_MM_INIT_FD          0
%define UVM_MM_INIT_STATUS      4

%define UVM_REGGPU_SIZE         40
%define UVM_REGGPU_UUID         0
%define UVM_REGGPU_RMFD         24
%define UVM_REGGPU_STATUS       36

%define UVM_REGVA_SIZE          32
%define UVM_REGVA_UUID          0
%define UVM_REGVA_RMFD          16
%define UVM_REGVA_HCLIENT       20
%define UVM_REGVA_HVASPACE      24
%define UVM_REGVA_STATUS        28

%define UVM_REGCH_SIZE          56
%define UVM_REGCH_UUID          0
%define UVM_REGCH_RMFD          16
%define UVM_REGCH_HCLIENT       20
%define UVM_REGCH_HCHAN         24
%define UVM_REGCH_BASE          32
%define UVM_REGCH_LENGTH        40
%define UVM_REGCH_STATUS        48

%define UVM_EXTRANGE_SIZE       24
%define UVM_EXTRANGE_BASE       0
%define UVM_EXTRANGE_LENGTH     8
%define UVM_EXTRANGE_STATUS     16

%define UVM_MAPEXT_SIZE         9264
%define UVM_MAPEXT_BASE         0
%define UVM_MAPEXT_LENGTH       8
%define UVM_MAPEXT_OFFSET       16
%define UVM_MAPEXT_ATTRS        24
%define UVM_MAPEXT_ATTR_MTYPE   40
%define UVM_MAPEXT_ATTR_STRIDE  36
%define UVM_MAPEXT_ATTR_CNT     9240
%define UVM_MAPEXT_RMFD         9248
%define UVM_MAPEXT_HCLIENT      9252
%define UVM_MAPEXT_HMEMORY      9256
%define UVM_MAPEXT_STATUS       9260

; --- Memory & Channel Flags ---
%define VASPACE_FLAGS_UVM       0x48
%define CTXSHARE_FLAGS_ASYNC    1
%define ENGINE_TYPE_GRAPHICS    1
%define PERF_BOOST_FLAGS        0x52

%define NVOS32_TYPE_IMAGE       0
%define NVOS32_TYPE_NOTIFIER    13
%define NVOS32_FL_VRAM          0x0001c101
%define NVOS32_FL_SYSMEM        0x0000c101

%define NVOS32_ATTR_VRAM_4K     0x18000000
%define NVOS32_ATTR_VRAM_4K_C   0x10000000
%define NVOS32_ATTR_VRAM_2M     0x19800000
%define NVOS32_ATTR_SYSMEM_4K   0x1a000000
%define NVOS32_ATTR2_VRAM_4K    0x00000005
%define NVOS32_ATTR2_VRAM_2M    0x00100005
%define NVOS32_ATTR2_SYSMEM_4K  0x00000009

%define NVOS33_FLAGS_WC         0x01000000
%define NVOS46_FLAGS_MAP        0x00008110

; --- GPU Virtual Address Windows ---
%define GPU_LOW_VA_BASE         0x0000001000000000  ; 64 GB (<40-bit)
%define GPU_HIGH_VA_BASE        0x0000002000000000  ; 128 GB
%define GPU_LOCAL_MEM_WINDOW    0x0000729300000000
%define GPU_SHARED_MEM_WINDOW   0x0000729400000000

; --- Pushbuffer Methods (subc 0 = 0xC06F, subc 1 = 0xC0C0, subc 4 = 0xC0B5) ---
; NVC06F channel semaphores (clc06f.h:75-108) — 32-bit payload, replaces
; Volta-only SEM_ADDR_LO/SEM_EXECUTE (absent from clc06f.h; RESEARCH §1(3))
%define NVC06F_NOP               0x0008  ; NOP_HANDLE 31:0 (clc06f.h:73)
%define NVC06F_SEMAPHOREA          0x0010  ; OFFSET_UPPER 7:0
%define NVC06F_SEMAPHOREB          0x0014  ; OFFSET_LOWER 31:2
%define NVC06F_SEMAPHOREC          0x0018  ; PAYLOAD 31:0
%define NVC06F_SEMAPHORED          0x001c  ; OPERATION 4:0
%define SEMOP_RELEASE              0x00000002
%define SEMOP_ACQ_GEQ              0x00000004
%define SEMD_RELEASE_SIZE_4BYTE    (1 << 24)
; clc06f.h:92-94: RELEASE_WFI 20:20 (EN=0, DIS=1). GP102 requires DIS on
; SEMAPHORED — without bit 20 the release never lands (P40 battery A/B:
; D=0x1000002 MISS vs 0x1100002 HIT, ring target, everything else equal).
%define SEMD_RELEASE_WFI_DIS       (1 << 20)

; NVC0C0 compute methods — offsets IDENTICAL to NVC3C0 for everything used
; (RESEARCH §1 table; clc0c0.h:33,51,288?,322,346,355,362,370,392,500,506,652)
%define NVC0C0_SET_OBJECT                       0x0000
%define NVC0C0_WAIT_FOR_IDLE                    0x0110
%define NVC0C0_SET_QMD_VERSION                  0x0288  ; CURRENT 15:0, OLDEST_SUPPORTED 31:16
%define NVC0C0_CHECK_QMD_VERSION                0x0290
%define NVC0C0_SET_SHADER_SHARED_MEM_WIN_A      0x02a0
%define NVC0C0_SEND_PCAS_A                      0x02b4
%define NVC0C0_SEND_SIGNALING_PCAS_B            0x02bc
%define NVC0C0_PCAS_INVALIDATE_SCHEDULE         0x00000003  ; INVALIDATE(1) | SCHEDULE(1<<1) — same value as NVC3C0 (sm70 nvrm_consts.inc:306)
%define NVC0C0_SET_INLINE_QMD_ADDRESS_A         0x0318
%define NVC0C0_SET_SHADER_LOCAL_MEM_NT_A        0x02e4
%define NVC0C0_SET_SHADER_LOCAL_MEM_A           0x0790
%define NVC0C0_SET_SHADER_LOCAL_MEM_WIN_A       0x07b0
%define NVC0C0_INVALIDATE_SHADER_CACHES_NO_WFI  0x1698
%define NVC0C0_INV_ALL_CACHES_VAL               0x00001011
%define NVC0C0_INV_GLOBAL_DATA_VAL              0x00000010

; NVC0B5 DMA-copy methods — offsets IDENTICAL to NVC3B5 (RESEARCH §1; clc0b5.h:39,66,126,128,138)
%define NVC0B5_SET_SEMAPHORE_A                  0x0240
%define NVC0B5_LAUNCH_DMA                       0x0300
%define NVC0B5_OFFSET_IN_UPPER                  0x0400
%define NVC0B5_LINE_LENGTH_IN                   0x0418
%define NVC0B5_DMA_COPY_PITCH_NP                0x00000182

; NVC06F DMA method header (clc06f.h:232,244,270-273): NONINCR format —
; address 11:0 (= mthd>>2), subchannel 15:13, count 28:16, SEC_OP 31:29 = 3.
; Volta's (2<<28) header is WRONG here (RESEARCH §1(5): count re-split).
%define NVM_HDR61(subc, mthd, cnt) (((3) << 29) | ((cnt) << 16) | ((subc) << 13) | (((mthd) >> 2) & 0xfff))

; --- Pascal QMD v01_07 (NVC0C0, 256 bytes = 64 dwords; clc0c0qmd.h; RESEARCH §2) ---
%define QMD_SIZE                256
%define QMD_SLOT_STRIDE         1024
%define QMD_DW6_CACHING         (1 << 6)   ; SM_GLOBAL_CACHING_ENABLE MW(198)
%define QMD_DW6_REL0_EN         (1 << 10)  ; SEMAPHORE_RELEASE_ENABLE0 MW(202)
%define QMD_DW6_REL1_EN         (1 << 11)  ; SEMAPHORE_RELEASE_ENABLE1 MW(203)
%define QMD_DW6_DEP_LINK        0x00006000 ; bits 13/14: DEP_SCHEDULE_EN | DEP_TYPE
%define QMD_DW7_INV_SHADER_DATA (1 << 29)  ; INVALIDATE_SHADER_DATA_CACHE MW(253)
%define QMD_DEP0_PTR_OFF        (5 * 4)    ; DW5: DEPENDENT_QMD_POINTER (child_va >> 8)
%define QMD_PROG_OFFSET_OFF     (8 * 4)    ; DW8: PROGRAM_OFFSET MW(287:256) — semantics OPEN (hardware-verify)
%define QMD_CIRCQ_ADDR_LO_OFF   (9 * 4)    ; DW9: CIRCULAR_QUEUE_ADDR_LOWER MW(319:288)
%define QMD_CIRCQ_ADDR_HI_OFF   (10 * 4)   ; DW10[7:0]: CIRCULAR_QUEUE_ADDR_UPPER MW(327:320)
%define QMD_CIRCQ_ENTRY_SZ_OFF  (10 * 4)   ; DW10[31:16]: CIRCULAR_QUEUE_ENTRY_SIZE MW(351:336)
%define QMD_DW11_FLAGS          0x44034000 ; FE_SYSMEMBAR(1<<14) | L1_MEMBAR(3<<16) | API_CALL_LIMIT(1<<26) | SAMPLER_INDEX(1<<30) — bits SAME as Volta (RESEARCH §2)
%define QMD_DW11_SYSMEMBAR      0x44014000 ; FE_SYSMEMBAR(1<<14) | L1_SYSMEMBAR(1<<16) | API_CALL_LIMIT(1<<26) | SAMPLER_INDEX(1<<30)
%define QMD_REL0_ADDR_LO_OFF    (23 * 4)   ; DW23: RELEASE0_ADDRESS_LOWER — SAME as Volta
%define QMD_REL0_ADDR_HI_OFF    (24 * 4)   ; DW24[7:0]: RELEASE0_ADDRESS_UPPER | DW24[31]: STRUCTURE_SIZE
%define QMD_REL0_PAYLOAD_OFF    (25 * 4)   ; DW25: RELEASE0_PAYLOAD (32-bit) — SAME as Volta
%define QMD_REL0_STRUCT_1W      0x80000000 ; DW24[31]=1: ONE_WORD (writes 32-bit payload)
%define QMD_REL0_STRUCT_4W      0x00000000 ; DW24[31]=0: FOUR_WORDS
%define QMD_CB0_ADDR_LO_OFF     (29 * 4)   ; DW29: CONSTANT_BUFFER_ADDR_LOWER(0) — DIFF dw vs Volta (32)
%define QMD_CB0_ADDR_HI_OFF     (30 * 4)   ; DW30[7:0]: CONSTANT_BUFFER_ADDR_UPPER(0)
%define QMD_CB0_SIZE_OFF        (30 * 4)   ; DW30[31:15]: CONSTANT_BUFFER_SIZE(0) (16-byte units)
%define QMD_VERSION_V01_07      0x00000017 ; DW18[7:0]: major=1, minor=7 (Volta was 0x22)
%define QMD_SASS_SM61           0x61       ; DW47[31:24] — DIFF dw vs Volta (31); 0x61 by pattern, VERIFY on hardware
%define QMD_SLM_LOW_OFF         (45 * 4)   ; DW45[23:0] SHADER_LOCAL_MEMORY_LOW_SIZE | [31:27] BARRIER_COUNT
%define QMD_SLM_HIGH_OFF        (46 * 4)   ; DW46[23:0] SHADER_LOCAL_MEMORY_HIGH_SIZE
%define QMD_REG_COUNT_OFF       (46 * 4)   ; DW46[31:24] REGISTER_COUNT
%define QMD_SASS_OFF            (47 * 4)   ; DW47[31:24] SASS_VERSION | [23:0] CRS_SIZE

; Distinct negative error code for GPU wait timeouts / poisoned channels
; (-ETIMEDOUT, distinct from -1 invalid-argument / bounds errors).
%define GPU_ERR_TIMEOUT         -110
%include "ctx/ctx_consts.inc"
