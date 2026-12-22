; SM86 wide MMQ & FlashAttention Stream-K planners (B = 1..512).
; Partition the actual parent tensor, not the individual QKV/Z and
; HC-down/injection views. Supports multi-column-tile IWZJ order (B > 128)
; and mmq_few 4-warp K-split plans (B = 3..8, 17..24).
; An entry is a K/256 index, plus bit 7 at a partial sum boundary.
; CUDA's stream-K fixup reads previous CTAs backwards, then adds the
; resident (last) partial. Plans depend only on matrix dimensions.
extern k_gsq_stream_q8,k_gsq_stream_xs,k_gsq_q8_n4
extern k_gsq_stream_q4k,k_gsq_stream_q5k,k_gsq_stream_q6k
%ifndef SASS_SM120
extern k_gsq_mmq_q8,k_gsq_mmq_xs
extern k_gsq_mmq_q4k,k_gsq_mmq_q5k,k_gsq_mmq_q6k
%endif
extern k_gsq_few_xs,k_gsq_few_q4k,k_gsq_few_q5k,k_gsq_few_q6k
extern k_gsq_stream_bf16,k_gsq_stream_tf32
extern k_gsq_tiled_bf16_32,k_gsq_tiled_bf16_64,k_gsq_tiled_tf32_32
extern k_gsq_wy_pack,k_gsq_wy_prefix,k_gsq_wy_gram,k_gsq_wy_inverse
extern k_gsq_wy_project,k_gsq_wy_solve,k_gsq_wy_output,k_gsq_wy_update
%ifndef SASS_SM120
extern k_gsq_wy_recur
%endif
section .bss
alignb 8
gsq_plan_keys: resq 64              ; key = (mode<<32) | (ntiles<<16) | k_chunks
gsq_plan_ptrs: resq 64              ; device VA in ctrl + [0x80000..0xd0000)
gsq_plan_seq:  resb 64              ; 1 if single-tile shared plan (ntj=0 for kernel)
alignb 8
gsq_plan_used: resq 1               ; bump offset in [0, 0x50000)
gsq_fa_keys:   resq 16              ; (pos0<<32) | (batch<<8) | nkv
gsq_fa_ptrs:   resq 16              ; 0 = fast path, else VA in ctrl + [0xd0000..0x100000)
gsq_fa_valid:  resb 16
alignb 8
gsq_fa_used:   resq 1               ; bump offset in [0, 0x30000)
gsq_dense_k:   resd 1               ; K of cached gsq_dense/gsq_ds4 quantization
gsq_wide:      resb 1
section .text
gsq_stream_init:
    mov edi,gsq_plan_keys
    mov ecx,64
    xor eax,eax
    rep stosq
    mov edi,gsq_plan_ptrs
    mov ecx,64
    rep stosq
    mov edi,gsq_plan_seq
    mov ecx,64
    rep stosb
    mov qword [gsq_plan_used],0
    mov edi,gsq_fa_keys
    mov ecx,16
    rep stosq
    mov edi,gsq_fa_ptrs
    mov ecx,16
    rep stosq
    mov edi,gsq_fa_valid
    mov ecx,16
    rep stosb
    mov qword [gsq_fa_used],0
    ; gsq_iq alone only says the file contains an IQ tensor. Require
    ; the Qwen4 parent shapes and full workspace before changing paths.
    mov byte [gsq_wide],0
    cmp byte [gsq_iq],0
    je .done
    cmp byte [is_qwen4],0
    je .done
    cmp qword [dim],2048
    jne .done
    cmp qword [ffwidth],512
    jne .done
    cmp qword [experts],256
    jne .done
    cmp qword [topk],8
    jne .done
    cmp qword [hkey],16
    jne .done
    cmp qword [hvalue],32
    jne .done
    cmp qword [valuewidth],4096
    jne .done
    mov byte [gsq_wide],1
.done:
    ret

; 16-token WY records in the otherwise idle routed-expert workspace.
; One record per head per chunk: ceil(sub_b/16)*32*65536 <= 16 MiB for sub_b <= 128.
; For B > 128, process in exact 128-token slices carrying ssm_state forward.
gsq_wy:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12d,[batch]                ; remaining tokens
    xor r13d,r13d                   ; token offset
.sub:
    mov r14d,r12d
    cmp r14d,128
    jbe .cur_ok
    mov r14d,128
.cur_ok:
    ; Set slice views in args[0..0x48]
    mov eax,r13d
    imul rax,[keywidth]
    shl rax,2
    mov rbx,[sq]
    add rbx,rax
    mov [args+0x00],rbx
    mov rbx,[sk]
    add rbx,rax
    mov [args+0x08],rbx
    mov eax,r13d
    imul rax,[valuewidth]
    shl rax,2
    mov rbx,[sv]
    add rbx,rax
    mov [args+0x10],rbx
    mov rbx,[sout]
    add rbx,rax
    mov [args+0x30],rbx
    mov eax,r13d
    imul rax,[hvalue]
    shl rax,2
    mov rbx,[sa]
    add rbx,rax
    mov [args+0x18],rbx
    mov rbx,[sb]
    add rbx,rax
    mov [args+0x20],rbx
    mov [args+0x44],r14d            ; sub_b
    ARG64_AT 0x48,[s_moe_out]
    mov eax,r14d
    add eax,15
    shr eax,4
    mov [grid_y],eax
    mov dword [grid_z],16
    OP_EX k_gsq_wy_pack,32,128,64,1024
    mov dword [grid_z],1
    OP_EX k_gsq_wy_prefix,32,32,48,1024
    mov dword [grid_z],2
    OP_EX_PF k_gsq_wy_gram,32,32,80,1024,8192
    mov dword [grid_z],16
    OP_EX_PF k_gsq_wy_inverse,32,32,64,1024,8192
%ifndef SASS_SM120
    mov dword [grid_y],4
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],144
    mov dword [k_shmem],21504
    mov dword [k_smem_cfg],17
    mov dword [k_prefetch],12288
    mov edi,k_gsq_wy_recur
    mov esi,32
    call launch_ex
    mov dword [k_smem_cfg],9
%else
    mov dword [grid_y],16
    mov dword [args+0x50],0
.next:
    mov dword [grid_z],1
    OP_EX_PF k_gsq_wy_project,32,32,80,1024,8192
    OP_EX k_gsq_wy_solve,32,32,80,1024
    OP_EX_PF k_gsq_wy_output,32,32,80,1024,8192
    mov dword [grid_z],8
    OP_EX_PF k_gsq_wy_update,32,32,80,1024,8192
    inc dword [args+0x50]
    mov eax,[args+0x50]
    shl eax,4
    cmp eax,r14d
    jb .next
%endif
    add r13d,r14d
    sub r12d,r14d
    jnz .sub
    mov dword [grid_y],1
    mov dword [grid_z],1
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; K partitions for the SM86 cuBLAS 12.8 TN path, K=2048 (B=17..512).
; Lengths are in HMMA steps (16 BF16 or 8 TF32 elements). The beta and
; alpha slices each inherit their 64-row parent's split, not a 32-row one.
; See tests/gsq_splits.cu (synthetic, no model or token inputs).
gsq_stream_float:
    mov ecx,[batch]
    mov edi,k_gsq_stream_bf16
    mov edx,128
    cmp dword [rbx+tensor.type],0
    je .router
    cmp dword [rbx+tensor.n],32
    je .gdn
    cmp dword [rbx+tensor.n],64
    je .gdn
    cmp dword [rbx+tensor.n],128
    je .m128
    cmp dword [rbx+tensor.n],512
    je .kv
    cmp dword [rbx+tensor.n],8192
    je .ple_key
    cmp dword [rbx+tensor.n],2048
    jne .emit
    ; M=2048 BF16 (16-elem HMMA steps)
    cmp ecx,37
    jb .striped
    mov edx,44
    cmp ecx,56
    jbe .emit
    mov edx,32
    cmp ecx,64
    jbe .emit
    mov edx,64
    cmp ecx,66
    jbe .emit
    cmp ecx,71
    jb .striped
    mov edx,128
    cmp ecx,75
    jb .emit
    cmp ecx,106
    jb .m2048_28
    cmp ecx,125
    jb .emit
    cmp ecx,128
    jbe .striped
    cmp ecx,171
    jb .emit                        ; 129..170: sp=2048 (128)
    mov edx,64
    cmp ecx,189
    jb .emit                        ; 171..188: sp=1024 (64)
    mov edx,128
    cmp ecx,257
    jb .emit                        ; 189..256: sp=2048 (128)
    mov edx,44
    cmp ecx,385
    jb .emit                        ; 257..384: sp=704 (44)
    mov edx,64                      ; 385..512: sp=1024 (64)
    jmp .emit
.m2048_28:
    mov edx,28
    jmp .emit
.striped:
    mov edx,256+64                  ; 64x64x64, two interleaved K/2 paths
    jmp .emit
.ple_key:
    ; M=8192 BF16 (16-elem HMMA steps): 185..193 and 257..355 split K in 2 (1024)
    cmp ecx,185
    jb .emit
    cmp ecx,193
    jbe .ple_key_64
    cmp ecx,257
    jb .emit
    cmp ecx,355
    ja .emit
.ple_key_64:
    mov edx,64
    jmp .emit
.m128:
    ; M=128 BF16 (16-elem HMMA steps)
    mov edx,8
    cmp ecx,32
    jb .emit
    mov edx,12
    cmp ecx,52
    jbe .emit
    mov edx,16
    cmp ecx,64
    jbe .emit
    mov edx,8
    cmp ecx,96
    jbe .emit
    mov edx,16
    cmp ecx,112
    jbe .emit
    mov edx,44
    cmp ecx,128
    jbe .emit
    mov edx,16
    cmp ecx,392
    jbe .emit
    jmp .striped
.kv:
    ; M=512 BF16 (16-elem HMMA steps)
    mov edx,16
    cmp ecx,32
    jb .emit
    mov edx,8
    je .emit
    mov edx,12
    cmp ecx,52
    jbe .emit
    mov edx,20
    cmp ecx,64
    jbe .emit
    mov edx,28
    cmp ecx,88
    jbe .emit
    mov edx,32
    cmp ecx,112
    jbe .emit
    mov edx,12
    cmp ecx,128
    jbe .emit
    mov edx,28
    cmp ecx,193
    jb .emit                        ; 129..192: sp=448 (28)
    mov edx,128
    cmp ecx,249
    jb .emit                        ; 193..248: sp=2048 (128)
    mov edx,44
    cmp ecx,385
    jb .emit                        ; 249..384: sp=704 (44)
    mov edx,128                     ; 385..512: sp=2048 (128)
    jmp .emit
.gdn:
    ; M=64 BF16 parent (alpha/beta M=32 views, 16-elem HMMA steps)
    mov edx,8
    cmp ecx,32
    jb .emit
    mov edx,12
    cmp ecx,52
    jbe .emit
    mov edx,8
    cmp ecx,64
    jbe .emit
    mov edx,16
    cmp ecx,128
    jbe .emit
    mov edx,44
    cmp ecx,257
    jb .emit                        ; 129..256: sp=704 (44)
    mov edx,16
    cmp ecx,393
    jb .emit                        ; 257..392: sp=256 (16)
    jmp .striped                    ; 393..512: sp=1024 sh=32
.router:
    ; M=256 TF32 (8-elem HMMA steps)
    mov edi,k_gsq_stream_tf32
    mov edx,16
    cmp ecx,29
    jb .emit
    mov edx,8
    cmp ecx,37
    jbe .emit
    mov edx,16
    cmp ecx,80
    jbe .emit
    mov edx,32
    cmp ecx,173
    jb .emit                        ; 81..172: sp=256 (32)
    mov edx,52
    cmp ecx,229
    jb .emit                        ; 173..228: sp=416 (52)
    mov edx,40
    cmp ecx,257
    jb .emit                        ; 229..256: sp=320 (40)
    mov edx,52
    cmp ecx,261
    jb .emit                        ; 257..260: sp=416 (52)
    mov edx,40                      ; 261..512: sp=320 (40)
.emit:
    WEIGHT_VA 0,rbx
    mov [args+8],r12
    mov [args+16],r13
    ARG32_AT 24,[rbx+tensor.n]
    mov [args+32],edx
    ARG32_AT 40,[batch]
    test edx,1
    jnz .emit_legacy
    mov esi,[rbx+tensor.n]
    test esi,31
    jnz .emit_legacy
    cmp edi,k_gsq_stream_tf32
    je .emit_tiled_tf32
    cmp esi,512
    jb .emit_tiled_bf32
    test esi,63
    jnz .emit_tiled_bf32
    cmp dword [batch],64
    jb .emit_tiled_bf32
    shr esi,6
    mov eax,[batch]
    add eax,63
    shr eax,6
    mov [grid_y],eax
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],128
    mov dword [k_shmem],20480
    mov dword [k_smem_cfg],17
    mov dword [k_prefetch],4096
    mov edi,k_gsq_tiled_bf16_64
    call launch_ex
    mov dword [k_smem_cfg],9
    mov eax,[batch]
    mov [grid_y],eax
    ret
.emit_tiled_tf32:
    mov edi,k_gsq_tiled_tf32_32
    jmp .emit_tiled32
.emit_tiled_bf32:
    mov edi,k_gsq_tiled_bf16_32
.emit_tiled32:
    shr esi,5
    mov eax,[batch]
    add eax,31
    shr eax,5
    mov [grid_y],eax
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],72
    mov dword [k_shmem],10240
    mov dword [k_smem_cfg],17
    mov dword [k_prefetch],4096
    call launch_ex
    mov dword [k_smem_cfg],9
    mov eax,[batch]
    mov [grid_y],eax
    ret
.emit_legacy:
    mov esi,[rbx+tensor.n]
    shr esi,4
    mov eax,[batch]
    add eax,7
    shr eax,3
    mov [grid_y],eax
    mov dword [grid_z],1
    OP_EX edi,rsi,32,48,1024
    mov eax,[batch]
    mov [grid_y],eax
    ret

; EDI = ntiles_dst (nti * ntj), ESI = K / 256, EDX = mode:
;   0 = Stream-K over ntiles_dst tiles
;   1 = mmq_few 4-warp k-split (nunits_stage = 1: w, w+4, ...)
;   2 = mmq_few 4-warp k-split (nunits_stage = 2: 2w, 2w+1, 2w+8, ...)
; Returns RAX = device plan VA, EDX = 1 if single-tile shared plan (else 0).
gsq_stream_plan:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov ebp,esi                     ; k_chunks = K / 256
    mov r13d,edi                    ; ntiles_dst
    mov r14d,edx                    ; mode
    ; Build 64-bit cache key: (mode << 32) | (ntiles << 16) | k_chunks
    mov rax,r14
    shl rax,32
    mov ecx,r13d
    shl ecx,16
    or ecx,ebp
    or rax,rcx
    mov r15,rax                     ; key
    xor ecx,ecx
.find:
    cmp r15,[gsq_plan_keys+rcx*8]
    je .found
    cmp qword [gsq_plan_keys+rcx*8],0
    je .make
    inc ecx
    cmp ecx,64
    jb .find
    jmp bad_shape
.found:
    mov rax,[gsq_plan_ptrs+rcx*8]
    movzx edx,byte [gsq_plan_seq+rcx]
    jmp .ret
.make:
    mov [gsq_plan_keys+rcx*8],r15
    mov rbx,[ctrl]
    add rbx,0x80000
    add rbx,[gsq_plan_used]
    mov [gsq_plan_ptrs+rcx*8],rbx
    test r14d,r14d
    jnz .make_few
    ; Stream-K over ntiles_dst tiles (82 SMs on SM86)
    mov r8d,r13d
    imul r8d,ebp                    ; nwork = ntiles_dst * k_chunks
    mov r9d,82
    cmp r8d,r9d
    cmovb r9d,r8d
    ; A >=90% full wave uses one block per tile (shared sequential plan!).
    lea eax,[r13d+81]
    xor edx,edx
    mov edi,82
    div edi
    imul eax,738                    ; 9 * 82 * nwaves
    imul edx,r13d,10
    cmp edx,eax
    jae .make_seq
    cmp r9d,r13d
    je .make_seq
    ; Full Stream-K table: ntiles_dst * k_chunks * 4 bytes
    mov eax,r8d
    shl eax,2
    add eax,63
    and eax,~63
    mov rdx,[gsq_plan_used]
    add rdx,rax
    cmp rdx,0x50000
    ja bad_shape
    mov [gsq_plan_used],rdx
    mov byte [gsq_plan_seq+rcx],0
    mov rdi,rbx
    xor r10d,r10d
.tile:
    lea r11d,[r10+rbp]
    call .start
    mov r12d,eax
    mov r11d,eax
.previous:
    cmp r11d,r10d
    je .last
    call .start
    mov edx,eax
    call .emit
    mov r11d,edx
    jmp .previous
.last:
    mov eax,r12d
    lea r11d,[r10+rbp]
    call .emit
    add r10d,ebp
    cmp r10d,r8d
    jb .tile
    sfence
    mov rax,rbx
    xor edx,edx
    jmp .ret
.make_seq:
    ; Single shared sequential plan: 0, 1, ..., k_chunks-1 | 128
    mov eax,ebp
    shl eax,2
    add eax,63
    and eax,~63
    mov rdx,[gsq_plan_used]
    add rdx,rax
    cmp rdx,0x50000
    ja bad_shape
    mov [gsq_plan_used],rdx
    mov byte [gsq_plan_seq+rcx],1
    mov rdi,rbx
    xor eax,eax
.seq_lp:
    mov [rdi],eax
    add rdi,4
    inc eax
    cmp eax,ebp
    jb .seq_lp
    or dword [rdi-4],128
    sfence
    mov rax,rbx
    mov edx,1
    jmp .ret
.make_few:
    ; Single shared 4-warp mmq_few plan: stage = r14d (1 or 2), step = 4 * stage
    mov eax,ebp
    shl eax,2
    add eax,63
    and eax,~63
    mov rdx,[gsq_plan_used]
    add rdx,rax
    cmp rdx,0x50000
    ja bad_shape
    mov [gsq_plan_used],rdx
    mov byte [gsq_plan_seq+rcx],1
    mov rdi,rbx
    xor r10d,r10d                   ; w = 0..3
.few_w:
    mov r11d,r10d
    imul r11d,r14d                  ; u0 = w * stage
    xor r12d,r12d                   ; emitted_in_warp = 0
.few_u:
    cmp r11d,ebp
    jae .few_w_end
    xor eax,eax                     ; s = 0..stage-1
.few_s:
    lea edx,[r11d+eax]
    cmp edx,ebp
    jae .few_s_done
    mov [rdi],edx
    add rdi,4
    inc r12d
    inc eax
    cmp eax,r14d
    jb .few_s
.few_s_done:
    lea edx,[r14d*4]
    add r11d,edx
    jmp .few_u
.few_w_end:
    test r12d,r12d
    jz .few_w_next
    or dword [rdi-4],128
.few_w_next:
    inc r10d
    cmp r10d,4
    jb .few_w
    sfence
    mov rax,rbx
    mov edx,1
.ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.start:
    ; First chunk assigned to the CTA containing chunk end-1.
    mov eax,r11d
    imul eax,r9d
    dec eax
    xor edx,edx
    div r8d
    imul eax,r8d
    xor edx,edx
    div r9d
    cmp eax,r10d
    cmovb eax,r10d
    ret
.emit:
    push rdx
.emit_lp:
    mov edx,eax
    sub edx,r10d
    mov [rdi],edx
    add rdi,4
    inc eax
    cmp eax,r11d
    jb .emit_lp
    or dword [rdi-4],128
    pop rdx
    ret

; Compute SM86 MMQ J_best and ntj for batch in EAX, fallback in ECX (1 if M_parent % 128 != 0).
; Returns EAX = J_best, EDX = ntj.
gsq_mmq_jbest:
    cmp eax,128
    ja .wide_b
    mov eax,128
    mov edx,1
    ret
.wide_b:
    test ecx,ecx
    jz .non_fb
    ; fallback = true: J_best = 128, ntj = ceil(B / 128)
    add eax,127
    shr eax,7
    mov edx,eax
    mov eax,128
    ret
.non_fb:
    ; SM86 Ampere J_best from ggml_cuda_mmq_get_J_best (J in {8..128})
    cmp eax,160
    jbe .j80_2
    cmp eax,192
    jbe .j96_2
    cmp eax,224
    jbe .j112_2
    cmp eax,256
    jbe .j128_2
    cmp eax,288
    jbe .j96_3
    cmp eax,336
    jbe .j112_3
    cmp eax,384
    jbe .j128_3
    cmp eax,448
    jbe .j112_4
    mov eax,128
    mov edx,4
    ret
.j80_2:
    mov eax,80
    mov edx,2
    ret
.j96_2:
    mov eax,96
    mov edx,2
    ret
.j112_2:
    mov eax,112
    mov edx,2
    ret
.j128_2:
    mov eax,128
    mov edx,2
    ret
.j96_3:
    mov eax,96
    mov edx,3
    ret
.j112_3:
    mov eax,112
    mov edx,3
    ret
.j128_3:
    mov eax,128
    mov edx,3
    ret
.j112_4:
    mov eax,112
    mov edx,4
    ret

gsq_stream_q8:
    mov r9d,[rdi+tensor.row]
gsq_stream_xs:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov rbx,rdi
    mov r12,rdx
    mov r13,r8
    mov r14d,ecx
    mov r15d,r9d
    mov edi,k_gsq_dense
    mov edx,1
    mov eax,[rbx+tensor.type]
    sub eax,12
    cmp eax,1
    ja .quant_chk
    mov edi,k_gsq_ds4
    mov edx,2
.quant_chk:
    mov rax,rsi
    or rax,rdx
    mov ecx,[rbx+tensor.k]
    cmp rax,[imma_input]
    jne .quant_run
    cmp ecx,[gsq_dense_k]
    je .quant_done
.quant_run:
    mov [imma_input],rax
    mov [gsq_dense_k],ecx
    mov qword [kq_ss_input],0
    mov qword [decode_q_input],0
    mov [args],rsi
    ARG64_AT 8,[imma_q]
    ARG64_AT 16,[imma_sc]
    mov esi,ecx
    imul esi,[batch]
    shr esi,8
    mov dword [grid_y],1
    mov dword [grid_z],1
    OP_EX edi,rsi,32,32,1024
.quant_done:
    mov dword [grid_z],1
    ; Determine parent tensor M (edi) and row-tile offset (edx)
    mov edi,[rbx+tensor.n]
    mov esi,[rbx+tensor.k]
    shr esi,8                       ; k_chunks = K / 256
    xor edx,edx                     ; row_tile_off
    cmp rbx,extra_tensors
    jb .whole
    cmp rbx,extra_tensors+512*tensor_size
    jae .whole
    cmp esi,32
    jne .not_hc
    cmp edi,4
    jne .parent_hc
    mov edx,2
.parent_hc:
    mov edi,260
    jmp .whole
.not_hc:
    cmp r12,[sqkv]
    je .qkv
    cmp r12,[sz]
    jne .whole
    mov edx,[convwidth]
    shr edx,7
.qkv:
    mov edi,[convwidth]
    add edi,[valuewidth]
.whole:
    ; Select mode: 0 = Stream-K, 1 = mmq_few(stage=1), 2 = mmq_few(stage=2)
    xor ebp,ebp                     ; mode = 0
    mov ecx,[batch]
    cmp ecx,24
    ja .mode_done
    cmp ecx,17
    jae .mode_17_24
    ; B = 3..8: mmq_few (ncg = 1, nmt = 1 -> stage = 1 for Q6_K, else 2)
    mov ebp,2
    cmp dword [rbx+tensor.type],14
    jne .mode_done
    mov ebp,1
    jmp .mode_done
.mode_17_24:
    ; B = 17..24: mmq_few (ncg = 3 -> stage = 1) when K >= 2048, else Stream-K (J=24)
    cmp dword [rbx+tensor.k],2048
    jb .mode_done
    mov ebp,1
.mode_done:
    ; Compute J_best and ntj from parent M (edi) and batch
    push rdx                        ; save row_tile_off
    push rdi                        ; save M_parent
    xor ecx,ecx
    test edi,127
    setnz cl                        ; fallback = (M_parent % 128 != 0)
    mov eax,[batch]
    call gsq_mmq_jbest              ; EAX = J_best, EDX = ntj
    mov r8d,eax                     ; J_best
    mov r9d,edx                     ; ntj
    pop rdi                         ; M_parent
    pop rdx                         ; row_tile_off
    add edi,127
    shr edi,7                       ; nti
    imul edi,r9d                    ; ntiles_dst = nti * ntj
    imul edx,r9d                    ; tile_off = row_tile_off * ntj
    imul edx,esi                    ; dword_off = row_tile_off * ntj * k_chunks
    push rdx
    push r8
    push r9
    mov edx,ebp                     ; mode
    call gsq_stream_plan            ; RAX = plan_va, EDX = is_seq
    pop r9                          ; ntj
    pop r8                          ; J_best
    pop rcx                         ; dword_off
    mov r10d,r9d                    ; preserve ntj_real for tiled MMQ grid_x
    test edx,edx
    jz .not_seq
    xor r9d,r9d                     ; ntj = 0 -> kernel uses shared single-tile plan
    jmp .plan_set
.not_seq:
    lea rax,[rax+rcx*4]             ; offset into multi-tile Stream-K plan
.plan_set:
    mov [args+32],rax
    mov [args+80],r8d               ; arg 10: J_best
    mov [args+88],r9d               ; arg 11: ntj (0 = shared)
    mov eax,[batch]
    mov [args+96],eax               ; arg 12: B
    mov [args],r12
    mov rax,[rbx+tensor.imma]
    mov edi,k_gsq_stream_q8
    cmp dword [rbx+tensor.type],8
    jne .not_q8
%ifndef SASS_SM120
    test dword [rbx+tensor.k],255
    jnz .planar
    cmp dword [rbx+tensor.n],4
    jne .q8_not_n4
    test r14d,r14d
    jnz .planar
    cmp dword [batch],4
    jb .planar
    jmp .q8_n4
.q8_not_n4:
    cmp dword [batch],32
    jb .planar
    test dword [rbx+tensor.n],3
    jnz .planar
    test r14d,r14d
    jz .mmq_q8
    cmp r14d,3
    jne .planar
.mmq_q8:
    mov edi,k_gsq_mmq_q8
    mov ecx,0x6400
    jmp .tiled_mmq
%else
    jmp .planar
%endif
.not_q8:
    mov rax,[rbx+tensor.offset]
    add rax,[weights]
    test ebp,ebp
    jnz .planar_few
%ifndef SASS_SM120
    ; Tiled SM86 IMMA MMQ for Q4_K / Q5_K / Q6_K / IQ4_XS when B >= 32, N%64==0, K%256==0, flags==0
    cmp dword [batch],32
    jb .stream_k_kq
    test dword [rbx+tensor.n],63
    jnz .stream_k_kq
    test dword [rbx+tensor.k],255
    jnz .stream_k_kq
    test r14d,r14d
    jnz .stream_k_kq
    mov edi,k_gsq_mmq_q4k
    mov ecx,0x6800
    cmp dword [rbx+tensor.type],12
    je .tiled_mmq
    mov edi,k_gsq_mmq_q5k
    cmp dword [rbx+tensor.type],13
    je .tiled_mmq
    mov edi,k_gsq_mmq_q6k
    mov ecx,0x6a00
    cmp dword [rbx+tensor.type],14
    je .tiled_mmq
    mov rax,[s_moe_out]
    mov edi,k_gsq_mmq_xs
    mov ecx,0x6400
    jmp .tiled_mmq
.stream_k_kq:
%endif
    mov edi,k_gsq_stream_q4k
    cmp dword [rbx+tensor.type],12
    je .planar
    mov edi,k_gsq_stream_q5k
    cmp dword [rbx+tensor.type],13
    je .planar
    mov edi,k_gsq_stream_q6k
    cmp dword [rbx+tensor.type],14
    je .planar
    mov rax,[s_moe_out]
    mov edi,k_gsq_stream_xs
    jmp .planar
.planar_few:
    mov edi,k_gsq_few_q4k
    cmp dword [rbx+tensor.type],12
    je .planar
    mov edi,k_gsq_few_q5k
    cmp dword [rbx+tensor.type],13
    je .planar
    mov edi,k_gsq_few_q6k
    cmp dword [rbx+tensor.type],14
    je .planar
    mov rax,[s_moe_out]
    mov edi,k_gsq_few_xs
.planar:
    mov [args+8],rax
    ARG64_AT 16,[imma_q]
    ARG64_AT 24,[imma_sc]
    ARG32_AT 40,[rbx+tensor.n]
    ARG32_AT 48,[rbx+tensor.k]
    mov [args+56],r15d
    mov [args+64],r13
    mov [args+72],r14d
    mov eax,[batch]
    mov [grid_y],eax
    mov esi,[rbx+tensor.n]
    OP_EX edi,rsi,32,64,1024
    jmp .done
.tiled_mmq:
    mov [args+8],rax
    ARG64_AT 16,[imma_q]
    ARG64_AT 24,[imma_sc]
    ARG32_AT 40,[rbx+tensor.n]
    ARG32_AT 48,[rbx+tensor.k]
    mov [args+56],r15d
    mov [args+64],r13
    mov [args+72],r14d
    mov eax,[rbx+tensor.n]
    add eax,63
    shr eax,6
    mov [grid_y],eax
    mov dword [grid_z],1
    mov dword [k_block_x],256
    mov dword [k_regs],128          ; max <= R123 -> 128 regs/thread (2 CTAs/SM)
    mov [k_shmem],ecx
    mov dword [k_smem_cfg],17       ; 64 KB carveout -> 2 CTAs/SM
    mov dword [k_prefetch],12288
    mov esi,1
    cmp dword [batch],64
    jbe .tiled_gx_ok
    lea esi,[r10d*2]
.tiled_gx_ok:
    call launch_ex
    mov dword [k_smem_cfg],9
    mov eax,[batch]
    mov [grid_y],eax
    jmp .done
%ifndef SASS_SM120
.q8_n4:
    mov [args+8],rax
    ARG64_AT 16,[imma_q]
    ARG64_AT 24,[imma_sc]
    ARG32_AT 40,[rbx+tensor.n]
    ARG32_AT 48,[rbx+tensor.k]
    mov [args+56],r15d
    mov [args+64],r13
    mov [args+72],r14d
    mov dword [grid_y],1
    mov dword [grid_z],1
    mov dword [k_block_x],128
    mov dword [k_regs],80           ; max R75 -> 80 regs/thread (6 CTAs/SM)
    mov dword [k_shmem],1024
    mov dword [k_smem_cfg],9
    mov dword [k_prefetch],4096
    mov esi,[batch]
    add esi,3
    shr esi,2
    mov edi,k_gsq_q8_n4
    call launch_ex
    mov eax,[batch]
    mov [grid_y],eax
%endif
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; Exact llama.cpp fattn-mma-f16.cuh (ncols1=8, ncols2=8, nbatch_fa=32, occupancy=2,
; max_blocks=164, rotate=true) Stream-K reverse-order segment planner for k_flash256_qsa.
; Reads [position], [batch], [nkv]. Returns RAX = 0 (fast 1-segment path) or plan_va.
gsq_fa_plan:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,64
    ; Cache key = (pos0 << 32) | (batch << 8) | nkv
    mov eax,[position]
    shl rax,32
    mov ecx,[batch]
    shl ecx,8
    or ecx,[nkv]
    or rax,rcx
    mov [rsp+0],rax                 ; key
    xor ecx,ecx
.fa_find:
    cmp byte [gsq_fa_valid+rcx],0
    je .fa_miss
    cmp rax,[gsq_fa_keys+rcx*8]
    je .fa_hit
    inc ecx
    cmp ecx,16
    jb .fa_find
    ; Cache full: reset arena (older prefill graphs are no longer executing)
    mov edi,gsq_fa_valid
    mov ecx,16
    xor eax,eax
    rep stosb
    mov qword [gsq_fa_used],0
    xor ecx,ecx
    jmp .fa_miss
.fa_hit:
    mov rax,[gsq_fa_ptrs+rcx*8]
    jmp .fa_done
.fa_miss:
    mov [rsp+8],rcx                 ; cache slot
    ; Compute llama.cpp QSA n_res -> iter_k
    mov eax,[position]
    add eax,[batch]                 ; n_kv
    mov [rsp+16],eax                ; q_end = pos0 + batch
    shr eax,2                       ; n_pool_real = n_kv / 4
    add eax,64                      ; (n_pool_real + 1) + 63
    and eax,~63                     ; PAD(n_pool_real + 1, 64)
    cmp eax,64
    jae .np_min_ok
    mov eax,64
.np_min_ok:
    cmp eax,512
    jbe .np_max_ok
    mov eax,512
.np_max_ok:
    lea eax,[rax*4+3]               ; n_sel = 4 * min(n_pool, 512) + 3
    add eax,255
    and eax,~255                    ; PAD(n_sel, 256)
    shl eax,3                       ; n_res = 8 * PAD(n_sel, 256)
    shr eax,5                       ; iter_k = n_res / 32
    mov r8d,eax                     ; r8d = iter_k
    mov r9d,[batch]
    add r9d,7
    shr r9d,3                       ; r9d = iter_j
    mov r10d,r9d
    imul r10d,[nkv]                 ; r10d = ntiles_dst
    ; Check should_use_stream_k: tiles_eff < 75% (max_blocks = 164)
    lea eax,[r10d+163]
    xor edx,edx
    mov edi,164
    div edi                         ; tiles_nwaves
    imul eax,12300                  ; 75 * 164 * tiles_nwaves
    imul edx,r10d,100
    cmp edx,eax
    jae .fa_ret_zero
    ; nkbc = iter_k * ntiles_dst
    mov r11d,r8d
    imul r11d,r10d                  ; r11d = nkbc
    mov ecx,164
    cmp r11d,ecx
    cmovb ecx,r11d                  ; ecx = raw = min(164, nkbc)
    ; Round down to multiple of ntiles_dst if loss <= 5%
    mov eax,ecx
    xor edx,edx
    div r10d
    imul eax,r10d                   ; eax = rounded
    test eax,eax
    jz .fa_use_raw
    mov edi,ecx
    sub edi,eax
    imul edi,100
    mov esi,eax                     ; save rounded
    mov eax,edi
    xor edx,edx
    div ecx                         ; loss = 100 * (raw - rounded) / raw
    cmp eax,5
    ja .fa_use_raw
    mov ecx,esi                     ; nblocks = rounded
.fa_use_raw:
    mov r12d,ecx                    ; r12d = nblocks
    cmp r12d,r10d
    je .fa_ret_zero                 ; 1 block per tile => fast path
    ; Reset FA plan arena if < 80 KiB remains before staging
    cmp qword [gsq_fa_used],0x1c000
    jbe .fa_space_ok
    mov edi,gsq_fa_valid
    mov ecx,16
    xor eax,eax
    rep stosb
    mov qword [gsq_fa_used],0
    mov qword [rsp+8],0
.fa_space_ok:
    ; Prepare staging area at ctrl + 0xd0000 + gsq_fa_used
    mov rbx,[ctrl]
    add rbx,0xd0000
    mov rax,[gsq_fa_used]
    add rbx,rax                     ; base VA
    lea rdi,[rbx+r10*4]             ; write ptr past offset table
    mov [rsp+24],rbx                ; base VA
    mov dword [rsp+32],0            ; need_plan = 0
    xor r13d,r13d                   ; tile = 0..ntiles_dst-1
.fa_tile:
    mov rax,rdi
    sub rax,rbx
    mov [rbx+r13*4],eax             ; plan_off[tile]
    ; tile = jt * nkv + kh (QSA reshapes Q as [D, 8, nhead, n_groups], so sequence=jt is outer)
    mov eax,r13d
    xor edx,edx
    div dword [nkv]                 ; eax = jt
    ; q_max = min(pos0 + 8*jt + 7, q_end - 1)
    lea eax,[rax*8+7]
    add eax,[position]
    mov ecx,[rsp+16]
    dec ecx
    cmp eax,ecx
    cmova eax,ecx
    inc eax
    and eax,~3                      ; n_full = (q_max + 1) & ~3
    add eax,24                      ; L_g = n_full + 24
    add eax,31
    shr eax,5                       ; n_live = ceil(L_g / 32)
    cmp eax,r8d
    cmova eax,r8d                   ; clamp n_live <= iter_k
    mov [rsp+36],eax                ; n_live
    ; T0 = tile * iter_k, T1 = T0 + iter_k
    mov r14d,r13d
    imul r14d,r8d                   ; r14d = T0
    lea r15d,[r14d+r8d]             ; r15d = T1
    ; b_first = ((T0 + 1) * nblocks - 1) / nkbc
    lea eax,[r14d+1]
    imul rax,r12
    dec rax
    xor edx,edx
    div r11                         ; rax = b_first
    mov [rsp+40],eax                ; b_first
    ; kbc_tile = (b_first * nkbc) / nblocks
    imul rax,r11
    xor edx,edx
    div r12
    mov [rsp+44],eax                ; kbc_tile
    ; b_last = (T1 * nblocks - 1) / nkbc
    mov eax,r15d
    imul rax,r12
    dec rax
    xor edx,edx
    div r11                         ; rax = b_last
    mov ebp,eax                     ; ebp = b (iterates b_last down to b_first)
    mov dword [rsp+48],0            ; seg_count = 0
.fa_blk:
    ; kbc_b = (b * nkbc) / nblocks
    mov eax,ebp
    imul rax,r11
    xor edx,edx
    div r12
    mov ecx,eax                     ; kbc_b
    ; kbc_stop = ((b + 1) * nkbc) / nblocks
    lea eax,[ebp+1]
    imul rax,r11
    xor edx,edx
    div r12                         ; eax = kbc_stop
    ; lo = max(T0, kbc_b), hi = min(T1, kbc_stop)
    cmp ecx,r14d
    cmovb ecx,r14d                  ; ecx = lo
    cmp eax,r15d
    cmova eax,r15d                  ; eax = hi
    cmp ecx,eax
    jae .fa_blk_next
    sub eax,ecx                     ; eax = len = hi - lo
    mov esi,eax                     ; esi = len
    ; kb0_rot = (lo - kbc_tile) % iter_k
    mov eax,ecx
    sub eax,[rsp+44]
    xor edx,edx
    div r8d                         ; edx = kb0_rot
    mov ecx,edx                     ; ecx = kb0_rot
    lea esi,[ecx+esi]               ; esi = kb0_end = kb0_rot + len
    xor eax,eax                     ; seg_emitted = 0
    mov [rsp+52],ecx                ; save kb0_rot
    ; Pre-wrap: k = kb0_rot .. min(kb0_end, n_live) - 1
    mov edx,esi
    cmp edx,[rsp+36]
    cmova edx,[rsp+36]              ; pre_end = min(kb0_end, n_live)
.fa_pre:
    cmp ecx,edx
    jae .fa_pre_done
    mov [rdi],ecx
    add rdi,4
    inc eax
    inc ecx
    jmp .fa_pre
.fa_pre_done:
    ; Post-wrap: if kb0_end > iter_k, k = 0 .. min(kb0_end - iter_k, n_live) - 1
    cmp esi,r8d
    jbe .fa_post_done
    mov edx,esi
    sub edx,r8d
    cmp edx,[rsp+36]
    cmova edx,[rsp+36]              ; post_end = min(kb0_end - iter_k, n_live)
    xor ecx,ecx
.fa_post:
    cmp ecx,edx
    jae .fa_post_done
    mov [rdi],ecx
    add rdi,4
    inc eax
    inc ecx
    jmp .fa_post
.fa_post_done:
    test eax,eax
    jz .fa_blk_next
    or dword [rdi-4],0x80000000     ; end of segment
    inc dword [rsp+48]              ; seg_count++
    cmp dword [rsp+48],1
    ja .fa_need
    cmp dword [rsp+52],0            ; rotated even with 1 segment?
    je .fa_blk_next
.fa_need:
    mov dword [rsp+32],1
.fa_blk_next:
    cmp ebp,[rsp+40]
    je .fa_tile_end
    dec ebp
    jmp .fa_blk
.fa_tile_end:
    mov dword [rdi],0xffffffff      ; end of tile sentinel
    add rdi,4
    inc r13d
    cmp r13d,r10d
    jb .fa_tile
    sfence
    cmp dword [rsp+32],0
    je .fa_ret_zero
    ; Commit bump allocation
    mov rax,rdi
    sub rax,rbx
    add rax,63
    and rax,~63
    add [gsq_fa_used],rax
    cmp qword [gsq_fa_used],0x30000
    ja bad_shape
    mov rcx,[rsp+8]
    mov rax,[rsp+0]
    mov [gsq_fa_keys+rcx*8],rax
    mov [gsq_fa_ptrs+rcx*8],rbx
    mov byte [gsq_fa_valid+rcx],1
    mov rax,rbx
    jmp .fa_done
.fa_ret_zero:
    mov rcx,[rsp+8]
    mov rax,[rsp+0]
    mov [gsq_fa_keys+rcx*8],rax
    mov qword [gsq_fa_ptrs+rcx*8],0
    mov byte [gsq_fa_valid+rcx],1
    xor eax,eax
.fa_done:
    add rsp,64
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; Exact llama.cpp fattn-mma-f16.cuh (ncols1=1, ncols2=8, nbatch_fa=64, max_blocks=82,
; rotate=true) Stream-K reverse-order multi-tile segment planner for k_flash256_dec_gqa8
; when batch in [2..8]. Returns RAX = 0 (fast 1-tile/seg unrotated path) or plan_va.
; Plan entries (u32): bit30=is_tail ([n_full,kv_len)), bits0..29=full k_tile,
; bit31=end-of-segment, 0xffffffff=end-of-tile. tile = b*nkv + kh.
gsq_fa_dec_plan:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,80
    ; Cache key = (1<<63) | (q4_has_indexer << 61) | (pos0 << 32) | (batch << 8) | nkv
    mov eax,[position]
    shl rax,32
    mov rcx,0x8000000000000000
    or rax,rcx
    cmp byte [q4_has_indexer],0
    je .fd_key_dense
    mov rcx,0x2000000000000000
    or rax,rcx
.fd_key_dense:
    mov ecx,[batch]
    shl ecx,8
    or ecx,[nkv]
    or rax,rcx
    mov [rsp+0],rax                 ; key
    xor ecx,ecx
.fd_find:
    cmp byte [gsq_fa_valid+rcx],0
    je .fd_miss
    cmp rax,[gsq_fa_keys+rcx*8]
    je .fd_hit
    inc ecx
    cmp ecx,16
    jb .fd_find
    mov edi,gsq_fa_valid
    mov ecx,16
    xor eax,eax
    rep stosb
    mov qword [gsq_fa_used],0
    xor ecx,ecx
    jmp .fd_miss
.fd_hit:
    mov rax,[gsq_fa_ptrs+rcx*8]
    jmp .fd_done
.fd_miss:
    mov [rsp+8],rcx                 ; cache slot
    ; n_pool = PAD((n_kv/4) + 1, 64), clamped >= 64 (and <= 512 on QSA indexed models)
    mov eax,[position]
    add eax,[batch]                 ; n_kv
    shr eax,2                       ; n_pool_real = n_kv / 4
    add eax,64                      ; (n_pool_real + 1) + 63
    and eax,~63                     ; PAD(n_pool_real + 1, 64)
    cmp eax,64
    jae .fd_np_min
    mov eax,64
.fd_np_min:
    cmp byte [q4_has_indexer],0
    je .fd_np_max
    cmp eax,512
    jbe .fd_np_max
    mov eax,512
.fd_np_max:
    mov ecx,eax
    shr ecx,4
    mov [rsp+16],ecx                ; tail_kt = n_pool / 16
    lea eax,[rax*4+3]               ; n_sel = 4*n_pool + 3
    add eax,255
    and eax,~255                    ; PAD(n_sel, 256)
    shr eax,6                       ; r8d = iter_k = PAD(n_sel, 256) / 64
    mov r8d,eax
    mov r10d,[batch]
    imul r10d,[nkv]                 ; r10d = ntiles = batch * nkv
    mov r11d,r8d
    imul r11d,r10d                  ; r11d = nkbc = iter_k * ntiles
    mov ecx,82
    cmp r11d,ecx
    cmovb ecx,r11d                  ; ecx = raw = min(82, nkbc)
    ; Round down to multiple of ntiles if loss <= 5%
    mov eax,ecx
    xor edx,edx
    div r10d
    imul eax,r10d                   ; eax = rounded
    test eax,eax
    jz .fd_use_raw
    mov edi,ecx
    sub edi,eax
    imul edi,100
    mov esi,eax
    mov eax,edi
    xor edx,edx
    div ecx
    cmp eax,5
    ja .fd_use_raw
    mov ecx,esi
.fd_use_raw:
    mov r12d,ecx                    ; r12d = nblocks
    ; Fast path iff nblocks == nkbc (every K-tile has its own block, r == 0)
    cmp r12d,r11d
    je .fd_ret_zero
    ; Reset FA plan arena if < 80 KiB remains
    cmp qword [gsq_fa_used],0x1c000
    jbe .fd_space_ok
    mov edi,gsq_fa_valid
    mov ecx,16
    xor eax,eax
    rep stosb
    mov qword [gsq_fa_used],0
    mov qword [rsp+8],0
.fd_space_ok:
    mov rbx,[ctrl]
    add rbx,0xd0000
    add rbx,[gsq_fa_used]           ; base VA
    lea rdi,[rbx+r10*4]             ; write ptr past offset table
    xor r13d,r13d                   ; tile = 0..ntiles-1
.fd_tile:
    mov rax,rdi
    sub rax,rbx
    mov [rbx+r13*4],eax             ; plan_off[tile]
    ; tile = b * nkv + kh -> b = tile / nkv
    mov eax,r13d
    xor edx,edx
    div dword [nkv]                 ; eax = b
    add eax,[position]
    inc eax                         ; kv_len = pos0 + b + 1
    mov ecx,eax
    and ecx,~3                      ; n_full = kv_len & ~3
    cmp byte [q4_has_indexer],0
    je .fd_nf_ok
    cmp ecx,2048
    jbe .fd_nf_ok
    mov ecx,2048                    ; sparse QSA caps full keys at 512 pools = 2048
.fd_nf_ok:
    and eax,3                       ; n_tail = kv_len & 3
    mov [rsp+20],eax                ; n_tail
    add ecx,63
    shr ecx,6                       ; n_full_tiles = ceil(n_full / 64)
    mov [rsp+24],ecx                ; n_full_tiles
    ; T0 = tile * iter_k, T1 = T0 + iter_k
    mov r14d,r13d
    imul r14d,r8d                   ; r14d = T0
    lea r15d,[r14d+r8d]             ; r15d = T1
    ; b_first = ((T0 + 1) * nblocks - 1) / nkbc
    lea eax,[r14d+1]
    imul rax,r12
    dec rax
    xor edx,edx
    div r11
    mov [rsp+32],eax                ; b_first
    ; kbc_tile = (b_first * nkbc) / nblocks
    imul rax,r11
    xor edx,edx
    div r12
    mov [rsp+36],eax                ; kbc_tile
    ; b_last = (T1 * nblocks - 1) / nkbc
    mov eax,r15d
    imul rax,r12
    dec rax
    xor edx,edx
    div r11
    mov ebp,eax                     ; ebp = blk (b_last down to b_first)
.fd_blk:
    ; kbc_b = (blk * nkbc) / nblocks, kbc_stop = ((blk + 1) * nkbc) / nblocks
    mov eax,ebp
    imul rax,r11
    xor edx,edx
    div r12
    mov ecx,eax                     ; kbc_b
    lea eax,[ebp+1]
    imul rax,r11
    xor edx,edx
    div r12                         ; eax = kbc_stop
    cmp ecx,r14d
    cmovb ecx,r14d                  ; ecx = lo = max(T0, kbc_b)
    cmp eax,r15d
    cmova eax,r15d                  ; eax = hi = min(T1, kbc_stop)
    cmp ecx,eax
    jae .fd_blk_next
    sub eax,ecx                     ; eax = len = hi - lo
    mov esi,eax                     ; esi = remaining steps in this block
    ; kb0_rot = (lo - kbc_tile) % iter_k
    mov eax,ecx
    sub eax,[rsp+36]
    xor edx,edx
    div r8d                         ; edx = kt = kb0_rot
    mov ecx,edx                     ; ecx = kt
    xor eax,eax                     ; eax = emitted count for this block
.fd_step:
    cmp ecx,[rsp+24]                ; kt < n_full_tiles?
    jae .fd_chk_tail
    mov [rdi],ecx
    add rdi,4
    inc eax
    jmp .fd_step_next
.fd_chk_tail:
    cmp dword [rsp+20],0            ; n_tail > 0?
    je .fd_step_next
    cmp ecx,[rsp+16]                ; kt == tail_kt?
    jne .fd_step_next
    mov dword [rdi],0x40000000      ; tail tile sentinel
    add rdi,4
    inc eax
.fd_step_next:
    inc ecx
    cmp ecx,r8d
    jb .fd_kt_ok
    xor ecx,ecx                     ; wrap mod iter_k
.fd_kt_ok:
    dec esi
    jnz .fd_step
    test eax,eax
    jz .fd_blk_next
    or dword [rdi-4],0x80000000     ; end of segment
.fd_blk_next:
    cmp ebp,[rsp+32]
    je .fd_tile_end
    dec ebp
    jmp .fd_blk
.fd_tile_end:
    mov dword [rdi],0xffffffff      ; end of tile
    add rdi,4
    inc r13d
    cmp r13d,r10d
    jb .fd_tile
    sfence
    ; Commit bump allocation
    mov rax,rdi
    sub rax,rbx
    add rax,63
    and rax,~63
    add [gsq_fa_used],rax
    cmp qword [gsq_fa_used],0x30000
    ja bad_shape
    mov rcx,[rsp+8]
    mov rax,[rsp+0]
    mov [gsq_fa_keys+rcx*8],rax
    mov [gsq_fa_ptrs+rcx*8],rbx
    mov byte [gsq_fa_valid+rcx],1
    mov rax,rbx
    jmp .fd_done
.fd_ret_zero:
    mov rcx,[rsp+8]
    mov rax,[rsp+0]
    mov [gsq_fa_keys+rcx*8],rax
    mov qword [gsq_fa_ptrs+rcx*8],0
    mov byte [gsq_fa_valid+rcx],1
    xor eax,eax
.fd_done:
    add rsp,80
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; Compact Stream-K reverse-order segment planner for k_flash256_qsa_sparse (n_kv >= 2052).
; Always iter_k = 576 (n_top_pool = 512, n_sel = 2051, n_res = 18432, nbatch_fa = 32).
; Emits one u32 per Stream-K block: (kb0_end << 16) | kb0_rot, terminated by 0xffffffff.
; Returns RAX = 0 (fast 1-segment unrotated path) or plan_va.
gsq_fa_plan_sparse:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,64
    ; Cache key = (1<<62) | (batch << 8) | nkv
    mov rax,0x4000000000000000
    mov ecx,[batch]
    shl ecx,8
    or ecx,[nkv]
    or rax,rcx
    mov [rsp+0],rax
    xor ecx,ecx
.fsp_find:
    cmp byte [gsq_fa_valid+rcx],0
    je .fsp_miss
    cmp rax,[gsq_fa_keys+rcx*8]
    je .fsp_hit
    inc ecx
    cmp ecx,16
    jb .fsp_find
    mov edi,gsq_fa_valid
    mov ecx,16
    xor eax,eax
    rep stosb
    mov qword [gsq_fa_used],0
    xor ecx,ecx
    jmp .fsp_miss
.fsp_hit:
    mov rax,[gsq_fa_ptrs+rcx*8]
    jmp .fsp_done
.fsp_miss:
    mov [rsp+8],rcx
    mov r8d,576                     ; iter_k = 18432 / 32
    mov r9d,[batch]
    add r9d,7
    shr r9d,3                       ; iter_j = ceil(batch / 8)
    mov r10d,r9d
    imul r10d,[nkv]                 ; ntiles_dst = iter_j * nkv
    ; should_use_stream_k: tiles_eff < 75% (max_blocks = 164)
    lea eax,[r10d+163]
    xor edx,edx
    mov edi,164
    div edi                         ; tiles_nwaves
    imul eax,12300                  ; 75 * 164 * tiles_nwaves
    imul edx,r10d,100
    cmp edx,eax
    jae .fsp_ret_zero
    mov r11d,r8d
    imul r11d,r10d                  ; nkbc = iter_k * ntiles_dst
    mov ecx,164
    cmp r11d,ecx
    cmovb ecx,r11d
    mov eax,ecx
    xor edx,edx
    div r10d
    imul eax,r10d                   ; rounded
    test eax,eax
    jz .fsp_use_raw
    mov edi,ecx
    sub edi,eax
    imul edi,100
    mov esi,eax
    mov eax,edi
    xor edx,edx
    div ecx
    cmp eax,5
    ja .fsp_use_raw
    mov ecx,esi
.fsp_use_raw:
    mov r12d,ecx                    ; nblocks
    cmp r12d,r10d
    je .fsp_ret_zero
    cmp qword [gsq_fa_used],0x2c000
    jbe .fsp_space_ok
    mov edi,gsq_fa_valid
    mov ecx,16
    xor eax,eax
    rep stosb
    mov qword [gsq_fa_used],0
    mov qword [rsp+8],0
.fsp_space_ok:
    mov rbx,[ctrl]
    add rbx,0xd0000
    add rbx,[gsq_fa_used]
    lea rdi,[rbx+r10*4]
    xor r13d,r13d                   ; tile = 0..ntiles_dst-1
.fsp_tile:
    mov rax,rdi
    sub rax,rbx
    mov [rbx+r13*4],eax
    mov r14d,r13d
    imul r14d,r8d                   ; T0
    lea r15d,[r14d+r8d]             ; T1
    lea eax,[r14d+1]
    imul rax,r12
    dec rax
    xor edx,edx
    div r11                         ; b_first
    mov [rsp+40],eax
    imul rax,r11
    xor edx,edx
    div r12                         ; kbc_tile
    mov [rsp+44],eax
    mov eax,r15d
    imul rax,r12
    dec rax
    xor edx,edx
    div r11
    mov ebp,eax                     ; b = b_last down to b_first
.fsp_blk:
    mov eax,ebp
    imul rax,r11
    xor edx,edx
    div r12
    mov ecx,eax                     ; kbc_b
    lea eax,[ebp+1]
    imul rax,r11
    xor edx,edx
    div r12                         ; kbc_stop
    cmp ecx,r14d
    cmovb ecx,r14d                  ; lo = max(T0, kbc_b)
    cmp eax,r15d
    cmova eax,r15d                  ; hi = min(T1, kbc_stop)
    cmp ecx,eax
    jae .fsp_blk_next
    sub eax,ecx                     ; len = hi - lo
    mov esi,eax
    mov eax,ecx
    sub eax,[rsp+44]
    xor edx,edx
    div r8d                         ; edx = kb0_rot
    lea eax,[edx+esi]               ; kb0_end = kb0_rot + len
    shl eax,16
    or eax,edx                      ; (kb0_end << 16) | kb0_rot
    mov [rdi],eax
    add rdi,4
.fsp_blk_next:
    cmp ebp,[rsp+40]
    je .fsp_tile_end
    dec ebp
    jmp .fsp_blk
.fsp_tile_end:
    mov dword [rdi],0xffffffff
    add rdi,4
    inc r13d
    cmp r13d,r10d
    jb .fsp_tile
    sfence
    mov rax,rdi
    sub rax,rbx
    add rax,63
    and rax,~63
    add [gsq_fa_used],rax
    cmp qword [gsq_fa_used],0x30000
    ja bad_shape
    mov rcx,[rsp+8]
    mov rax,[rsp+0]
    mov [gsq_fa_keys+rcx*8],rax
    mov [gsq_fa_ptrs+rcx*8],rbx
    mov byte [gsq_fa_valid+rcx],1
    mov rax,rbx
    jmp .fsp_done
.fsp_ret_zero:
    mov rcx,[rsp+8]
    mov rax,[rsp+0]
    mov [gsq_fa_keys+rcx*8],rax
    mov qword [gsq_fa_ptrs+rcx*8],0
    mov byte [gsq_fa_valid+rcx],1
    xor eax,eax
.fsp_done:
    add rsp,64
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
