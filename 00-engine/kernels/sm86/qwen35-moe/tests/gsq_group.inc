; Compare the actual grouped projections with the indexed DP4A path,
; including short tails and a group that fills the whole slot bucket.
; Stage is an idle 16 MiB mapped window. Keep both outputs disjoint.
%ifndef GSQ_MMQ
%error "group probe requires -DGSQ_MMQ"
%endif
    lea r13,[layers]
    mov ecx,40
.find_iq:
    mov rax,[r13+EG]
    mov rdx,[r13+EU]
    mov rsi,[r13+ED]
    cmp dword [rax+tensor.type],21
    jne .next_iq
    cmp dword [rdx+tensor.type],21
    jne .next_iq
    cmp dword [rsi+tensor.type],21
    je .ready
.next_iq:
    add r13,320
    dec ecx
    jnz .find_iq
    jmp bad_shape
.ready:
    mov rdi,[stage]
    mov [sids],rdi
    lea rax,[rdi+512]
    mov [sprob],rax
    lea rax,[rdi+1024]
    mov [s_sorted_tok],rax
    lea rax,[rdi+2048]
    mov [s_sorted_slot],rax
    lea rax,[rdi+32768]
    mov [sx_norm],rax
    lea rax,[rdi+0x40000]
    mov [sgate],rax
    lea rax,[rdi+0x200000]
    mov [s_moe_out],rax
    xor ecx,ecx
.slots:
    ; Rank zero always hits expert 255. Others alternate singletons
    ; with repeated IDs in the same and different ballots.
    mov eax,ecx
    and eax,7
    mov edx,255
    test eax,eax
    jz .write_id
    mov edx,ecx
    and edx,31
    cmp eax,4
    cmovae edx,ecx
    cmp eax,4
    jb .write_id
    add edx,32
.write_id:
    mov [rdi+rcx*4],edx
    inc eax
    cvtsi2ss xmm0,eax
    mulss xmm0,[probe_scale]
    movss [rdi+rcx*4+512],xmm0
    inc ecx
    cmp ecx,128
    jb .slots
    xor ecx,ecx
.input:
    imul eax,ecx,17
    mov edx,ecx
    shr edx,11
    add eax,edx
    and eax,127
    sub eax,63
    cvtsi2ss xmm0,eax
    mulss xmm0,[probe_scale]
    movss [rdi+rcx*4+32768],xmm0
    inc ecx
    cmp ecx,16*2048
    jb .input
    sfence
    mov byte [gsq_force_mmq],1
    mov qword [batch],2
.case:
    call gsq_can_group
    test eax,eax
    jz bad_shape
    mov rax,[stage]
    add rax,0x80000
    mov [sup],rax
    add rax,0x40000
    mov [sx],rax
    mov rdx,[r13+EG]
    WEIGHT_VA 80,[r13+EU]
    mov rsi,[sx_norm]
    mov ecx,2048
    call gsq_expert_input
    mov r10,rsi
    GEMV [r13+EG],r10,[sup],[topk],1,1,expert_gate_up_types
    ARG 10,[sprob]
    mov rdx,[r13+ED]
    mov rsi,[sup]
    mov ecx,4096
    call gsq_expert_input
    mov r10,rsi
    GEMV [r13+ED],r10,[sx],[topk],[topk],1,expert_down_types
    mov rax,[stage]
    add rax,0x100000
    mov [sup],rax
    add rax,0x40000
    mov [sx],rax
    call gsq_bucket
    call gsq_group_gu
    call gsq_group_down
    call flush_graph
    mov rdi,[sup]
    lea rsi,[rdi-0x80000]
    imul ecx,[batch],4096
    repe cmpsd
    jne bad_shape
    mov rdi,[sx]
    lea rsi,[rdi-0x80000]
    imul ecx,[batch],2048
    repe cmpsd
    jne bad_shape
    cmp qword [batch],16
    je success
    inc qword [batch]
    jmp .case
