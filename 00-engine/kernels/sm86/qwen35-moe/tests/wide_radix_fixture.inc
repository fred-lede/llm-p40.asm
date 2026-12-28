section .bss
alignb 1024
copy_pool: resb 1024
test_tables: resb SLOT_MAX*40*4096
shared_tail: resq 2

section .text
test_table_alloc:
    imul eax,[slot_current],40*4096
    add eax,test_tables
    ret

test_block_alloc:
    mov rax,[kv_nfree]
    inc rax
    shl rax,23
    ret

; Two prompts end one token before a page boundary, at 255 and 1279.
test_shared_tail:
    call kv_setup
    mov rax,[kv_table+rbx*8]
    add rax,3*4096
    mov edi,state_ptrs+3*16
    mov ecx,10
.layer:
    mov [rdi],rax
    add rax,2048
    mov [rdi+8],rax
    add rax,4*4096-2048
    add edi,4*16
    loop .layer
    cmp qword [qmd_pool],0
    jne .ready
    mov qword [qmd_pool],copy_pool
    mov edi,32
    call kv_reserve_pool
.ready:
    mov r15d,ebx
    and r15d,1
    imul edi,r15d,1024
    add edi,255+16
    call radix_admit
    jc usage_error
    imul edi,r15d,1024
    call radix_cover
    mov rax,[shared_tail+r15*8]
    test rax,rax
    jnz .bind
    call radix_pop
    inc dword [rax+kpage.refs]       ; cache pin
    mov [shared_tail+r15*8],rax
.bind:
    mov r13d,ebx
    mov r14,[kv_used+rbx*8]
    call radix_bind
    inc qword [kv_used+rbx*8]
    imul eax,r15d,1024
    add eax,255
    ret

; Sample the writable K/V row from each submitted descriptor.
test_capture_pages:
    mov rsi,[rbx+0x260+72]
    mov ecx,[rbx+52]
    cmp ecx,4
    ja usage_error
    push rdi
    sub rdi,128
.row:
    mov rax,[rsi]
    mov eax,[rax+4]
    stosd
    mov edx,eax
    shr edx,8
    mov rax,[rsi+16]
    mov rax,[rax+rdx*8]
    stosq
    mov rax,[rsi+24]
    mov rax,[rax+rdx*8]
    stosq
    add rsi,64
    loop .row
    pop rdi
    ret
