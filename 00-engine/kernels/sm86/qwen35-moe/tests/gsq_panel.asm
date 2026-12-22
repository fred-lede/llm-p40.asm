; Test-only, fixed-length greedy timing. The reference's --panel16 writes
; the same <QQ16I record: prompt+first ID ns, next 15 IDs ns, all 16 IDs.
%define _start engine_start
%include "main.asm"
%undef _start
section .bss
alignb 8
ttft_ns: resq 1
decode_ns: resq 1
out_ids: resd 16
out_count: resq 1
section .text
global _start
_start:
    cmp qword [rsp],5
    je .init
    cmp qword [rsp],6
    jne usage_error
    mov rax,[rsp+48]
    cmp dword [rax],'ppl'
    jne usage_error
.init:
    mov qword [max_seq],4096
    mov byte [use_imma],1
    mov byte [kv_half],1
    mov byte [mtp_disabled],1
    mov rdi,[rsp+16]
    call gg_open
    mov rdi,[rsp+24]
    call gg_open_ple
    call graph_init
    call tokenizer_init
    mov rdi,[rsp+32]
    call read_ids
    cmp qword [processed],512
    ja usage_error
    mov rdi,[rsp+40]
    call number
    cmp eax,64
    jae usage_error
    mov edi,eax
    call device_init
    call init_sampling
    call graph_alloc
    cmp qword [rsp],6
    je score
    call measure
    call clear_state
    call measure
    mov edi,1
    lea rsi,[ttft_ns]
    mov edx,80
    call sys_write_all
    jmp success
; Optional final argument "ppl": condition on 16 input IDs, then force each
; target. Emit one full FP32 logit row for each ID at index 16 through N-1.
score:
    cmp qword [processed],16
    jbe usage_error
    mov qword [out_count],16
    lea rsi,[text_ids]
    mov edx,16
.next:
    call forward
    call project_head
    call flush_graph
    mov rdi,[stage]
    mov rsi,[logits]
    mov rdx,[vocab]
    shl rdx,2
    call gpu_dma_copy
    mov edi,1
    mov rsi,[stage]
    mov rdx,[vocab]
    shl rdx,2
    call sys_write_all
    mov rax,[out_count]
    lea rsi,[text_ids+rax*4]
    mov edx,1
    inc rax
    mov [out_count],rax
    cmp rax,[processed]
    jb .next
    jmp success
measure:
    call sys_clock_ns
    mov [timer],rax
    lea rsi,[text_ids]
    mov rdx,[processed]
    call prefill_ids
    call greedy_head
    mov [out_ids],eax
    call sys_clock_ns
    mov rdx,rax
    sub rax,[timer]
    mov [ttft_ns],rax
    mov [timer],rdx
    mov qword [out_count],1
.step:
    mov rcx,[out_count]
    mov edi,[out_ids+rcx*4-4]
    call decode_step_and_head
    mov rcx,[out_count]
    mov [out_ids+rcx*4],eax
    inc qword [out_count]
    cmp qword [out_count],16
    jb .step
    call sys_clock_ns
    sub rax,[timer]
    mov [decode_ns],rax
    ret
