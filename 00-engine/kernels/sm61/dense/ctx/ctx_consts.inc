; ============================================================================
; ctx/ctx_consts.inc - BAR0 MMIO register offsets for the gf100_grctx
;                     context build (GP102 / P40, SM61)
; Pure NASM %define constants, included from ../nvrm_consts.inc.
; Offsets are BAR0-relative MMIO offsets (not CPU virtual addresses).
; Source: docs/superpowers/plans/2026-12-26-nouveau-gf100-grctx.md Task 2,
;         docs/superpowers/specs/2026-12-26-nouveau-gf100-grctx-design.md.
; Status: offline constants only -- no hardware access. Hardware behaviour
;         of these registers is unconfirmed (see ctx/RESEARCH.md verdict:
;         unknown); do not treat these values as hardware-verified.
; ============================================================================

; --- Power / reset ---
; FE_PWR_MODE_FORCE_ON: force the engine power mode on (set bit 31), then
; poll until PENDING clears (Task 3 ctx_init).
%define CTX_PWR_MODE_FORCE_ON          0x404170

; --- Context buffer / bundle / pagepool ---
; SCC RAM init: write 1 to enable the SCC RAM (Task 3 ctx_init).
%define CTX_SCC_RAM                    0x40802c
; Bundle (context buffer) parameters, low / high halves.
%define CTX_BUNDLE_LO                   0x408004
%define CTX_BUNDLE_HI                   0x408008
; Pagepool parameters, low / high halves.
%define CTX_PAGEPOOL_LO                 0x40800c
%define CTX_PAGEPOOL_HI                 0x408010
; Reserved size for the context buffer (CB).
%define CTX_CB_RESERVED                 0x80000

; --- Channel current / FECS bind ---
; Channel address: make the channel current (FECS/FUC binding).
%define CTX_CHAN_ADDR                   0x409500
; Channel start bit: start the bound channel.
%define CTX_CHAN_START                  0x409504
; Channel status: poll for the channel to become current.
%define CTX_CHAN_STATUS                 0x409800
; FECS bind: bind the channel to the FECS.
%define CTX_FECS_BIND                   0x409840

; --- Context switch / unload ---
; Context-switch interrupt: trigger value written here (0x100) by Task 3.
%define CTX_CTXSW_INT                   0x409000
; Unload status: poll while unloading the context.
%define CTX_UNLOAD_STATUS               0x409b00
; Unload control: clear bit 31 to trigger unload.
%define CTX_UNLOAD_CTRL                 0x409b04

; --- Instance block ---
; Instance-block context pointer, low / high halves (inst+0x0210 / 0x0214).
%define CTX_INST_PTR_LO                 0x0210
%define CTX_INST_PTR_HI                 0x0214
