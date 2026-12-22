#!/usr/bin/env python3
"""SM61 (GP102 / Tesla P40) SASS instruction codec — generated artifact.

FORMS and CONSTS were solved 1:1 against the nvdisasm -b SM61
--print-instruction-encoding corpus recorded in
00-engine/kernels/sm61/RESEARCH.md §3 (oracle commands in §6). Every word
round-trips: decode(word).text() re-assembles to the identical 64-bit word.
BRA targets are pc-relative: target = pc + 8 + sext24((word >> 20) & 0xffffff)
(RESEARCH.md §3, hardware-verified). Control words are opaque.
Interface mirrors kepler.py so sass.py can branch on arch == "SM61".
"""
from dataclasses import dataclass
import re
import struct
import subprocess
import tempfile
from pathlib import Path

WORD = (1 << 64) - 1

SPECIAL = {"SR_LANEID": 0x00, "SR_VIRT": 0x02, "SR_TID.X": 0x21, "SR_TID.Y": 0x22,
           "SR_TID.Z": 0x23, "SR_CTAID.X": 0x25, "SR_CTAID.Y": 0x26, "SR_CTAID.Z": 0x27}
_SPECIAL_NAME = {v: k for k, v in SPECIAL.items()}

SUBS = {  # shape -> ordered subkind list
    "reg": ["reg"], "pred": ["pred"], "npred": ["pred"], "special": ["special"],
    "cbuf": ["cbufbank", "cbufoff"], "mem": ["mem"], "mem+": ["mem", "memoff"],
    "sb": ["sb"], "int": ["int"], "float": ["float16", "float32", "float20"],
}


@dataclass(frozen=True)
class Form:
    name: str
    regex: str
    fixed: int
    base: int
    spec: tuple          # ((slot, sub, pos, width), ...)
    guard: tuple | None  # (pos, width)
    slotmods: tuple      # ((prefix, suffix), ...)
    shape: tuple         # operand shape per slot
    pcrel: bool = False


FORMS = [
    Form(name='LDG.E', regex='LDG\\.E\\s*(?P<o0>R\\d+|RZ)\\s*,\\s*\\[(?P<o1>R\\d+|RZ)\\]\\s*$', fixed=18446744073709486080, base=17209415260462055424, spec=((0, 'reg', 0, 8), (1, 'mem', 8, 8)), guard=None, slotmods=(('', ''), ('', '')), shape=('reg', 'mem'), pcrel=False),
    Form(name='STG.E.64', regex='STG\\.E\\.64\\s*\\[(?P<o0>R\\d+|RZ)\\]\\s*,\\s*(?P<o1>R\\d+|RZ)\\s*$', fixed=18446744073709486080, base=17211948535252451328, spec=((0, 'mem', 8, 8), (1, 'reg', 0, 8)), guard=None, slotmods=(('', ''), ('', '')), shape=('mem', 'reg'), pcrel=False),
    Form(name='STG.E', regex='STG\\.E\\s*\\[(?P<o0>R\\d+|RZ)\\]\\s*,\\s*(?P<o1>R\\d+|RZ)\\s*$', fixed=18446744073709486080, base=17211667060275740672, spec=((0, 'mem', 8, 8), (1, 'reg', 0, 8)), guard=None, slotmods=(('', ''), ('', '')), shape=('mem', 'reg'), pcrel=False),
    Form(name='MOV', regex='MOV\\s*(?P<o0>R\\d+|RZ)\\s*,\\s*(?P<o1>R\\d+|RZ)\\.reuse\\s*$', fixed=18446744073442164480, base=6672091094287056896, spec=((0, 'reg', 0, 8), (1, 'reg', 20, 8)), guard=None, slotmods=(('', ''), ('', '.reuse')), shape=('reg', 'reg'), pcrel=False),
    Form(name='STS', regex='STS\\s*\\[(?P<o0>R\\d+|RZ)\\]\\s*,\\s*(?P<o1>R\\d+|RZ)\\s*$', fixed=18446744073709486080, base=17247660672922615808, spec=((0, 'mem', 8, 8), (1, 'reg', 0, 8)), guard=None, slotmods=(('', ''), ('', '')), shape=('mem', 'reg'), pcrel=False),
    Form(name='STS.128', regex='STS\\.128\\s*\\[(?P<o0>R\\d+|RZ)\\]\\s*,\\s*(?P<o1>R\\d+|RZ)\\s*$', fixed=18446744073709486080, base=17248223622876037120, spec=((0, 'mem', 8, 8), (1, 'reg', 0, 8)), guard=None, slotmods=(('', ''), ('', '')), shape=('mem', 'reg'), pcrel=False),
    Form(name='S2R', regex='S2R\\s*(?P<o0>R\\d+|RZ)\\s*,\\s*(?P<o1>SR_[A-Z_.0-9]+)\\s*$', fixed=18446744073442164480, base=17350117564445294592, spec=((0, 'reg', 0, 8), (1, 'special', 20, 8)), guard=None, slotmods=(('', ''), ('', '')), shape=('reg', 'special'), pcrel=False),
    Form(name='IADD.X', regex='IADD\\.X\\s*(?P<o0>R\\d+|RZ)\\s*,\\s*(?P<o1>R\\d+|RZ)\\s*,\\s*c\\[0x(?P<o2a>[0-9a-f]+)\\]\\[0x(?P<o2b>[0-9a-f]+)\\]\\s*$', fixed=18446744071696220160, base=5480889542688309248, spec=((0, 'reg', 0, 8), (1, 'reg', 8, 8), (2, 'cbufbank', 27, 4)), guard=None, slotmods=(('', ''), ('', ''), ('', '')), shape=('reg', 'reg', 'cbuf'), pcrel=False),
    Form(name='MOV', regex='MOV\\s*(?P<o0>R\\d+|RZ)\\s*,\\s*c\\[0x(?P<o1a>[0-9a-f]+)\\]\\[0x(?P<o1b>[0-9a-f]+)\\]\\s*$', fixed=18446744069415628800, base=5519169589680209920, spec=((0, 'reg', 0, 8), (1, 'cbufbank', 8, 4), (1, 'cbufoff', 20, 12)), guard=None, slotmods=(('', ''), ('', '')), shape=('reg', 'cbuf'), pcrel=False),
    Form(name='LDG.E', regex='LDG\\.E\\s*(?P<o0>R\\d+|RZ)\\s*,\\s*\\[(?P<o1a>R\\d+|RZ)(?:\\+0x(?P<o1b>[0-9a-f]+))?\\]\\s*$', fixed=18446744069415567360, base=17209415260462055424, spec=((0, 'reg', 0, 8), (1, 'mem', 8, 8), (1, 'memoff', 20, 12)), guard=None, slotmods=(('', ''), ('', '')), shape=('reg', 'mem+'), pcrel=False),
    Form(name='STG.E.64', regex='STG\\.E\\.64\\s*\\[(?P<o0a>R\\d+|RZ)(?:\\+0x(?P<o0b>[0-9a-f]+))?\\]\\s*,\\s*(?P<o1>R\\d+|RZ)\\s*$', fixed=18446744069415567360, base=17211948535252451328, spec=((0, 'mem', 8, 8), (0, 'memoff', 20, 12), (1, 'reg', 0, 8)), guard=None, slotmods=(('', ''), ('', '')), shape=('mem+', 'reg'), pcrel=False),
    Form(name='STG.E', regex='STG\\.E\\s*\\[(?P<o0a>R\\d+|RZ)(?:\\+0x(?P<o0b>[0-9a-f]+))?\\]\\s*,\\s*(?P<o1>R\\d+|RZ)\\s*$', fixed=18446744069415567360, base=17211667060275740672, spec=((0, 'mem', 8, 8), (0, 'memoff', 20, 12), (1, 'reg', 0, 8)), guard=None, slotmods=(('', ''), ('', '')), shape=('mem+', 'reg'), pcrel=False),
    Form(name='STG.E.U16', regex='STG\\.E\\.U16\\s*\\[(?P<o0a>R\\d+|RZ)(?:\\+0x(?P<o0b>[0-9a-f]+))?\\]\\s*,\\s*(?P<o1>R\\d+|RZ)\\s*$', fixed=18446744069415567360, base=17211104110322319360, spec=((0, 'mem', 8, 8), (0, 'memoff', 20, 12), (1, 'reg', 0, 8)), guard=None, slotmods=(('', ''), ('', '')), shape=('mem+', 'reg'), pcrel=False),
    Form(name='SEL', regex='SEL\\s*(?P<o0>R\\d+|RZ)\\s*,\\s*(?P<o1>R\\d+|RZ)\\.reuse\\s*,\\s*(?P<o2>R\\d+|RZ)\\.reuse\\s*,\\s*(?P<o3>!?P(?:T|[0-6]))\\s*$', fixed=18446735827104890880, base=6674334647763533824, spec=((0, 'reg', 0, 8), (1, 'reg', 8, 8), (2, 'reg', 20, 8), (3, 'pred', 39, 4)), guard=None, slotmods=(('', ''), ('', '.reuse'), ('', '.reuse'), ('', '')), shape=('reg', 'reg', 'reg', 'npred'), pcrel=False),
    Form(name='IADD3.RS', regex='IADD3\\.RS\\s*(?P<o0>R\\d+|RZ)\\s*,\\s*(?P<o1>R\\d+|RZ)\\s*,\\s*(?P<o2>R\\d+|RZ)\\s*,\\s*(?P<o3>R\\d+|RZ)\\s*$', fixed=18446603885709557760, base=6683341984457228288, spec=((0, 'reg', 0, 8), (1, 'reg', 8, 8), (2, 'reg', 20, 8), (3, 'reg', 39, 8)), guard=None, slotmods=(('', ''), ('', ''), ('', ''), ('', '')), shape=('reg', 'reg', 'reg', 'reg'), pcrel=False),
    Form(name='XMAD.PSL.CBCC', regex='XMAD\\.PSL\\.CBCC\\s*(?P<o0>R\\d+|RZ)\\s*,\\s*(?P<o1>R\\d+|RZ)\\.H1\\s*,\\s*(?P<o2>R\\d+|RZ)\\.H1\\s*,\\s*(?P<o3>R\\d+|RZ)\\s*$', fixed=18446603885709557760, base=6570751959413227520, spec=((0, 'reg', 0, 8), (1, 'reg', 8, 8), (2, 'reg', 20, 8), (3, 'reg', 39, 8)), guard=None, slotmods=(('', ''), ('', '.H1'), ('', '.H1'), ('', '')), shape=('reg', 'reg', 'reg', 'reg'), pcrel=False),
    Form(name='BRA', regex='BRA\\s*(?P<o0>[+-]?0x[0-9a-f]+)\\s*$', fixed=18442240474083229695, base=16303030651081654287, spec=((0, 'int', 20, 32),), guard=None, slotmods=(('', ''),), shape=('int',), pcrel=True),
    Form(name='SEL', regex='SEL\\s*(?P<o0>R\\d+|RZ)\\s*,\\s*(?P<o1>R\\d+|RZ)\\s*,\\s*(?P<o2>[+-]?0x[0-9a-f]+)\\s*,\\s*(?P<o3>!?P(?:T|[0-6]))\\s*$', fixed=18446735758653849600, base=4080261262398128128, spec=((0, 'reg', 0, 8), (1, 'reg', 8, 8), (2, 'int', 20, 16), (3, 'pred', 39, 4)), guard=None, slotmods=(('', ''), ('', ''), ('', ''), ('', '')), shape=('reg', 'reg', 'int', 'npred'), pcrel=False),
    Form(name='FMUL', regex='(?:@(?P<gn>!)?(?P<gp>P(?:T|[0-6]))\\s+)?FMUL\\s*(?P<o0>R\\d+|RZ)\\s*,\\s*(?P<o1>R\\d+|RZ)\\s*,\\s*(?P<o2>-?\\d+(?:\\.\\d+)?(?:[eE][+-]?\\d+)?)\\s*$', fixed=18446742974213652480, base=4064498663701872640, spec=((0, 'reg', 0, 8), (1, 'reg', 8, 8), (2, 'float16', 24, 16)), guard=(16, 4), slotmods=(('', ''), ('', ''), ('', '')), shape=('reg', 'reg', 'float'), pcrel=False),
    Form(name='MOV32I', regex='MOV32I\\s*(?P<o0>R\\d+|RZ)\\s*,\\s*(?P<o1>[+-]?0x[0-9a-f]+)\\s*$', fixed=18442240474083229440, base=72057594038448128, spec=((0, 'reg', 0, 8), (1, 'int', 20, 32)), guard=None, slotmods=(('', ''), ('', '')), shape=('reg', 'int'), pcrel=False),
    Form(name='SHL', regex='SHL\\s*(?P<o0>R\\d+|RZ)\\s*,\\s*(?P<o1>R\\d+|RZ)\\.reuse\\s*,\\s*(?P<o2>[+-]?0x[0-9a-f]+)\\s*$', fixed=18446726481524490240, base=4055491464447590400, spec=((0, 'reg', 0, 8), (1, 'reg', 8, 8), (2, 'int', 20, 24)), guard=None, slotmods=(('', ''), ('', '.reuse'), ('', '')), shape=('reg', 'reg', 'int'), pcrel=False)
]
_FORM_RE = [re.compile(f.regex) for f in FORMS]

CONSTS = [
    (2022116232705541124, 'IADD32I R4.CC, R4, 0xf'),
    (3639472823258775552, 'FFMA R0, R0, 2, -R2'),
    (3941779694877605895, 'FSETP.GT.AND P0, PT, R0.reuse, 1, PT'),
    (3944594174061772943, 'FSETP.GEU.AND P1, PT, |R0|.reuse, 1.175494350822287508e-38, PT'),
    (4055491464451784708, 'SHL R4, R0, 0x4'),
    (4059995336805384196, 'FADD R4, R0.reuse, 1'),
    (4062250984909766664, 'FMNMX R8, R0.reuse, 1, PT'),
    (4062255382956277767, 'FMNMX R7, R0.reuse, 1, !PT'),
    (4132052930843312133, 'FADD R5, R0.reuse, -1'),
    (5481021484082598932, 'IADD R20.CC, R20, c[0x0][0x140]'),
    (5521413177516425225, 'SEL R9, R0, c[0x2][0x0], P0'),
    (5620632522693476361, 'XMAD R9, R0.reuse, c[0x0] [0x8], RZ'),
    (5697193716358774794, 'XMAD.MRG R10, R0.reuse, c[0x0] [0x8].H1, RZ'),
    (5800636320055758093, 'MUFU.EX2 R13, R13'),
    (5800636320056803343, 'MUFU.LG2 R15, R0'),
    (5800636320057851916, 'MUFU.RCP R12, R0'),
    (5800636320058900491, 'MUFU.RSQ R11, R0'),
    (5800636320062046224, 'MUFU.SQRT R16, R0'),
    (5814147118935772928, 'NOP'),
    (5825691441271603455, 'VOTE.ANY P0, PT'),
    (5825728274911133951, 'VOTE.ANY P1, !P2'),
    (6041726269035843335, 'IDP.4A.U8.S8 R7, R15, c[0x2][0x0], R12'),
    (6050736732491940889, 'IDP.4A.U8.S8 R25, R4, R25, R18'),
    (6557250953082766355, 'XMAD R19, R4, R25, R18'),
    (6557381245210657806, 'XMAD R14, R4.reuse, R25.reuse, RZ'),
    (6557381279570396181, 'XMAD R21, R4.reuse, R25.H1.reuse, RZ'),
    (6557381417009349649, 'XMAD.MRG R17, R4.reuse, R25.H1.reuse, RZ'),
    (6557944229523817494, 'XMAD.U16.S16 R22, R4, R25.H1, RZ'),
    (6566388478825137152, 'XMAD R0, R4.H1, R25.H1, RZ'),
    (6568507753127937026, 'XMAD.CHI R2, R4.H1.reuse, R25.reuse, R14'),
    (6568789228104647706, 'XMAD.S16.U16.CHI R26, R4.H1, R25, R14'),
    (6570480311347905563, 'XMAD.S16.S16.CSFU R27, R4.H1, R25.H1, R18'),
    (6570762404791518234, 'XMAD.PSL.CBCC R26, R4.H1.reuse, R17.H1, R19'),
    (6587362728276853791, 'ISETP.NE.AND P3, PT, R4, R25, PT'),
    (6587644203253564439, 'ISETP.GE.U32.AND P2, PT, R4.reuse, R25.reuse, PT'),
    (6587925678230275079, 'ISETP.GE.AND P0, PT, R4.reuse, R25.reuse, PT'),
    (6611297996894569500, 'PRMT R28, R4.reuse, R18, R25'),
    (6631550451307708432, 'POPC R16, R4'),
    (6633802251121395460, 'IADD R4, R7, R4'),
    (6633802251143414794, 'IADD R10, R4.reuse, R25.reuse'),
    (6634083726120125451, 'IADD R11, R4.reuse, -R25.reuse'),
    (6640557650584470535, 'SHR.U32 R7, R4, R25'),
    (6640839125561181192, 'SHR R8, R4.reuse, R25.reuse'),
    (6649283374862500873, 'LOP.AND R9, R4, R25'),
    (6649285573885756428, 'LOP.OR R12, R4.reuse, R25.reuse'),
    (6649287772909011981, 'LOP.XOR R13, R4.reuse, R25.reuse'),
    (6649564849839211526, 'SHL R6, R4.reuse, R25.reuse'),
    (6669831597891977229, 'RRO.EX2 R13, R0'),
    (6672091094295445515, 'MOV R11, R8'),
    (6674334647789749262, 'SEL R14, R4.reuse, R25.reuse, P0'),
    (6676586447582464256, 'F2F.F16.F32 R0, R5'),
    (6676588096844662296, 'F2F.F32.F16.RZ R24, R0'),
    (6678839896663595543, 'F2I.S32.F32.TRUNC R23, R5'),
    (6681090047208794629, 'I2F.F32.S32 R5, R4'),
    (6683344595801540100, 'IADD3 R4, R6, R4, R5'),
    (6706141320672904452, 'HADD2 R4, R5.H0_H0.reuse, R4.H0_H0'),
    (8647193017478219013, 'HMUL2 R5, R5.H0_H0, 1, 1'),
    (8791308205554074880, 'HADD2 R0, R5.H0_H0.reuse, 1, 1'),
    (16357073846610100239, 'EXIT'),
    (17208289360555213312, 'LDG.E.U8 R0, [R2]'),
    (17208852310508634632, 'LDG.E.U16 R8, [R2]'),
    (17210259685392187908, 'LDG.E.U.128 R4, [R2]'),
    (17210541160368898560, 'STG.E.U8 [R2], R0'),
    (17211104110322319880, 'STG.E.U16 [R2], R8'),
    (17212230010229162500, 'STG.E.128 [R2], R4'),
    (17212230010237551624, 'STG.E.128 [R4+0x8], R8'),
    (17228239432642397700, 'SHFL.IDX PT, R4, R6, R0, 0x1f'),
    (17228239433988769285, 'SHFL.UP PT, R5, R6, 0x4, 0x1f'),
    (17228239436133107200, 'SHFL.BFLY PT, R0, R6, 0x1, 0x1f'),
    (17243174665481291264, 'LDS.U.32 R0, [R6]'),
    (17243174665493873668, 'LDS.U.32 R4, [R4+0xc]'),
    (17243737615434712324, 'LDS.U.128 R4, [R5]'),
    (17264549171525255168, 'MEMBAR.CTA'),
    (17341140601760317440, 'BAR.SYNC 0x0'),
    (17361376564387184640, 'DEPBAR.LE SB5, 0x1')
]
_CONST_BY_WORD = {w: t for w, t in CONSTS}
_CONST_BY_TEXT = {t: w for w, t in CONSTS}


def _sext24(v):
    v &= 0xffffff
    return v - (1 << 24) if v & 0x800000 else v


def _fmt_reg(v):
    return "RZ" if v == 255 else "R%d" % v


def _fmt_float(f):
    if f == int(f) and abs(f) < 2 ** 31:
        return str(int(f))
    return repr(f)


def _fmt_sub(sh, sub, v):
    if sub == "reg" or sub == "mem":
        return _fmt_reg(v)
    if sub == "pred":
        neg = sh == "npred" and bool(v & 8)
        n = (v & 7) if sh == "npred" else v
        s = "PT" if n == 7 else "P%d" % n
        return ("!" + s) if neg else s
    if sub == "special":
        return _SPECIAL_NAME[v]
    if sub == "cbufbank":
        return "0x%x" % v
    if sub == "cbufoff":
        return "0x%x" % (v * 4)
    if sub == "memoff":
        return "0x%x" % v
    if sub == "sb":
        return "SB%d" % v
    if sub == "int":
        return "0x%x" % v
    if sub == "float16":
        # nvdisasm renders SM61 16-bit immediates as f32 with the field as
        # the HIGH half (RESEARCH.md §3: 0x4B80 -> 16777216).
        return _fmt_float(struct.unpack("<f", struct.pack("<I", (v & 0xffff) << 16))[0])
    if sub == "float20":
        return _fmt_float(struct.unpack("<f", struct.pack("<I", (v & 0xfffff) << 12))[0])
    if sub == "float32":
        return _fmt_float(struct.unpack("<f", struct.pack("<I", v & 0xffffffff))[0])
    raise KeyError(sub)


def _fmt_guard(v):
    n = v & 7
    return "@" + ("!" if v & 8 else "") + ("PT" if n == 7 else "P%d" % n)


def _parse_reg(tok):
    return 255 if tok == "RZ" else int(tok[1:])


def _f32bits(tok):
    return struct.unpack("<I", struct.pack("<f", float(tok)))[0]


def _parse_sub(sub, tok):
    if sub in ("reg", "mem"):
        return _parse_reg(tok)
    if sub == "pred":
        return 7 if tok == "PT" else int(tok[1:])
    if sub == "special":
        return SPECIAL[tok]
    if sub == "cbufbank":
        return int(tok, 16)
    if sub == "cbufoff":
        return int(tok, 16) // 4
    if sub == "memoff":
        return int(tok, 16) if tok else 0
    if sub == "sb":
        return int(tok[2:])
    if sub == "int":
        return int(tok, 16)
    if sub == "float16":
        return _f32bits(tok) >> 16
    if sub == "float20":
        return _f32bits(tok) >> 12
    if sub == "float32":
        return _f32bits(tok)
    raise KeyError(sub)


@dataclass
class Instruction:
    pc: int
    word: int
    form: Form | None
    const_text: str | None
    values: dict
    guard_v: int | None

    def text(self, arch="SM61"):
        if self.const_text is not None:
            return self.const_text
        if self.form is None:
            return ".ctrl 0x%016x" % self.word
        f = self.form
        parts = []
        if f.guard is not None and self.guard_v is not None:
            parts.append(_fmt_guard(self.guard_v))
        parts.append(f.name)
        ops = []
        vals = {}
        for slot, sub, pos, width in f.spec:
            vals[(slot, sub)] = self.values[(slot, sub)]
        byslot = {}
        for slot, sub, pos, width in f.spec:
            byslot.setdefault(slot, []).append((sub, pos, width))
        for slot, sh in enumerate(f.shape):
            pre, suf = f.slotmods[slot]
            entries = byslot.get(slot, [])
            if sh == "cbuf":
                off = vals.get((slot, "cbufoff"))
                if off is None:
                    off = (f.base >> 20) & 0xfff  # constant offset baked into base
                body = "c[0x%x][0x%x]" % (vals[(slot, "cbufbank")], off * 4)
            elif sh == "mem":
                body = "[%s]" % _fmt_reg(vals[(slot, "mem")])
            elif sh == "mem+":
                off = vals.get((slot, "memoff"), 0)
                body = "[%s+0x%x]" % (_fmt_reg(vals[(slot, "mem")]), off) if off \
                    else "[%s]" % _fmt_reg(vals[(slot, "mem")])
            else:
                sub = entries[0][0]
                body = _fmt_sub(sh, sub, vals[(slot, sub)])
            ops.append(pre + body + suf)
        if f.pcrel and ops:
            ops[0] = "0x%x" % (self.pc + 8 + _sext24(self.values[(0, "int")]))
        return " ".join(parts) + (" " + ", ".join(ops) if ops else "")


def decode(word, pc=0):
    """Decode one 64-bit word. pc is only needed for BRA target rendering."""
    t = _CONST_BY_WORD.get(word)
    if t is not None:
        return Instruction(pc, word, None, t, {}, None)
    for f, rx in zip(FORMS, _FORM_RE):
        if word & f.fixed == f.base:
            values = {(s, sub): (word >> pos) & ((1 << width) - 1)
                      for s, sub, pos, width in f.spec}
            gv = None
            if f.guard is not None:
                pos, width = f.guard
                gv = (word >> pos) & ((1 << width) - 1)
            return Instruction(pc, word, f, None, values, gv)
    return Instruction(pc, word, None, None, {}, None)


def encode_line(line, pc=0):
    """Assemble one nvdisasm-style text line to its 64-bit word."""
    line = line.strip()
    if not line:
        return None
    if line.startswith(".ctrl"):
        return int(line.split()[1], 16)
    w = _CONST_BY_TEXT.get(line)
    if w is not None:
        return w
    for f, rx in zip(FORMS, _FORM_RE):
        m = rx.match(line)
        if m is None:
            continue
        gd = m.groupdict()
        byslot = {}
        for slot, sub, pos, width in f.spec:
            byslot.setdefault(slot, []).append((sub, pos, width))
        vals = {}
        for slot, sh in enumerate(f.shape):
            entries = byslot.get(slot, [])
            if sh in ("cbuf", "mem+"):
                a, b = gd.get("o%da" % slot), gd.get("o%db" % slot)
                if a is None:
                    vals = None
                    break
                if sh == "cbuf" and not any(s == "cbufoff" for s, _, _ in entries):
                    # constant offset baked into base: verify against base bits
                    if int(b, 16) // 4 != (f.base >> 20) & 0xfff:
                        vals = None
                        break
                    vals[(slot, "cbufbank")] = int(a, 16)
                if sh == "cbuf":
                    vals[(slot, "cbufbank")] = int(a, 16)
                    vals[(slot, "cbufoff")] = int(b, 16) // 4
                else:  # mem+
                    vals[(slot, entries[0][0])] = _parse_reg(a)
                    vals[(slot, entries[1][0])] = int(b, 16) if b else 0
            elif len(entries) == 1:
                sub = entries[0][0]
                tok = gd.get("o%d" % slot)
                if tok is None:
                    vals = None
                    break
                if sh == "npred":
                    neg = tok.startswith("!")
                    vals[(slot, sub)] = _parse_sub("pred", tok.lstrip("!")) | (8 if neg else 0)
                else:
                    vals[(slot, sub)] = _parse_sub(sub, tok)
        if vals is None:
            continue
        word = f.base
        if f.guard is not None:
            pos, width = f.guard
            gp, gn = gd.get("gp"), gd.get("gn")
            if gp is None:
                continue
            v = (7 if gp == "PT" else int(gp[1:])) | (8 if gn else 0)
            word |= (v & ((1 << width) - 1)) << pos
        for slot, sub, pos, width in f.spec:
            v = vals[(slot, sub)]
            if f.pcrel and slot == 0:
                v = (v - pc - 8) & 0xffffff
            word |= (v & ((1 << width) - 1)) << pos
        return word
    raise ValueError("cannot assemble %r" % line)


def assemble(source, pc=0):
    """Assemble newline-separated text lines (labels/.ctrl allowed) to bytes."""
    out = bytearray()
    for line in source.splitlines():
        w = encode_line(line, pc)
        if w is None:
            continue
        out += w.to_bytes(8, "little")
        pc += 8
    return bytes(out)


def instructions(data, base=0):
    """Yield decoded Instructions, 8 bytes apart."""
    for off in range(0, len(data) - 7, 8):
        yield decode(int.from_bytes(data[off:off + 8], "little"), base + off)


def differential(data, path, executable):
    """Cross-check `data` against nvdisasm -b SM61 --print-instruction-encoding."""
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "code.bin"
        p.write_bytes(data)
        out = subprocess.run(
            [str(executable), "-b", "SM61", "--print-instruction-encoding", str(p)],
            capture_output=True, text=True, check=True).stdout
    words = [int.from_bytes(data[o:o + 8], "little") for o in range(0, len(data), 8)]
    it = iter(words)
    errors = []
    k = 0
    for lineno, line in enumerate(out.splitlines(), 1):
        m = re.search(r"/\* ([0-9a-f]{16}) \*/", line)
        if m is None:
            continue
        word = int(m.group(1), 16)
        try:
            nxt = next(it)
        except StopIteration:
            errors.append("%s:%d: more hex encodings than words" % (path, lineno))
            break
        k += 1
        if word != nxt:
            errors.append("%s:%d: word %016x != expected %016x" % (path, lineno, word, nxt))
            continue
        ma = re.search(r"/\*([0-9a-f]+)\*/\s*(.+?)\s*;", line)
        if ma is None:
            continue  # control/hidden word line
        addr = int(ma.group(1), 16)
        if addr != 8 * (k - 1):
            errors.append("%s:%d: addr %x != offset %x" % (path, lineno, addr, 8 * (k - 1)))
        asm = ma.group(2).replace("{", "").replace("}", "").strip()
        try:
            w2 = encode_line(asm, 8 * (k - 1))
        except ValueError as e:
            errors.append("%s:%d: %s" % (path, lineno, e))
            continue
        if w2 != word:
            errors.append("%s:%d: %r -> %016x != %016x" % (path, lineno, asm, w2, word))
    extra = sum(1 for _ in it)
    if extra:
        errors.append("%s: %d unconsumed words" % (path, extra))
    if errors:
        raise ValueError("%s: differential failed:\n%s" % (path, "\n".join(errors[:20])))
