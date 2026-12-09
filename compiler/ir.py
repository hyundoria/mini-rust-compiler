"""3AC text (as written by tacgen.py) <-> instruction tuples.

Shared by optimizer.py and jgen.py. An operand is an int (a constant) or a
str (a variable name_id or a temporary tN). The `param` lines before a call
are folded into the call's argument list, because tacgen.py always writes all
of a call's `param` lines directly before it.

    ("label", L)                  L:
    ("goto", L)                   goto L
    ("iffalse", a, L)             ifFalse a goto L
    ("if", a, L)                  if a goto L
    ("ifrel", a, op, b, L)        if a op b goto L
    ("call", dst, f, [args])      param a ... ; dst = call f, n   (dst None: call f, n)
    ("return", a)                 return a                        (a None: return)
    ("print", kind, a)            print_i32 a / print_bool a      (kind "i32" / "bool")
    ("copy", dst, a)              dst = a
    ("unary", dst, op, a)         dst = - a / dst = ! a
    ("binary", dst, a, op, b)     dst = a op b

The optimizer also writes one operator tacgen.py never does: a % b (the
remainder, Java's irem: the sign of a), for a / b * b == a  ->  a % b == 0.
"""

from __future__ import annotations

import re

RELOPS = ("<", "<=", ">", ">=", "==", "!=")
ARITH = ("+", "-", "*", "/", "%")
NEGATE = {"<": ">=", ">=": "<", "<=": ">", ">": "<=", "==": "!=", "!=": "=="}
MIRROR = {"<": ">", ">": "<", "<=": ">=", ">=": "<=", "==": "==", "!=": "!="}
JUMPS = ("goto", "iffalse", "if", "ifrel")

_OP = r"(-?\w+)"
_FORMS = [
    ("label", re.compile(r"(L\w*):")),
    ("goto", re.compile(r"goto (L\w*)")),
    ("iffalse", re.compile(rf"ifFalse {_OP} goto (L\w*)")),
    ("ifrel", re.compile(rf"if {_OP} (<|<=|>|>=|==|!=) {_OP} goto (L\w*)")),
    ("if", re.compile(rf"if {_OP} goto (L\w*)")),
    ("param", re.compile(rf"param {_OP}")),
    ("callto", re.compile(r"(\w+) = call (\w+), (\d+)")),
    ("call", re.compile(r"call (\w+), (\d+)")),
    ("return", re.compile(rf"return(?: {_OP})?")),
    ("print", re.compile(rf"print_(i32|bool) {_OP}")),
    ("unary", re.compile(rf"(\w+) = (-|!) {_OP}")),
    ("binary", re.compile(rf"(\w+) = {_OP} (\+|-|\*|/|%|<|<=|>|>=|==|!=) {_OP}")),
    ("copy", re.compile(rf"(\w+) = {_OP}")),
]

Function = tuple  # (3AC name, parameter names, body)


class IRError(Exception):
    """The 3AC is not in the form tacgen.py writes (a compiler bug)."""


def operand(text: Optional[str]):
    if text is None:
        return None
    return int(text) if re.fullmatch(r"-?\d+", text) else text


def is_temp(name) -> bool:
    return isinstance(name, str) and re.fullmatch(r"t\d+", name) is not None


def parse(tac: str) -> List[Function]:
    functions: List[Function] = []
    current = None
    params: list = []  # pending `param` operands
    for raw in tac.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        header = re.fullmatch(r"func (\w+)\((.*)\)", line)
        if header:
            names = [p.strip() for p in header.group(2).split(",") if p.strip()]
            current = (header.group(1), names, [])
            continue
        if line == "endfunc":
            if current is None or params:
                raise IRError(f"bad endfunc: {line}")
            functions.append(current)
            current = None
            continue
        if current is None:
            raise IRError(f"3AC outside a function: {line}")
        for kind, pattern in _FORMS:
            match = pattern.fullmatch(line)
            if match:
                break
        else:
            raise IRError(f"unknown 3AC instruction: {line}")
        g = match.groups()
        if kind == "param":
            params.append(operand(g[0]))
            continue
        if kind in ("callto", "call"):
            dst, name, count = (g if kind == "callto" else (None, *g))
            if int(count) != len(params):
                raise IRError(f"call {name}, {count} after {len(params)} param lines")
            current[2].append(("call", dst, name, params))
            params = []
            continue
        if params:
            raise IRError(f"param not followed by its call: {line}")
        if kind in ("label", "goto"):
            current[2].append((kind, g[0]))
        elif kind in ("iffalse", "if"):
            current[2].append((kind, operand(g[0]), g[1]))
        elif kind == "ifrel":
            current[2].append(("ifrel", operand(g[0]), g[1], operand(g[2]), g[3]))
        elif kind == "return":
            current[2].append(("return", operand(g[0])))
        elif kind == "print":
            current[2].append(("print", g[0], operand(g[1])))
        elif kind == "unary":
            current[2].append(("unary", g[0], g[1], operand(g[2])))
        elif kind == "binary":
            current[2].append(("binary", g[0], operand(g[1]), g[2], operand(g[3])))
        else:
            current[2].append(("copy", g[0], operand(g[1])))
    if current is not None:
        raise IRError(f"func {current[0]} has no endfunc")
    return functions


def lines(ins) -> List[str]:
    """The 3AC line(s) of one instruction (a call also gives its params)."""
    k = ins[0]
    if k == "label":
        return [f"{ins[1]}:"]
    if k == "goto":
        return [f"goto {ins[1]}"]
    if k == "iffalse":
        return [f"ifFalse {ins[1]} goto {ins[2]}"]
    if k == "if":
        return [f"if {ins[1]} goto {ins[2]}"]
    if k == "ifrel":
        return [f"if {ins[1]} {ins[2]} {ins[3]} goto {ins[4]}"]
    if k == "call":
        call = f"call {ins[2]}, {len(ins[3])}"
        return [f"param {a}" for a in ins[3]] + [call if ins[1] is None else f"{ins[1]} = {call}"]
    if k == "return":
        return ["return" if ins[1] is None else f"return {ins[1]}"]
    if k == "print":
        return [f"print_{ins[1]} {ins[2]}"]
    if k == "copy":
        return [f"{ins[1]} = {ins[2]}"]
    if k == "unary":
        return [f"{ins[1]} = {ins[2]} {ins[3]}"]
    return [f"{ins[1]} = {ins[2]} {ins[3]} {ins[4]}"]


def format_tac(functions: List[Function]) -> str:
    blocks = []
    for name, params, body in functions:
        text = [f"func {name}({', '.join(params)})"]
        for ins in body:
            for line in lines(ins):
                text.append(line if ins[0] == "label" else "    " + line)
        text.append("endfunc")
        blocks.append("\n".join(text))
    return "\n\n".join(blocks) + "\n"


def defined(ins):
    """The name an instruction assigns, or None."""
    return ins[1] if ins[0] in ("copy", "unary", "binary", "call") else None


def used(ins) -> list:
    """Operands in the order the instruction reads them (constants included)."""
    k = ins[0]
    if k in ("iffalse", "if", "copy"):
        return [ins[1] if k != "copy" else ins[2]]
    if k == "ifrel":
        return [ins[1], ins[3]]
    if k == "call":
        return list(ins[3])
    if k == "return":
        return [] if ins[1] is None else [ins[1]]
    if k in ("print", "unary"):
        return [ins[2] if k == "print" else ins[3]]
    if k == "binary":
        return [ins[2], ins[4]]
    return []


def replace_uses(ins, f):
    """The instruction with every read operand o replaced by f(o)."""
    k = ins[0]
    if k in ("iffalse", "if"):
        return (k, f(ins[1]), ins[2])
    if k == "ifrel":
        return (k, f(ins[1]), ins[2], f(ins[3]), ins[4])
    if k == "call":
        return (k, ins[1], ins[2], [f(a) for a in ins[3]])
    if k == "return":
        return ins if ins[1] is None else (k, f(ins[1]))
    if k == "print":
        return (k, ins[1], f(ins[2]))
    if k == "copy":
        return (k, ins[1], f(ins[2]))
    if k == "unary":
        return (k, ins[1], ins[2], f(ins[3]))
    if k == "binary":
        return (k, ins[1], f(ins[2]), ins[3], f(ins[4]))
    return ins


def jump_target(ins) -> Optional[str]:
    return ins[-1] if ins[0] in JUMPS else None


def retarget(ins, label: str):
    return ins[:-1] + (label,)


def is_pure(ins) -> bool:
    """No effect except assigning its destination: may be removed when the
    destination is not used. A call may print or never return, and a division
    by a value that might be 0 raises an error, so neither is pure."""
    if ins[0] in ("copy", "unary"):
        return True
    if ins[0] == "binary":
        return ins[3] not in ("/", "%") or (isinstance(ins[4], int) and ins[4] != 0)
    return False
