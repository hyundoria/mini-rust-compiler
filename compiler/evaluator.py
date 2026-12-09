"""Compile-time evaluation (the last step of constant propagation).

A Mini-Rust program reads no input, so what it prints is fixed when it is
compiled. evaluate() runs the program's 3AC (the plain translation that
tacgen.py wrote) with a budget; when the program ends within the budget,
Main only has to print that text:

    getstatic System.out; ldc "<all output>"; invokevirtual print(String)

which is the smallest and fastest code for it. A program that divides by zero
prints the same text and then fails the same way (idiv by 0). When the budget
runs out (a long loop, as in the challenge programs), the calls nest too deep
(the JVM itself might overflow its stack there), or the output is too long to
be smaller than the code computing it, evaluate() gives up (None) and Main is
compiled from the optimized 3AC as usual.

Semantics are those of the 3AC (and of the JVM code jgen.py makes): i32
arithmetic wraps around, / truncates toward zero, bools are 0 / 1 and print as
true / false, && and || are already short-circuit jumps in the 3AC.
"""

from __future__ import annotations


import ir

STEP_LIMIT = 150_000   # 3AC instructions run at compile time, at most
DEPTH_LIMIT = 6_000    # nested calls, at most (the JVM runs 15000 with -Xint)
OUTPUT_LIMIT = 60_000  # characters of output, at most (one ldc string)

I32 = 1 << 32
HALF = 1 << 31


class GiveUp(Exception):
    """The program cannot be (or should not be) evaluated at compile time."""


def wrap(value: int) -> int:
    return (value + HALF) % I32 - HALF


Printed = list  # ("i32" / "bool", value) for each print


def evaluate(tac: str) -> Optional[Tuple[Printed, bool, int, bool]]:
    """(what was printed, ends with a division by zero, instructions run,
    some print instruction ran more than once), or None."""
    try:
        return run(ir.parse(tac))
    except (GiveUp, ir.IRError, KeyError, IndexError, RecursionError, SyntaxError, MemoryError):
        return None


SIZE_LIMIT = 800       # 3AC instructions in the program, at most (bigger ones
                       # are rarely worth it and take long to translate)


BLOCK_LIMIT = 64       # basic blocks in one function, at most (a block is
                       # found by comparing its number, one after another)


class DividedByZero(Exception):
    pass


class TooBig(GiveUp):
    """Too big to translate (it is interpreted instead)."""


class Program:
    """The 3AC translated into Python functions (one per Mini-Rust function,
    local variables as Python locals, one branch per basic block), so that
    running it is much faster than interpreting instructions one by one."""

    def __init__(self, functions) -> None:
        if sum(len(body) for _, _, body in functions) > SIZE_LIMIT:
            raise TooBig("program too big")
        names = {name for name, _, _ in functions}
        source = []
        for name, params, body in functions:
            source += translate(name, params, body, names)
        for name in remembered(functions):
            # A function that prints nothing gives the same value for the same
            # arguments (Mini-Rust has no global state), so a recursive one
            # keeps its results: fib(30) then runs 31 calls, not 1.6 million.
            params = "".join(", v_" + p for p in dict((n, ps) for n, ps, _ in functions)[name])
            key = f"({params[2:]},)" if params else "()"
            source += [f"M_{name} = {{}}",
                       f"g_{name} = f_{name}",
                       f"def f_{name}(depth{params}):",
                       f"    r = M_{name}.get({key}, M)",
                       "    if r is M:",
                       f"        r = M_{name}[{key}] = g_{name}(depth{params})",
                       "    else:",
                       "        S[0] += 1",
                       "    return r"]
        self.out: Printed = []
        self.counter = [0, 0]  # instructions run, output characters
        self.sites: set = set()  # print instructions that ran
        out, counter, sites = self.out, self.counter, self.sites

        def P(kind, v, site):
            out.append((kind, v))
            sites.add(site)
            counter[1] += len(line(kind, v))
            if counter[1] > OUTPUT_LIMIT:
                raise GiveUp("output too long")

        def DIV(a, b):
            if b == 0:
                raise DividedByZero
            q = abs(a) // abs(b)
            return wrap(q if (a < 0) == (b < 0) else -q)

        def MOD(a, b):
            if b == 0:
                raise DividedByZero
            return (abs(a) % abs(b)) * (-1 if a < 0 else 1)

        self.space = {"P": P, "DIV": DIV, "MOD": MOD, "S": counter, "GiveUp": GiveUp,
                      "LIMIT": STEP_LIMIT, "DEPTH": DEPTH_LIMIT, "M": object()}
        exec(compile("\n".join(source), "<3AC>", "exec"), self.space)

    def run(self, entry: str = "main", args: tuple = (), step_limit: int = STEP_LIMIT):
        """(printed, divided by zero, instructions run, value returned)."""
        function = self.space.get("f_" + entry)
        if function is None:
            raise GiveUp("no such function")
        self.out.clear()
        self.sites.clear()
        self.counter[0] = self.counter[1] = 0
        self.space["LIMIT"] = step_limit
        try:
            result = function(0, *args)
        except DividedByZero:
            return list(self.out), True, self.counter[0], None
        except (NameError, TypeError) as error:  # e.g. a variable read before set
            raise GiveUp(str(error))
        return list(self.out), False, self.counter[0], result


def remembered(functions) -> list:
    """Functions that print nothing (not even through their callees) and can
    call themselves (directly or through others): their results are kept."""
    calls = {name: {ins[2] for ins in body if ins[0] == "call"} for name, _, body in functions}
    printing = {name for name, _, body in functions if any(ins[0] == "print" for ins in body)}
    changed = True
    while changed:
        changed = False
        for name, callees in calls.items():
            if name not in printing and callees & printing:
                printing.add(name)
                changed = True
    result = []
    for name in calls:
        if name in printing:
            continue
        seen, todo = set(), list(calls[name])
        while todo:
            callee = todo.pop()
            if callee not in seen and callee in calls:
                seen.add(callee)
                todo += calls[callee]
        if name in seen:
            result.append(name)
    return result


def run(functions) -> Tuple[Printed, bool, int, bool]:
    try:
        program = Program(functions)
    except (TooBig, SyntaxError, MemoryError, RecursionError):
        return interpret(functions)
    printed, failed, steps, _ = program.run()
    return printed, failed, steps, len(printed) > len(program.sites)


def interpret(functions) -> Tuple[Printed, bool, int, bool]:
    """Run the 3AC one instruction at a time (for programs too big to
    translate quickly); the result is that of run()."""
    code = {}
    for name, params, body in functions:
        labels = {ins[1]: k for k, ins in enumerate(body) if ins[0] == "label"}
        code[name] = (params, body, labels)
    if "main" not in code:
        raise GiveUp("no main")

    out: Printed = []
    sites = set()  # print instructions that ran
    size = 0
    steps = 0
    # A frame: [body, labels, pc, env, destination in the caller]
    params, body, labels = code["main"]
    frame = [body, labels, 0, {}, None]
    stack = []

    def value(o, env):
        return o if isinstance(o, int) else env[o]

    while True:
        body, labels, pc, env, _ = frame
        if pc >= len(body):
            ins = ("return", None)  # fell off the end of the function
        else:
            ins = body[pc]
        frame[2] = pc + 1
        steps += 1
        if steps > STEP_LIMIT:
            raise GiveUp("step limit")
        k = ins[0]
        if k == "label":
            steps -= 1  # not an instruction
        elif k == "copy":
            env[ins[1]] = value(ins[2], env)
        elif k == "binary":
            a, op, b = value(ins[2], env), ins[3], value(ins[4], env)
            if op == "+":
                r = wrap(a + b)
            elif op == "-":
                r = wrap(a - b)
            elif op == "*":
                r = wrap(a * b)
            elif op in ("/", "%"):
                if b == 0:
                    return out, True, steps, len(out) > len(sites)
                q = abs(a) // abs(b)
                if op == "/":
                    r = wrap(q if (a < 0) == (b < 0) else -q)
                else:
                    r = (abs(a) % abs(b)) * (-1 if a < 0 else 1)
            elif op == "<":
                r = int(a < b)
            elif op == "<=":
                r = int(a <= b)
            elif op == ">":
                r = int(a > b)
            elif op == ">=":
                r = int(a >= b)
            elif op == "==":
                r = int(a == b)
            elif op == "!=":
                r = int(a != b)
            else:
                raise GiveUp(f"operator {op}")
            env[ins[1]] = r
        elif k == "unary":
            v = value(ins[3], env)
            env[ins[1]] = wrap(-v) if ins[2] == "-" else 1 - v
        elif k == "goto":
            frame[2] = labels[ins[1]]
        elif k == "iffalse":
            if value(ins[1], env) == 0:
                frame[2] = labels[ins[2]]
        elif k == "if":
            if value(ins[1], env) != 0:
                frame[2] = labels[ins[2]]
        elif k == "ifrel":
            a, op, b = value(ins[1], env), ins[2], value(ins[3], env)
            taken = {"<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b,
                     "==": a == b, "!=": a != b}[op]
            if taken:
                frame[2] = labels[ins[4]]
        elif k == "print":
            v = value(ins[2], env)
            out.append((ins[1], v))
            sites.add((id(body), pc))
            size += len(line(ins[1], v))
            if size > OUTPUT_LIMIT:
                raise GiveUp("output too long")
        elif k == "call":
            callee = code.get(ins[2])
            if callee is None or len(stack) >= DEPTH_LIMIT:
                raise GiveUp("call")
            args = [value(a, env) for a in ins[3]]
            params, cbody, clabels = callee
            stack.append(frame)
            frame = [cbody, clabels, 0, dict(zip(params, args)), ins[1]]
        elif k == "return":
            result = None if ins[1] is None else value(ins[1], env)
            if not stack:
                return out, False, steps, len(out) > len(sites)
            dst = frame[4]
            frame = stack.pop()
            if dst is not None:
                frame[3][dst] = result
        else:
            raise GiveUp(f"instruction {k}")



def call_value(program: Program, name: str, args: tuple, step_limit: int):
    """(value, instructions run): the value function name returns for
    constant args when it prints nothing, does not divide by zero and ends
    within step_limit; else (None, instructions run)."""
    try:
        out, failed, steps, result = program.run(name, args, step_limit)
    except (GiveUp, KeyError, IndexError, RecursionError):
        return None, step_limit
    if out or failed:
        return None, steps
    return (0 if result is None else result), steps


WRAP = "((({}) + 2147483648) % 4294967296 - 2147483648)"
RELATION = {"<", "<=", ">", ">=", "==", "!="}


def translate(name: str, params: List[str], body: list, functions: set) -> List[str]:
    def o(x):
        return str(x) if isinstance(x, int) else "v_" + x

    blocks, current = [], []
    for ins in body:
        if ins[0] == "label" and any(i[0] != "label" for i in current):
            blocks.append(current)
            current = []
        current.append(ins)
        if ins[0] in ir.JUMPS or ins[0] == "return":
            blocks.append(current)
            current = []
    if current:
        blocks.append(current)
    if len(blocks) > BLOCK_LIMIT:
        raise TooBig("too many blocks")
    where = {ins[1]: n for n, block in enumerate(blocks) for ins in block if ins[0] == "label"}

    sites = 0  # print instructions so far
    lines = [f"def f_{name}(depth{''.join(', v_' + p for p in params)}):",
             "    if depth > DEPTH:",
             "        raise GiveUp('depth')",
             "    b = 0",
             "    while True:"]
    for n, block in enumerate(blocks):
        count = sum(1 for ins in block if ins[0] != "label")
        lines.append(f"        {'if' if n == 0 else 'elif'} b == {n}:")
        lines.append(f"            S[0] += {count}")
        lines.append("            if S[0] > LIMIT:")
        lines.append("                raise GiveUp('steps')")
        ended = False
        for ins in block:
            k = ins[0]
            pad = "            "
            if k == "label":
                continue
            if k == "copy":
                lines.append(f"{pad}v_{ins[1]} = {o(ins[2])}")
            elif k == "unary":
                expr = WRAP.format(f"-{o(ins[3])}") if ins[2] == "-" else f"1 - {o(ins[3])}"
                lines.append(f"{pad}v_{ins[1]} = {expr}")
            elif k == "binary":
                a, op, c = o(ins[2]), ins[3], o(ins[4])
                if op in ("+", "-", "*"):
                    expr = WRAP.format(f"{a} {op} {c}")
                elif op == "/":
                    expr = f"DIV({a}, {c})"
                elif op == "%":
                    expr = f"MOD({a}, {c})"
                elif op in RELATION:
                    expr = f"(1 if {a} {op} {c} else 0)"
                else:
                    raise GiveUp(f"operator {op}")
                lines.append(f"{pad}v_{ins[1]} = {expr}")
            elif k == "print":
                sites += 1
                lines.append(f"{pad}P({ins[1]!r}, {o(ins[2])}, '{name}:{sites}')")
            elif k == "call":
                if ins[2] not in functions:
                    raise GiveUp("unknown function")
                call = f"f_{ins[2]}(depth + 1{''.join(', ' + o(a) for a in ins[3])})"
                lines.append(f"{pad}{'' if ins[1] is None else 'v_' + ins[1] + ' = '}{call}")
            elif k == "return":
                lines.append(f"{pad}return {'None' if ins[1] is None else o(ins[1])}")
                ended = True
            elif k == "goto":
                lines.append(f"{pad}b = {where[ins[1]]}")
                lines.append(f"{pad}continue")
                ended = True
            elif k in ("iffalse", "if", "ifrel"):
                if k == "iffalse":
                    test = f"{o(ins[1])} == 0"
                elif k == "if":
                    test = f"{o(ins[1])} != 0"
                else:
                    test = f"{o(ins[1])} {ins[2]} {o(ins[3])}"
                lines.append(f"{pad}if {test}:")
                lines.append(f"{pad}    b = {where[ins[-1]]}")
                lines.append(f"{pad}    continue")
            else:
                raise GiveUp(f"instruction {k}")
        if not ended:
            if n + 1 < len(blocks):
                lines.append(f"            b = {n + 1}")
                lines.append("            continue")
            else:
                lines.append("            return None")
    lines.append("        return None")
    return lines


def line(kind: str, v: int) -> str:
    return (str(v) if kind == "i32" else ("true" if v else "false")) + "\n"


def java_string(text: str) -> str:
    """A Krakatau string literal for text (digits, -, letters, newlines)."""
    escaped = text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    return f'"{escaped}"'


def push_constant(value: int) -> str:
    if -1 <= value <= 5:
        return "iconst_m1" if value == -1 else f"iconst_{value}"
    if -128 <= value <= 127:
        return f"bipush {value}"
    if -32768 <= value <= 32767:
        return f"sipush {value}"
    return f"ldc {value}"


PRINT_STREAM = "getstatic java/lang/System out Ljava/io/PrintStream;"


def constant_class(kind: str, printed: Printed, divides_by_zero: bool, steps: int) -> str:
    """Main.j text for a program whose output is known: kind "string" prints
    the whole output in one print(String), kind "values" calls println(I) /
    println(Z) once per value (smaller for short output)."""
    if kind == "string":
        text = "".join(line(what, v) for what, v in printed)
        code = [PRINT_STREAM, f"ldc {java_string(text)}",
                "invokevirtual java/io/PrintStream print (Ljava/lang/String;)V"] if printed else []
        return method(code, 2, divides_by_zero, steps, "in one print(String)")
    code = [PRINT_STREAM] if printed else []
    for n, (what, v) in enumerate(printed):
        if n + 1 < len(printed):
            code.append("dup")  # System.out for the next println
        code.append(push_constant(v))
        code.append(f"invokevirtual java/io/PrintStream println ({'I' if what == 'i32' else 'Z'})V")
    return method(code, 3, divides_by_zero, steps, "one println per value")


def method(code: List[str], stack: int, divides_by_zero: bool, steps: int, how: str) -> str:
    if divides_by_zero:
        code = code + ["iconst_1", "iconst_0", "idiv", "pop"]
    then = ", then divides by zero as it did." if divides_by_zero else "."
    lines = [
        "; Mini-Rust -> 3AC -> JVM assembly (Krakatau). Generated by evaluator.py:",
        f"; the program ran at compile time ({steps} 3AC instructions), so Main",
        f"; prints what it printed ({how}){then}",
        ".version 49 0",
        ".class public Main",
        ".super java/lang/Object",
        "",
        ".method public static main : ([Ljava/lang/String;)V",
        f"    .code stack {stack} locals 1",
        *(f"        {c}" for c in code),
        "        return",
        "    .end code",
        ".end method",
        ".end class",
    ]
    return "\n".join(lines) + "\n"
