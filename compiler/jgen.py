"""3AC -> JVM assembly (Krakatau .j) for Mini-Rust, used by compiler.py.

Input: the (optimized) 3AC from optimizer.py plus the analyzed AST ("AST +
alpha"), which gives each function's parameter and return types for the
method descriptors. Output: one class, Main (Main.j -> Main.class), with one
`public static` method per Mini-Rust function.

Rules (3AC to J):
    class / version   .class public Main, .version 49 0
    descriptors       i32 -> I, bool -> Z, no return value -> V;
                      main is main([Ljava/lang/String;)V
    local slots       parameters keep slots 0, 1, ... (the calling convention);
                      the other variables and temporaries get the next slots,
                      the most used first (slots 0-3 have one-byte loads and
                      stores). main never reads args, so its slot 0 is reused.
                      A temporary that is used once, right where it is made,
                      stays on the operand stack (no slot)
    x = y op z        load y, load z, iadd/isub/imul/idiv (irem for the
                      optimizer's %), istore x
    x = x + c         iinc x c
    x = y < z ...     load y, load z, if_icmplt T, iconst_0, goto E, T: iconst_1, E:
                      (JVM has no "compare and push"; bool is 0 / 1)
    x = - y / ! y     load y, ineg / iconst_1, load y, isub (1 - y)
    x = y             load y, istore x
    if y < z goto L   load y, load z, if_icmplt L   (y < 0: load y, iflt L)
    ifFalse t goto L  load t, ifeq L        (if t goto L: ifne L)
    goto L / L:       unchanged (every label starts with L)
    param y ...       arguments are pushed in order
    x = call f, n     invokestatic Main f <descriptor>, istore x
                      (a call of main passes null for its String[] args)
    call f, n         invokestatic ...; pop the value if f returns one
    return y / return load y, ireturn / return
    print_i32/bool y  System.out, load y, println (I)V / (Z)V. Prints in a row
                      (no label or jump between them) share one System.out:
                      the first one fetches it and dups it for the next.
                      When a method fetches it in three or more places, it
                      is stored once in a slot at the start and loaded there.
                      merge=True: prints of constants that follow each other
                      become one print(String) of their lines (compiler.py
                      keeps the smaller of the two classes)
    .code stack N locals M   N = deepest operand stack, M = slots used

Stack temporaries: in 3AC, "t1 = a + b; t2 = t1 * c" computes t1 just before
its only use, so its value can simply stay on the stack:
iload a, iload b, iadd, iload c, imul. A temporary is kept on the stack when
it is assigned once and used once, and the instructions computing it come
directly before the instruction that uses it (inside one basic block). Only
loads of variables and constants are moved by this, never calls, prints or
divisions, so the program does the same things in the same order.

Large programs (large=True, used only when Krakatau rejects the normal form):
ldc can only reach the first 256 constant pool entries and branches only
+-32767 bytes, so ldc becomes ldc_w, goto becomes goto_w, and a conditional
branch becomes the opposite branch over a goto_w.
"""

from __future__ import annotations


import ir
import tacgen

CLASS_NAME = "Main"
PRINT_STREAM = "getstatic java/lang/System out Ljava/io/PrintStream;"
DESCRIPTOR = {"i32": "I", "bool": "Z", None: "V"}
ARITHMETIC = {"+": "iadd", "-": "isub", "*": "imul", "/": "idiv", "%": "irem"}
COMPARE = {"<": "if_icmplt", "<=": "if_icmple", ">": "if_icmpgt",
           ">=": "if_icmpge", "==": "if_icmpeq", "!=": "if_icmpne"}
COMPARE_ZERO = {"<": "iflt", "<=": "ifle", ">": "ifgt", ">=": "ifge", "==": "ifeq", "!=": "ifne"}
# The branch taken when the original one is not (large form, see widen()).
OPPOSITE = {"ifeq": "ifne", "ifne": "ifeq", "iflt": "ifge", "ifge": "iflt",
            "ifgt": "ifle", "ifle": "ifgt", "if_icmplt": "if_icmpge", "if_icmpge": "if_icmplt",
            "if_icmple": "if_icmpgt", "if_icmpgt": "if_icmple", "if_icmpeq": "if_icmpne",
            "if_icmpne": "if_icmpeq"}
BRANCHES = set(OPPOSITE) | {"goto", "goto_w"}
ENDS = {"goto", "goto_w", "return", "ireturn"}  # control does not go to the next line

# Operand stack effect of each instruction (calls are computed separately).
STACK_EFFECT = {
    "iconst_m1": 1, "iconst_0": 1, "iconst_1": 1, "iconst_2": 1, "iconst_3": 1,
    "iconst_4": 1, "iconst_5": 1, "bipush": 1, "sipush": 1, "ldc": 1, "ldc_w": 1,
    "iload": 1, "getstatic": 1, "istore": -1, "pop": -1, "ireturn": -1,
    "aload": 1, "astore": -1, "aconst_null": 1, "dup": 1,
    "iadd": -1, "isub": -1, "imul": -1, "idiv": -1, "irem": -1, "ineg": 0, "iinc": 0,
    "goto": 0, "goto_w": 0, "return": 0, "invokevirtual": -2,
    **{op: -1 for op in COMPARE_ZERO.values()}, **{op: -2 for op in COMPARE.values()},
}


class CodegenError(Exception):
    """The 3AC or the AST is not what tacgen.py / semantic.py produce (a bug)."""


def push_constant(value: int) -> str:
    if -1 <= value <= 5:
        return "iconst_m1" if value == -1 else f"iconst_{value}"
    if -128 <= value <= 127:
        return f"bipush {value}"
    if -32768 <= value <= 32767:
        return f"sipush {value}"
    return f"ldc {value}"


MERGE_LIMIT = 30_000  # characters in one merged print(String), at most


def java_string(text: str) -> str:
    """A Krakatau string literal for printed lines (digits, -, letters, newlines)."""
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'


def slot_instruction(op: str, slot: int) -> str:
    # iload_0 ~ iload_3 / istore_0 ~ istore_3 have one-byte short forms;
    # a slot above 255 does not fit in one byte and needs the wide prefix.
    if slot <= 3:
        return f"{op}_{slot}"
    return f"{op} {slot}" if slot <= 255 else f"wide {op} {slot}"


# Krakatau reads these words as access flags after `.method`, so a function
# with such a name (fn public, fn static, ...) is declared with a quoted name.
# References (invokestatic Main public ...) take the plain name.
KRAKATAU_FLAGS = {
    "public", "private", "protected", "static", "final", "super", "transitive",
    "open", "synchronized", "volatile", "static_phase", "bridge", "transient",
    "varargs", "native", "interface", "abstract", "strict", "strictfp",
    "synthetic", "annotation", "enum", "module", "mandated",
}


def declared_name(name: str) -> str:
    return f"'{name}'" if name in KRAKATAU_FLAGS else name


def descriptor(fn) -> str:
    if fn.name == "main":
        return "([Ljava/lang/String;)V"
    params = "".join(DESCRIPTOR[p.type] for p in fn.params)
    return f"({params}){DESCRIPTOR[fn.returnType]}"


def source_signature(fn) -> str:
    params = ", ".join(f"{p.name}: {p.type}" for p in fn.params)
    result = f"fn {fn.name}({params})"
    return result + (f" -> {fn.returnType}" if fn.returnType else "")


def comment_of(ins) -> str:
    return ir.lines(ins)[-1]  # a call: its "call f, n" line, not the params


class MethodGenerator:
    def __init__(self, fn, tac_name: str, params: List[str], body: list,
                 functions: Dict[str, object], large: bool = False,
                 merge: bool = False) -> None:
        self.fn = fn
        self.tac_name = tac_name
        self.params = params
        self.body = body
        self.functions = functions  # 3AC name -> FnDecl
        self.large = large
        self.merge = merge
        # Slots the JVM fills at the call: main(String[] args) has one.
        self.arguments = 1 if fn.name == "main" else len(params)
        self.code: List[Tuple[str, str]] = []  # (instruction, comment)
        self.compare_labels = 0
        self.plan_stack_temporaries()
        self.plan_prints()
        self.slots = self.assign_slots()

    # -- which temporaries stay on the stack -----------------------------------

    def plan_stack_temporaries(self) -> None:
        defs: Dict[str, int] = {}
        uses: Dict[str, int] = {}
        for ins in self.body:
            name = ir.defined(ins)
            if name is not None:
                defs[name] = defs.get(name, 0) + 1
            for o in ir.used(ins):
                if isinstance(o, str):
                    uses[o] = uses.get(o, 0) + 1
        self.inlined = [False] * len(self.body)
        # children[j][k]: index of the instruction computing operand k of
        # instruction j on the stack, or None (load a constant / a slot).
        self.children: Dict[int, List[Optional[int]]] = {}

        def stackable(name, at: int) -> bool:
            if not (ir.is_temp(name) and defs.get(name) == 1 and uses.get(name) == 1):
                return False
            if at < 0 or self.inlined[at]:
                return False
            ins = self.body[at]
            return ins[0] in ("copy", "unary", "binary", "call") and ins[1] == name

        def match(j: int) -> int:
            # Operands are loaded left to right, so the computation of the last
            # one comes directly before j, the one before it before that, ...
            operands = ir.used(self.body[j])
            kids: List[Optional[int]] = [None] * len(operands)
            cursor = j - 1
            for k in reversed(range(len(operands))):
                if isinstance(operands[k], str) and stackable(operands[k], cursor):
                    self.inlined[cursor] = True
                    kids[k] = cursor
                    cursor = match(cursor)
            self.children[j] = kids
            return cursor

        for j in reversed(range(len(self.body))):
            if not self.inlined[j]:
                match(j)

    # -- local slots ---------------------------------------------------------

    def plan_prints(self) -> None:
        """Prints in a row share one System.out: print_role[j] = (fetch it,
        dup it for the next print of the row). A label, jump or return ends a
        row (a print after it may be reached with another stack)."""
        self.print_role: Dict[int, Tuple[bool, bool]] = {}
        self.merged: Dict[int, str] = {}  # first print -> text of the run
        self.skipped: set = set()         # the other prints of the run
        row: List[int] = []
        self.fetches = 0
        if self.merge:
            j = 0
            while j < len(self.body):
                k, text = j, ""
                while (k < len(self.body) and self.body[k][0] == "print"
                       and isinstance(self.body[k][2], int) and len(text) < MERGE_LIMIT):
                    kind, value = self.body[k][1], self.body[k][2]
                    text += (str(value) if kind == "i32" else "true" if value else "false") + "\n"
                    k += 1
                if k - j >= 2:
                    self.merged[j] = text
                    self.skipped.update(range(j + 1, k))
                j = max(k, j + 1)

        def close() -> None:
            for n, j in enumerate(row):
                self.print_role[j] = (n == 0, n + 1 < len(row))
            self.fetches += 1 if row else 0
            row.clear()

        for j, ins in enumerate(self.body):
            if self.inlined[j] or j in self.skipped:
                continue
            if ins[0] == "print":
                row.append(j)
            elif ins[0] in ("label", "return") or ins[0] in ir.JUMPS:
                close()
        close()

    OUT = "System.out"  # the slot name of the stored PrintStream

    def assign_slots(self) -> Dict[str, int]:
        """Parameters keep their slots; every other name gets the lowest free
        slot, the most used names first (loads and stores of slots 0-3 take
        one byte, of the others two). System.out gets a slot when that makes
        the method smaller."""
        uses: Dict[str, int] = {}
        for j, ins in enumerate(self.body):
            if self.inlined[j]:
                continue  # its operands are counted where its value is used
            names = [ir.defined(ins)] if self.increment(ins) is None else []
            if self.increment(ins) is not None:
                uses.setdefault(ins[1], 0)  # iinc: no load or store
            else:
                names += self.loaded(j)
            for o in names:
                if isinstance(o, str):
                    uses[o] = uses.get(o, 0) + 1
        for p in self.params:
            uses.setdefault(p, 0)

        def allocate(with_out: bool) -> Dict[str, int]:
            count = dict(uses)
            if with_out:
                count[self.OUT] = self.fetches + 1  # one store, a load per row
            slots = {p: n for n, p in enumerate(self.params)}
            order = sorted((name for name in count if name not in slots),
                           key=lambda name: -count[name])  # stable: first seen first
            free = len(self.params)
            for name in order:
                slots[name] = free
                free += 1
            return slots

        slots = allocate(False)
        if self.fetches >= 3:
            stored = allocate(True)
            size = 1 if stored[self.OUT] <= 3 else 2
            if 3 + size + self.fetches * size < 3 * self.fetches:
                slots = stored
        return slots

    def loaded(self, j: int) -> list:
        """Operands of instruction j loaded from a slot (not computed on the
        stack, not constants), counting the operands of stack temporaries."""
        result = []
        kids = self.children.get(j, [])
        for k, o in enumerate(ir.used(self.body[j])):
            if k < len(kids) and kids[k] is not None:
                result += self.loaded(kids[k])
            elif isinstance(o, str):
                result.append(o)
        return result

    def slot(self, name: str) -> int:
        if name not in self.slots:
            raise CodegenError(f"unknown 3AC name {name} in {self.tac_name}")
        return self.slots[name]

    # -- emitting ------------------------------------------------------------

    def emit(self, instruction: str, comment: str = "") -> None:
        self.code.append((instruction, comment))

    def push(self, j: int, k: int, comment: str = "") -> None:
        """Operand k of instruction j onto the stack."""
        kid = self.children[j][k]
        if kid is not None:
            self.value(kid, comment)
            return
        o = ir.used(self.body[j])[k]
        if isinstance(o, int):
            self.emit(push_constant(o), comment)
        else:
            self.emit(slot_instruction("iload", self.slot(o)), comment)

    def store(self, name: str) -> None:
        self.emit(slot_instruction("istore", self.slot(name)))

    def value(self, j: int, comment: str = "") -> None:
        """The value instruction j assigns, onto the stack."""
        ins = self.body[j]
        k = ins[0]
        if k == "copy":
            self.push(j, 0, comment)
        elif k == "unary":
            if ins[2] == "-":
                self.push(j, 0, comment)
                self.emit("ineg")
            else:  # ! y on 0 / 1 is 1 - y
                self.emit("iconst_1", comment)
                self.push(j, 0)
                self.emit("isub")
        elif k == "binary" and ins[3] in ARITHMETIC:
            self.push(j, 0, comment)
            self.push(j, 1)
            self.emit(ARITHMETIC[ins[3]])
        elif k == "binary":
            # Comparison: branch, then push 1 (true) or 0 (false).
            self.compare_labels += 1
            true_label = f"Lcmp{self.compare_labels}_true"
            end_label = f"Lcmp{self.compare_labels}_end"
            self.branch(j, ins[2], ins[3], ins[4], true_label, comment)
            self.emit("iconst_0")
            self.emit(f"goto {end_label}")
            self.emit(f"{true_label}:")
            self.emit("iconst_1")
            self.emit(f"{end_label}:")
        elif k == "call":
            self.invoke(j, comment)
        else:
            raise CodegenError(f"no value: {ins}")

    def branch(self, j: int, a, op: str, b, label: str, comment: str = "") -> None:
        """Jump to label when (operand 0) op (operand 1) of instruction j."""
        if b == 0:
            self.push(j, 0, comment)
            self.emit(f"{COMPARE_ZERO[op]} {label}")
        elif a == 0:
            self.push(j, 1, comment)
            self.emit(f"{COMPARE_ZERO[ir.MIRROR[op]]} {label}")
        else:
            self.push(j, 0, comment)
            self.push(j, 1)
            self.emit(f"{COMPARE[op]} {label}")

    def invoke(self, j: int, comment: str = ""):
        ins = self.body[j]
        fn = self.functions.get(ins[2])
        if fn is None or len(fn.params) != len(ins[3]):
            raise CodegenError(f"call of unknown function {ins[2]}, {len(ins[3])}")
        first = comment
        if fn.name == "main":
            self.emit("aconst_null", first)  # main(String[] args): args = null
            first = ""
        for k in range(len(ins[3])):
            self.push(j, k, first)
            first = ""
        self.emit(f"invokestatic {CLASS_NAME} {ins[2]} {descriptor(fn)}", first)
        return fn

    def increment(self, ins) -> Optional[Tuple[str, int]]:
        """(variable, amount) when ins is x = x + c / x = c + x / x = x - c."""
        if ins[0] != "binary" or ir.is_temp(ins[1]):
            return None
        dst, a, op, b = ins[1:]
        if op == "+" and a == dst and isinstance(b, int):
            amount = b
        elif op == "+" and b == dst and isinstance(a, int):
            amount = a
        elif op == "-" and a == dst and isinstance(b, int):
            amount = -b
        else:
            return None
        return (dst, amount) if -32768 <= amount <= 32767 else None

    def statement(self, j: int) -> None:
        if j in self.skipped:
            return  # printed with the run before it
        ins = self.body[j]
        k = ins[0]
        comment = comment_of(ins)
        if k == "label":
            self.emit(f"{ins[1]}:")
        elif k == "goto":
            self.emit(f"goto {ins[1]}", comment)
        elif k == "iffalse":
            self.push(j, 0, comment)
            self.emit(f"ifeq {ins[2]}")  # false is 0
        elif k == "if":
            self.push(j, 0, comment)
            self.emit(f"ifne {ins[2]}")
        elif k == "ifrel":
            self.branch(j, ins[1], ins[2], ins[3], ins[4], comment)
        elif k == "call":
            fn = self.invoke(j, comment)
            if ins[1] is not None:
                self.store(ins[1])
            elif fn.returnType is not None:
                self.emit("pop")  # the value is not used
        elif k == "return":
            if ins[1] is None:
                self.emit("return", comment)
            else:
                self.push(j, 0, comment)
                self.emit("ireturn")
        elif k == "print":
            fetch, dup = self.print_role[j]
            if fetch:
                if self.OUT in self.slots:
                    self.emit(slot_instruction("aload", self.slots[self.OUT]), comment)
                else:
                    self.emit(PRINT_STREAM, comment)
                comment = ""
            if dup:
                self.emit("dup", comment)  # System.out for the next print
                comment = ""
            if j in self.merged:
                self.emit(f"ldc {java_string(self.merged[j])}", comment)
                self.emit("invokevirtual java/io/PrintStream print (Ljava/lang/String;)V")
                return
            self.push(j, 0, comment)
            self.emit(f"invokevirtual java/io/PrintStream println ({'Z' if ins[1] == 'bool' else 'I'})V")
        elif self.increment(ins):
            name, amount = self.increment(ins)
            slot = self.slot(name)
            short = slot <= 255 and -128 <= amount <= 127
            self.emit(f"{'' if short else 'wide '}iinc {slot} {amount}", comment)
        else:  # copy / unary / binary into a variable or a slot temporary
            self.value(j, comment)
            self.store(ins[1])

    # -- the method ------------------------------------------------------------

    def generate(self) -> List[str]:
        if self.OUT in self.slots:
            self.emit(PRINT_STREAM, "System.out, kept in a slot")
            self.emit(slot_instruction("astore", self.slots[self.OUT]))
        for j in range(len(self.body)):
            if not self.inlined[j]:
                self.statement(j)
        last = self.code[-1][0].split()[0] if self.code else ""
        if last not in ENDS:
            # Code after the last label that is never reached (semantic.py
            # checked that every path returns) must still end the method:
            # the JVM verifier rejects code that could fall off the end.
            if self.fn.returnType is None:
                self.emit("return", "end of method")
            else:
                self.emit("iconst_0", "unreachable: every path returned already")
                self.emit("ireturn")
        if self.large:
            self.widen()

        lines = [f"; {source_signature(self.fn)}"]
        slots = ", ".join(f"{name} -> {slot}" for name, slot in self.slots.items())
        if slots:
            lines.append(f";   slots: {slots}")
        lines.append(f".method public static {declared_name(self.tac_name)} : {descriptor(self.fn)}")
        lines.append(f"    .code stack {self.max_stack()} locals {self.max_locals()}")
        for instruction, comment in self.code:
            text = f"    {instruction}" if instruction.endswith(":") else f"        {instruction}"
            if comment:
                text = f"{text:<39} ; {comment}"
            lines.append(text.rstrip())
        lines.append("    .end code")
        lines.append(".end method")
        return lines

    def widen(self) -> None:
        """Large form: every constant and branch target is reachable however
        big the method or the constant pool is. The stack effect is unchanged."""
        code: List[Tuple[str, str]] = []
        for instruction, comment in self.code:
            op, _, arg = instruction.partition(" ")
            if op == "ldc":
                code.append((f"ldc_w {arg}", comment))
            elif op == "goto":
                code.append((f"goto_w {arg}", comment))
            elif op in OPPOSITE:
                skip = f"Lw{len(code)}"  # unique: the index of this instruction
                code += [(f"{OPPOSITE[op]} {skip}", comment), (f"goto_w {arg}", ""), (f"{skip}:", "")]
            else:
                code.append((instruction, comment))
        self.code = code

    # -- .code stack N locals M ---------------------------------------------

    def effect(self, words: List[str]) -> int:
        op = words[0]
        if op == "wide":
            return self.effect(words[1:])
        if op == "invokestatic":
            fn = self.functions[words[2]]
            arguments = 1 if fn.name == "main" else len(fn.params)
            return -arguments + (0 if fn.returnType is None else 1)
        base = op.split("_")[0] if op.startswith(("iload_", "istore_", "aload_", "astore_")) else op
        if base not in STACK_EFFECT:
            raise CodegenError(f"no stack effect for {op}")
        return STACK_EFFECT[base]

    def max_stack(self) -> int:
        """Deepest operand stack, following the jumps: a label continues with
        the depth that the jumps to it (or the line before it) have."""
        at_label: Dict[str, int] = {}
        depth: Optional[int] = 0
        deepest = 0
        for instruction, _ in self.code:
            if instruction.endswith(":"):
                label = instruction[:-1]
                if depth is None:
                    depth = at_label.get(label, 0)
                elif at_label.setdefault(label, depth) != depth:
                    raise CodegenError(f"stack depth differs at {label} in {self.tac_name}")
                continue
            if depth is None:
                depth = 0  # unreachable code
            words = instruction.split()
            depth += self.effect(words)
            if depth < 0:
                raise CodegenError(f"operand stack underflow in {self.tac_name}")
            deepest = max(deepest, depth)
            if words[0] in BRANCHES and at_label.setdefault(words[-1], depth) != depth:
                raise CodegenError(f"stack depth differs at {words[-1]} in {self.tac_name}")
            if words[0] in ENDS:
                depth = None
        return deepest

    def max_locals(self) -> int:
        return max([self.arguments, *(slot + 1 for slot in self.slots.values())])


def generate(tac: str, program, large: bool = False, merge: bool = False) -> str:
    """Main.j text for the 3AC `tac` of the analyzed `program`
    (large=True: the form for very big methods or many constants)."""
    names = tacgen.function_names(program)  # source name -> 3AC name
    functions = {names[fn.name]: fn for fn in program.functions}
    lines = [
        "; Mini-Rust -> 3AC -> JVM assembly (Krakatau). Generated by jgen.py.",
        ".version 49 0",
        f".class public {CLASS_NAME}",
        ".super java/lang/Object",
    ]
    for tac_name, params, body in ir.parse(tac):
        if tac_name not in functions:
            raise CodegenError(f"3AC function {tac_name} is not in the AST")
        lines.append("")
        lines.extend(MethodGenerator(functions[tac_name], tac_name, params, body, functions,
                                     large, merge).generate())
    lines.append(".end class")
    return "\n".join(lines) + "\n"
