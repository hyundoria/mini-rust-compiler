"""Three-address code (3AC) generation from the analyzed Mini-Rust AST.

The input is the tree produced by mrs_parser.py after semantic.py has annotated it
(expression types, declaration ids on Param/VarDecl, `decl` on Identifier).

Naming (per function, matching the course example):
    variables / parameters   name_id      (e.g. n_0, f_0; every declaration
                                           has its own id, so shadowing is safe)
    temporaries              t1, t2, ...  (no underscore: never clash with name_id)
    labels                   L1, L2, ...

Translation rules:
    * Evaluation is left to right; call arguments are all evaluated first and
      then pushed with consecutive `param` lines, so nested calls never mix.
    * && and || use jumps (short-circuit); the right side runs only if needed.
    * if / else if / else and while become labels and jumps.
    * print chooses print_i32 or print_bool from the expression type.
    * Calls without a needed value are emitted as `call f, n`.
    * Nothing is computed at compile time: every operation in the source
      appears as an instruction in the output.
"""

from __future__ import annotations


# Words with a meaning in 3AC; a Mini-Rust function may legally use them as names.
TAC_RESERVED = {"func", "endfunc", "goto", "if", "ifFalse", "param", "call",
                "return", "print_i32", "print_bool"}

I32_BITS = 1 << 32
I32_MAX = (1 << 31) - 1

INDENT = "    "


def kind(node) -> str:
    return type(node).__name__


def strip_parens(node):
    while kind(node) == "ParenExpr":
        node = node.expr
    return node


def i32_constant(value: int) -> str:
    # 3AC constants must be in i32 range. The only valid source program with a
    # larger literal is -2147483648 (a negated 2147483648); two's complement
    # wrapping keeps it, and the negation instruction itself stays in the code.
    value %= I32_BITS
    if value > I32_MAX:
        value -= I32_BITS
    return str(value)


def function_names(program) -> dict:
    """Maps each source function name to its 3AC name (unchanged unless it is a
    3AC reserved word, which would make the .tac file unparsable)."""
    used = {fn.name for fn in program.functions}
    names = {}
    for fn in program.functions:
        name = fn.name
        if name in TAC_RESERVED:
            candidate = name + "_fn"
            while candidate in used or candidate in TAC_RESERVED:
                candidate += "_"
            used.add(candidate)
            name = candidate
        names[fn.name] = name
    return names


class FunctionGenerator:
    def __init__(self, fn, names: dict) -> None:
        self.fn = fn
        self.names = names
        self.code: List[str] = []
        self.temps = 0
        self.labels = 0

    # -- helpers ------------------------------------------------------------

    def emit(self, text: str) -> None:
        self.code.append(INDENT + text)

    def place(self, label: str) -> None:
        self.code.append(f"{label}:")

    def new_temp(self) -> str:
        self.temps += 1
        return f"t{self.temps}"

    def new_label(self) -> str:
        self.labels += 1
        return f"L{self.labels}"

    @staticmethod
    def variable(name: str, decl_id: int) -> str:
        return f"{name}_{decl_id}"

    # -- function -----------------------------------------------------------

    def generate(self) -> List[str]:
        fn = self.fn
        params = ", ".join(self.variable(p.name, p.id) for p in fn.params)
        lines = [f"func {self.names[fn.name]}({params})"]
        self.statements(fn.body.stmts)
        stmts = fn.body.stmts
        if fn.returnType is None and not (stmts and kind(stmts[-1]) == "ReturnStmt"):
            self.emit("return")
        lines.extend(self.code)
        lines.append("endfunc")
        return lines

    # -- statements ---------------------------------------------------------

    def statements(self, stmts) -> None:
        for stmt in stmts:
            self.statement(stmt)

    def statement(self, stmt) -> None:
        name = kind(stmt)
        if name == "VarDecl":
            value = self.expr(stmt.init)
            self.emit(f"{self.variable(stmt.name, stmt.id)} = {value}")
        elif name == "IfStmt":
            self.if_statement(stmt)
        elif name == "WhileStmt":
            start = self.new_label()
            end = self.new_label()
            self.place(start)
            cond = self.expr(stmt.cond)
            self.emit(f"ifFalse {cond} goto {end}")
            self.statements(stmt.body.stmts)
            self.emit(f"goto {start}")
            self.place(end)
        elif name == "ReturnStmt":
            if stmt.value is None:
                self.emit("return")
            else:
                self.emit(f"return {self.expr(stmt.value)}")
        elif name == "PrintStmt":
            value = self.expr(stmt.value)
            op = "print_bool" if stmt.value.type == "bool" else "print_i32"
            self.emit(f"{op} {value}")
        elif name == "ExprStmt":
            # The value (if any) is not used; calls and assignments still run.
            self.expr(stmt.expr, need_value=False)
        else:
            raise TypeError(f"unknown statement node {name}")

    def if_statement(self, stmt) -> None:
        cond = self.expr(stmt.cond)
        if stmt.else_ is None:
            end = self.new_label()
            self.emit(f"ifFalse {cond} goto {end}")
            self.statements(stmt.then.stmts)
            self.place(end)
            return
        other = self.new_label()
        end = self.new_label()
        self.emit(f"ifFalse {cond} goto {other}")
        self.statements(stmt.then.stmts)
        self.emit(f"goto {end}")
        self.place(other)
        if kind(stmt.else_) == "IfStmt":
            self.if_statement(stmt.else_)  # else if
        else:
            self.statements(stmt.else_.stmts)
        self.place(end)

    # -- expressions --------------------------------------------------------

    def expr(self, node, need_value: bool = True) -> Optional[str]:
        """Emits the code of an expression and returns the operand (a constant
        or a name) that holds its value, or None for an expression without one."""
        name = kind(node)
        if name == "IntLiteral":
            return i32_constant(node.value)
        if name == "BoolLiteral":
            return "1" if node.value else "0"
        if name == "Identifier":
            return self.variable(node.name, node.decl)
        if name == "ParenExpr":
            return self.expr(node.expr, need_value)
        if name == "UnaryExpr":
            operand = self.expr(node.operand)
            result = self.new_temp()
            self.emit(f"{result} = {node.op} {operand}")
            return result
        if name == "BinaryExpr":
            if node.op == "&&":
                return self.short_circuit(node, "ifFalse", "0")
            if node.op == "||":
                return self.short_circuit(node, "if", "1")
            left = self.expr(node.left)
            right = self.expr(node.right)
            result = self.new_temp()
            self.emit(f"{result} = {left} {node.op} {right}")
            return result
        if name == "CallExpr":
            return self.call(node, need_value)
        if name == "AssignExpr":
            target = strip_parens(node.target)
            value = self.expr(node.value)
            self.emit(f"{self.variable(target.name, target.decl)} = {value}")
            return None
        raise TypeError(f"unknown expression node {name}")

    def short_circuit(self, node, jump: str, decided: str) -> str:
        # a && b: if a is false the result is 0 without evaluating b.
        # a || b: if a is true  the result is 1 without evaluating b.
        left = self.expr(node.left)
        skip = self.new_label()
        end = self.new_label()
        self.emit(f"{jump} {left} goto {skip}")
        right = self.expr(node.right)
        result = self.new_temp()
        self.emit(f"{result} = {right}")
        self.emit(f"goto {end}")
        self.place(skip)
        self.emit(f"{result} = {decided}")
        self.place(end)
        return result

    def call(self, node, need_value: bool) -> Optional[str]:
        args = [self.expr(arg) for arg in node.args]
        for arg in args:
            self.emit(f"param {arg}")
        target = f"call {self.names[node.name]}, {len(args)}"
        if node.type is None or not need_value:
            self.emit(target)
            return None
        result = self.new_temp()
        self.emit(f"{result} = {target}")
        return result


def generate(program) -> str:
    names = function_names(program)
    blocks = [FunctionGenerator(fn, names).generate() for fn in program.functions]
    return "\n\n".join("\n".join(block) for block in blocks) + "\n"
