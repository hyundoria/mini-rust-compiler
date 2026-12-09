"""Semantic analysis of the Mini-Rust AST built by mrs_parser.py.

The analysis walks the tree in source order. It resolves every name to its
declaration, numbers the declarations of each function (parameters first, then
each `let`), computes the type of every expression ("i32", "bool", or None for
an expression with no value), and stops at the first semantic error.

Log lines (appended after the parser's ACCEPT):
    functions: main(), add(i32, i32) -> i32
    fn main
      declare mut total #0 : i32 (let)
      use total (token 16) -> #0
    OK                                   or   ERROR at N: <CODE> <message>

Nodes are matched by class name so that this module does not depend on how
mrs_parser.py was loaded.
"""

from __future__ import annotations



COMPARISON = {"==", "!=", "<", "<=", ">", ">="}
ARITHMETIC = {"+", "-", "*", "/"}
ORDERING = {"<", "<=", ">", ">="}
EQUALITY = {"==", "!="}
LOGICAL = {"&&", "||"}


class SemanticError(Exception):
    def __init__(self, line: int, code: str, message: str) -> None:
        super().__init__(f"{code} {message}")
        self.line = line
        self.code = code
        self.message = message


class Variable:
    def __init__(self, name: str, id: int, type: str, mutable: bool, kind: str) -> None:
        self.name = name
        self.id = id
        self.type = type
        self.mutable = mutable
        self.kind = kind  # "param" or "let"


def type_text(value_type: Optional[str]) -> str:
    return "no value" if value_type is None else value_type


def signature(fn) -> str:
    params = ", ".join(param.type for param in fn.params)
    result = f"{fn.name}({params})"
    if fn.returnType is not None:
        result += f" -> {fn.returnType}"
    return result


def kind(node) -> str:
    return type(node).__name__


def strip_parens(node):
    while kind(node) == "ParenExpr":
        node = node.expr
    return node


class Analyzer:
    def __init__(self, lines: List[str]) -> None:
        self.lines = lines
        self.depth = 0
        self.line = 1  # last node visited, for internal error reports
        self.functions: Dict[str, object] = {}
        self.scopes: List[Dict[str, Variable]] = []
        self.next_id = 0
        self.function = None

    # -- helpers ------------------------------------------------------------

    def emit(self, text: str) -> None:
        self.lines.append("  " * self.depth + text)

    def error(self, line: int, code: str, message: str) -> None:
        raise SemanticError(line, code, message)

    def lookup(self, name: str) -> Optional[Variable]:
        for scope in reversed(self.scopes):
            if name in scope:
                return scope[name]
        return None

    def declare(self, node, var_type: str, mutable: bool, decl_kind: str) -> None:
        variable = Variable(node.name, self.next_id, var_type, mutable, decl_kind)
        self.next_id += 1
        node.id = variable.id
        self.scopes[-1][node.name] = variable
        mut = "mut " if mutable else ""
        self.emit(f"declare {mut}{node.name} #{variable.id} : {var_type} ({decl_kind})")

    # -- program and functions ----------------------------------------------

    def analyze(self, program) -> None:
        for fn in program.functions:
            if fn.name in self.functions:
                self.error(fn.pos, "DUPLICATE", f"function '{fn.name}' is defined more than once")
            self.functions[fn.name] = fn
        listed = ", ".join(signature(fn) for fn in program.functions)
        self.emit("functions: " + (listed or "(none)"))

        main = self.functions.get("main")
        if main is None:
            self.error(1, "MAIN", "no main function")
        if main.params or main.returnType is not None:
            self.error(main.pos, "MAIN", "main must take no parameters and return no value")

        for fn in program.functions:
            self.analyze_function(fn)
        self.lines.append("OK")

    def analyze_function(self, fn) -> None:
        self.line = fn.pos
        self.emit(f"fn {fn.name}")
        self.function = fn
        self.next_id = 0
        self.scopes = [{}]
        self.depth = 1
        seen = set()
        for param in fn.params:
            self.line = param.pos
            if param.name in seen:
                self.error(param.pos, "DUPLICATE",
                           f"parameter '{param.name}' is declared more than once in '{fn.name}'")
            seen.add(param.name)
            self.declare(param, param.type, False, "param")
        # The body shares the parameters' depth; a `let` may shadow a parameter.
        self.statements(fn.body.stmts)
        self.depth = 0
        if fn.returnType is not None and not block_returns(fn.body):
            self.error(fn.pos, "MISSING_RETURN",
                       f"'{fn.name}' does not return a value on every path")

    # -- statements ---------------------------------------------------------

    def block(self, block) -> None:
        self.scopes.append({})
        self.depth += 1
        self.statements(block.stmts)
        self.depth -= 1
        self.scopes.pop()

    def statements(self, stmts) -> None:
        for stmt in stmts:
            self.statement(stmt)

    def statement(self, stmt) -> None:
        name = kind(stmt)
        if name == "VarDecl":
            self.line = stmt.pos
            init_type = self.expr(stmt.init)
            if init_type is None:
                self.error(stmt.pos, "TYPE_MISMATCH", f"'{stmt.name}' is initialized with no value")
            if stmt.type is not None and stmt.type != init_type:
                self.error(stmt.pos, "TYPE_MISMATCH",
                           f"'{stmt.name}' is declared {stmt.type} but initialized with {init_type}")
            # The JSON keeps the written type (null when omitted); the log shows the inferred one.
            self.declare(stmt, stmt.type or init_type, stmt.mutable, "let")
        elif name == "IfStmt":
            self.condition(stmt, "if")
            self.block(stmt.then)
            if stmt.else_ is not None:
                if kind(stmt.else_) == "IfStmt":
                    self.statement(stmt.else_)  # else if: same level as the first if
                else:
                    self.block(stmt.else_)
        elif name == "WhileStmt":
            self.condition(stmt, "while")
            self.block(stmt.body)
        elif name == "ReturnStmt":
            self.return_statement(stmt)
        elif name == "PrintStmt":
            self.line = stmt.pos
            if self.expr(stmt.value) is None:
                self.error(stmt.pos, "TYPE_MISMATCH", "print needs a value")
        elif name == "ExprStmt":
            self.expr(stmt.expr)  # any expression, including one with no value
        else:
            raise TypeError(f"unknown statement node {name}")

    def condition(self, stmt, keyword: str) -> None:
        self.line = stmt.pos
        cond_type = self.expr(stmt.cond)
        if cond_type != "bool":
            self.error(stmt.pos, "TYPE_MISMATCH",
                       f"{keyword} condition must be bool, found {type_text(cond_type)}")

    def return_statement(self, stmt) -> None:
        self.line = stmt.pos
        fn = self.function
        expected = fn.returnType
        if stmt.value is None:
            if expected is not None:
                self.error(stmt.pos, "TYPE_MISMATCH", f"'{fn.name}' must return {expected}")
            return
        value_type = self.expr(stmt.value)
        if expected is None:
            self.error(stmt.pos, "TYPE_MISMATCH", f"'{fn.name}' has no return type but returns a value")
        if value_type != expected:
            self.error(stmt.pos, "TYPE_MISMATCH",
                       f"'{fn.name}' must return {expected}, found {type_text(value_type)}")

    # -- expressions --------------------------------------------------------

    def expr(self, node) -> Optional[str]:
        node.type = self.expr_type(node)
        return node.type

    def expr_type(self, node) -> Optional[str]:
        name = kind(node)
        self.line = node.pos
        if name == "IntLiteral":
            return "i32"
        if name == "BoolLiteral":
            return "bool"
        if name == "Identifier":
            return self.identifier(node)
        if name == "ParenExpr":
            return self.expr(node.expr)
        if name == "UnaryExpr":
            return self.unary(node)
        if name == "BinaryExpr":
            return self.binary(node)
        if name == "CallExpr":
            return self.call(node)
        if name == "AssignExpr":
            return self.assign(node)
        raise TypeError(f"unknown expression node {name}")

    def identifier(self, node) -> str:
        variable = self.lookup(node.name)
        if variable is None:
            self.error(node.pos, "UNDECLARED_VAR", f"cannot find variable '{node.name}'")
        self.emit(f"use {node.name} (token {node.pos}) -> #{variable.id}")
        node.decl = variable.id
        return variable.type

    def unary(self, node) -> str:
        operand = self.expr(node.operand)
        expected = "i32" if node.op == "-" else "bool"
        if operand != expected:
            self.error(node.pos, "TYPE_MISMATCH",
                       f"operator '{node.op}' needs {expected}, found {type_text(operand)}")
        return expected

    def binary(self, node) -> str:
        op = node.op
        if op in COMPARISON and kind(node.left) == "BinaryExpr" and node.left.op in COMPARISON:
            self.error(node.pos, "CHAINED_COMPARISON",
                       f"comparison '{node.left.op}' cannot be chained with '{op}'")
        left = self.expr(node.left)
        right = self.expr(node.right)
        if op in ARITHMETIC:
            operand, result = "i32", "i32"
        elif op in ORDERING:
            operand, result = "i32", "bool"
        elif op in LOGICAL:
            operand, result = "bool", "bool"
        elif op in EQUALITY:
            operand, result = left, "bool"
        else:
            raise TypeError(f"unknown binary operator {op}")
        if left is None or left != operand or right != operand:
            self.error(node.pos, "TYPE_MISMATCH",
                       f"operator '{op}' cannot be applied to {type_text(left)} and {type_text(right)}")
        return result

    def call(self, node) -> Optional[str]:
        if self.lookup(node.name) is not None:
            self.error(node.pos, "NOT_A_FUNCTION", f"'{node.name}' is a variable, not a function")
        fn = self.functions.get(node.name)
        if fn is None:
            self.error(node.pos, "UNDECLARED_FUNC", f"cannot find function '{node.name}'")
        arg_types = [self.expr(arg) for arg in node.args]
        self.line = node.pos
        if len(arg_types) != len(fn.params):
            self.error(node.pos, "TYPE_MISMATCH",
                       f"'{fn.name}' takes {len(fn.params)} argument(s) but {len(arg_types)} given")
        for index, (arg_type, param) in enumerate(zip(arg_types, fn.params), 1):
            if arg_type != param.type:
                self.error(node.pos, "TYPE_MISMATCH",
                           f"argument {index} of '{fn.name}' must be {param.type}, "
                           f"found {type_text(arg_type)}")
        return fn.returnType

    def assign(self, node) -> None:
        # Errors about the left side are reported at it, without parentheses:
        # (x) = ... assigns x.
        target = strip_parens(node.target)
        if kind(target) != "Identifier":
            self.error(target.pos, "INVALID_ASSIGN", "left side of '=' is not a variable")
        if self.lookup(target.name) is None and target.name in self.functions:
            self.error(target.pos, "INVALID_ASSIGN", f"cannot assign to function '{target.name}'")
        target_type = self.expr(node.target)
        variable = self.lookup(target.name)
        if not variable.mutable:
            what = "parameter" if variable.kind == "param" else "variable"
            self.error(target.pos, "IMMUTABLE_ASSIGN",
                       f"cannot assign twice to immutable {what} '{target.name}'")
        value_type = self.expr(node.value)
        if value_type != target_type:
            self.error(target.pos, "TYPE_MISMATCH",
                       f"cannot assign {type_text(value_type)} to '{target.name}' of type {target_type}")
        return None  # an assignment has no value


# -- return paths -------------------------------------------------------------

def block_returns(block) -> bool:
    # Statements after a return are unreachable; any returning statement counts.
    return any(stmt_returns(stmt) for stmt in block.stmts)


def stmt_returns(stmt) -> bool:
    name = kind(stmt)
    if name == "ReturnStmt":
        return True
    if name == "IfStmt":
        # Only an if with an else whose branches all return; a while never counts.
        if stmt.else_ is None or not block_returns(stmt.then):
            return False
        if kind(stmt.else_) == "IfStmt":
            return stmt_returns(stmt.else_)
        return block_returns(stmt.else_)
    return False
