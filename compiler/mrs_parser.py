"""Mini-Rust recursive-descent parser (05, 07, 09), used by compiler.py.
(Named mrs_parser so that it never clashes with the old standard-library
`parser` module of Python 3.9 and earlier.)

Reads the token stream written by the lexer, writes the parse trace (log
lines) and builds the AST. semantic.py annotates the AST afterwards and
ast_json() turns it into the ast.json text.
"""

from __future__ import annotations

import re
import sys


# The grammar is recursive (notably nested expressions and else-if chains).
# Leave enough headroom for valid but deeply nested token streams so that an
# input error can still be converted into the required log file.
sys.setrecursionlimit(20000)

# Python 3.11+ (and security backports) refuse int <-> str conversions of more
# than 4300 digits. INT tokens have no length limit in the grammar, and both
# int() and json.dumps() perform such a conversion, so lift the limit.
if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(0)


TOKEN_LINE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\('(.*)'\)$")


class Token:
    __slots__ = ('kind', 'value', 'line',)

    def __init__(self, kind: str, value: str, line: int) -> None:
        self.kind = kind
        self.value = value
        self.line = line

    def __str__(self) -> str:
        return f"{self.kind}('{self.value}')"


class ParseError(Exception):
    def __init__(self, token: Token) -> None:
        super().__init__(str(token))
        self.token = token


# ---------------------------------------------------------------------------
# AST nodes. JSON is the key order of the AST specification (07 fields plus the
# 09 fields type / id / decl). Fields filled by the semantic analysis default
# to None; `pos` is the token number (token file line) used in error reports
# and is not written to the JSON. A trailing underscore only avoids Python
# keywords ("else_" is written as "else").
# ---------------------------------------------------------------------------

class Node:
    JSON: tuple = ()

    def to_dict(self) -> dict:
        result: dict = {"node": type(self).__name__}
        for key in self.JSON:
            result[key] = _to_json_value(getattr(self, "else_" if key == "else" else key))
        return result


def _to_json_value(value):
    if isinstance(value, Node):
        return value.to_dict()
    if isinstance(value, list):
        return [_to_json_value(item) for item in value]
    return value


class Program(Node):
    JSON = ("functions",)

    def __init__(self, functions: List[FnDecl]) -> None:
        self.functions = functions


class FnDecl(Node):
    JSON = ("name", "params", "returnType", "body")

    def __init__(self, name: str, params: List[Param], returnType: Optional[str], body: Block, pos: int = 0) -> None:
        self.name = name
        self.params = params
        self.returnType = returnType
        self.body = body
        self.pos = pos


class Param(Node):
    JSON = ("name", "type", "id")

    def __init__(self, name: str, type: str, id: Optional[int] = None, pos: int = 0) -> None:
        self.name = name
        self.type = type
        self.id = id
        self.pos = pos


class Block(Node):
    JSON = ("stmts",)

    def __init__(self, stmts: List[Node]) -> None:
        self.stmts = stmts


class VarDecl(Node):
    JSON = ("name", "mutable", "type", "id", "init")

    def __init__(self, name: str, mutable: bool, type: Optional[str], init: Node, id: Optional[int] = None, pos: int = 0) -> None:
        self.name = name
        self.mutable = mutable
        self.type = type
        self.init = init
        self.id = id
        self.pos = pos


class IfStmt(Node):
    JSON = ("cond", "then", "else")

    def __init__(self, cond: Node, then: Block, else_: Optional[Union[Block, IfStmt]], pos: int = 0) -> None:
        self.cond = cond
        self.then = then
        self.else_ = else_
        self.pos = pos


class WhileStmt(Node):
    JSON = ("cond", "body")

    def __init__(self, cond: Node, body: Block, pos: int = 0) -> None:
        self.cond = cond
        self.body = body
        self.pos = pos


class ReturnStmt(Node):
    JSON = ("value",)

    def __init__(self, value: Optional[Node], pos: int = 0) -> None:
        self.value = value
        self.pos = pos


class PrintStmt(Node):
    JSON = ("value",)

    def __init__(self, value: Node, pos: int = 0) -> None:
        self.value = value
        self.pos = pos


class ExprStmt(Node):
    JSON = ("expr",)

    def __init__(self, expr: Node) -> None:
        self.expr = expr


class AssignExpr(Node):
    JSON = ("type", "target", "value")

    def __init__(self, target: Node, value: Node, type: Optional[str] = None, pos: int = 0) -> None:
        self.target = target
        self.value = value
        self.type = type
        self.pos = pos


class BinaryExpr(Node):
    JSON = ("op", "type", "left", "right")

    def __init__(self, op: str, left: Node, right: Node, type: Optional[str] = None, pos: int = 0) -> None:
        self.op = op
        self.left = left
        self.right = right
        self.type = type
        self.pos = pos


class UnaryExpr(Node):
    JSON = ("op", "type", "operand")

    def __init__(self, op: str, operand: Node, type: Optional[str] = None, pos: int = 0) -> None:
        self.op = op
        self.operand = operand
        self.type = type
        self.pos = pos


class CallExpr(Node):
    JSON = ("name", "type", "args")

    def __init__(self, name: str, args: List[Node], type: Optional[str] = None, pos: int = 0) -> None:
        self.name = name
        self.args = args
        self.type = type
        self.pos = pos


class Identifier(Node):
    JSON = ("name", "decl", "type")

    def __init__(self, name: str, decl: Optional[int] = None, type: Optional[str] = None, pos: int = 0) -> None:
        self.name = name
        self.decl = decl
        self.type = type
        self.pos = pos


class IntLiteral(Node):
    JSON = ("value", "type")

    def __init__(self, value: int, type: Optional[str] = None, pos: int = 0) -> None:
        self.value = value
        self.type = type
        self.pos = pos


class BoolLiteral(Node):
    JSON = ("value", "type")

    def __init__(self, value: bool, type: Optional[str] = None, pos: int = 0) -> None:
        self.value = value
        self.type = type
        self.pos = pos


class ParenExpr(Node):
    JSON = ("type", "expr")

    def __init__(self, expr: Node, type: Optional[str] = None, pos: int = 0) -> None:
        self.expr = expr
        self.type = type
        self.pos = pos


def read_tokens(path) -> list[Token]:
    # utf-8-sig also accepts token files saved with a UTF-8 byte order mark.
    with open(path, encoding="utf-8-sig") as file:
        text = file.read()
    tokens: list[Token] = []
    for line_number, raw in enumerate(text.splitlines(), 1):
        stripped = raw.strip()
        if not stripped:
            continue
        match = TOKEN_LINE.fullmatch(stripped)
        if match is None:
            tokens.append(Token("INVALID", stripped, line_number))
            continue
        tokens.append(Token(match.group(1), match.group(2), line_number))
    if not tokens:
        # Keep the useful empty-file behavior: an empty token stream represents
        # the empty program in the same way as a lexer-produced EOF stream.
        tokens.append(Token("EOF", "", 1))
    elif tokens[-1].kind != "EOF":
        # Do not invent EOF after a non-empty stream. The parser must report
        # that the token stream itself is malformed.
        tokens.append(Token("MISSING_EOF", "", len(text.splitlines()) + 1))
    return tokens


class Level:
    """Context manager of Parser.production (contextlib is not loaded: it
    takes milliseconds, and compile time counts)."""
    __slots__ = ("parser",)

    def __init__(self, parser: "Parser") -> None:
        self.parser = parser

    def __enter__(self) -> None:
        self.parser.depth += 1

    def __exit__(self, *error) -> None:
        self.parser.depth -= 1


class Parser:
    def __init__(self, tokens: list[Token]) -> None:
        self.tokens = tokens
        self.position = 0
        self.depth = 0
        self.lines: list[str] = []

    @property
    def current(self) -> Token:
        if self.position >= len(self.tokens):
            return self.tokens[-1]
        return self.tokens[self.position]

    def emit(self, text: str) -> None:
        self.lines.append("  " * self.depth + text)

    def production(self, name: str) -> "Level":
        """with self.production(name): the trace lines written inside are
        indented one level deeper."""
        self.emit(name)
        return Level(self)

    def fail(self) -> None:
        raise ParseError(self.current)

    def accept(self, kind: str) -> Optional[Token]:
        token = self.current
        if token.kind != kind:
            return None
        self.emit(str(token))
        self.position += 1
        return token

    def expect(self, kind: str) -> Token:
        token = self.accept(kind)
        if token is None:
            self.fail()
        return token

    def parse(self) -> Program:
        program = self.program()
        self.lines.append("ACCEPT")
        return program

    # program ::= decl* EOF ;
    def program(self) -> Program:
        with self.production("program"):
            functions = []
            while self.current.kind == "FN":
                functions.append(self.decl())
            self.expect("EOF")
            if self.position != len(self.tokens):
                self.fail()
            return Program(functions)

    # decl ::= fnDecl ;
    def decl(self) -> FnDecl:
        with self.production("decl"):
            return self.fn_decl()

    # fnDecl ::= 'fn' ID '(' params? ')' ( '->' type )? block ;
    def fn_decl(self) -> FnDecl:
        with self.production("fnDecl"):
            self.expect("FN")
            name = self.expect("ID")
            self.expect("LPAREN")
            params = self.params() if self.current.kind != "RPAREN" else []
            self.expect("RPAREN")
            return_type = self.type_name() if self.accept("ARROW") else None
            body = self.block()
            return FnDecl(name.value, params, return_type, body, pos=name.line)

    # params ::= param ( ',' param )* ;
    def params(self) -> list[Param]:
        with self.production("params"):
            params = [self.param()]
            while self.accept("COMMA"):
                params.append(self.param())
            return params

    # param ::= ID ':' type ;
    def param(self) -> Param:
        with self.production("param"):
            name = self.expect("ID")
            self.expect("COLON")
            return Param(name.value, self.type_name(), pos=name.line)

    # type ::= 'i32' | 'bool' ;
    def type_name(self) -> str:
        with self.production("type"):
            if self.current.kind not in {"I32", "BOOL"}:
                self.fail()
            return self.expect(self.current.kind).value

    # block ::= '{' stmt* '}' ;
    def block(self) -> Block:
        with self.production("block"):
            self.expect("LBRACE")
            stmts = []
            while self.current.kind not in {"RBRACE", "EOF"}:
                stmts.append(self.stmt())
            self.expect("RBRACE")
            return Block(stmts)

    # stmt ::= letStmt | ifStmt | whileStmt | returnStmt | printStmt | exprStmt ;
    def stmt(self) -> Node:
        with self.production("stmt"):
            if self.current.kind == "LET":
                return self.let_stmt()
            if self.current.kind == "IF":
                return self.if_stmt()
            if self.current.kind == "WHILE":
                return self.while_stmt()
            if self.current.kind == "RETURN":
                return self.return_stmt()
            if self.current.kind == "PRINT":
                return self.print_stmt()
            return self.expr_stmt()

    # letStmt ::= 'let' 'mut'? ID ( ':' type )? '=' expr ';' ;
    def let_stmt(self) -> VarDecl:
        with self.production("letStmt"):
            let = self.expect("LET")
            mutable = self.accept("MUT") is not None
            name = self.expect("ID").value
            var_type = self.type_name() if self.accept("COLON") else None
            self.expect("ASSIGN")
            init = self.expr()
            self.expect("SEMI")
            return VarDecl(name, mutable, var_type, init, pos=let.line)

    # ifStmt ::= 'if' expr block ( 'else' ( block | ifStmt ) )? ;
    def if_stmt(self) -> IfStmt:
        with self.production("ifStmt"):
            keyword = self.expect("IF")
            cond = self.expr()
            then = self.block()
            otherwise = None
            if self.accept("ELSE"):
                if self.current.kind == "IF":
                    otherwise = self.if_stmt()
                else:
                    otherwise = self.block()
            return IfStmt(cond, then, otherwise, pos=keyword.line)

    # whileStmt ::= 'while' expr block ;
    def while_stmt(self) -> WhileStmt:
        with self.production("whileStmt"):
            keyword = self.expect("WHILE")
            cond = self.expr()
            return WhileStmt(cond, self.block(), pos=keyword.line)

    # returnStmt ::= 'return' expr? ';' ;
    def return_stmt(self) -> ReturnStmt:
        with self.production("returnStmt"):
            keyword = self.expect("RETURN")
            value = self.expr() if self.current.kind != "SEMI" else None
            self.expect("SEMI")
            return ReturnStmt(value, pos=keyword.line)

    # printStmt ::= 'print' '(' expr ')' ';' ;
    def print_stmt(self) -> PrintStmt:
        with self.production("printStmt"):
            keyword = self.expect("PRINT")
            self.expect("LPAREN")
            value = self.expr()
            self.expect("RPAREN")
            self.expect("SEMI")
            return PrintStmt(value, pos=keyword.line)

    # exprStmt ::= expr ';' ;
    def expr_stmt(self) -> ExprStmt:
        with self.production("exprStmt"):
            expr = self.expr()
            self.expect("SEMI")
            return ExprStmt(expr)

    # expr ::= assignExpr ;
    def expr(self) -> Node:
        with self.production("expr"):
            return self.assign_expr()

    # assignExpr ::= logicalOrExpr ( '=' assignExpr )? ;
    def assign_expr(self) -> Node:
        with self.production("assignExpr"):
            start = self.current  # first token of the assignment target
            target = self.logical_or_expr()
            if self.accept("ASSIGN"):
                # Right-associative: a = b = 1 is a = (b = 1).
                return AssignExpr(target, self.assign_expr(), pos=start.line)
            return target

    # logicalOrExpr ::= logicalAndExpr ( '||' logicalAndExpr )* ;
    def logical_or_expr(self) -> Node:
        with self.production("logicalOrExpr"):
            left = self.logical_and_expr()
            while self.current.kind == "OR":
                op = self.expect("OR")
                left = BinaryExpr(op.value, left, self.logical_and_expr(), pos=op.line)
            return left

    # logicalAndExpr ::= equalityExpr ( '&&' equalityExpr )* ;
    def logical_and_expr(self) -> Node:
        with self.production("logicalAndExpr"):
            left = self.equality_expr()
            while self.current.kind == "AND":
                op = self.expect("AND")
                left = BinaryExpr(op.value, left, self.equality_expr(), pos=op.line)
            return left

    # equalityExpr ::= additiveExpr ((EQ|NEQ|LT|LE|GT|GE) additiveExpr)* ;
    def equality_expr(self) -> Node:
        with self.production("equalityExpr"):
            left = self.additive_expr()
            while self.current.kind in {"EQ", "NEQ", "LT", "LE", "GT", "GE"}:
                op = self.expect(self.current.kind)
                left = BinaryExpr(op.value, left, self.additive_expr(), pos=op.line)
            return left

    # additiveExpr ::= multiplicativeExpr ((PLUS|MINUS) multiplicativeExpr)* ;
    def additive_expr(self) -> Node:
        with self.production("additiveExpr"):
            left = self.multiplicative_expr()
            while self.current.kind in {"PLUS", "MINUS"}:
                op = self.expect(self.current.kind)
                left = BinaryExpr(op.value, left, self.multiplicative_expr(), pos=op.line)
            return left

    # multiplicativeExpr ::= unaryExpr ((STAR|SLASH) unaryExpr)* ;
    def multiplicative_expr(self) -> Node:
        with self.production("multiplicativeExpr"):
            left = self.unary_expr()
            while self.current.kind in {"STAR", "SLASH"}:
                op = self.expect(self.current.kind)
                left = BinaryExpr(op.value, left, self.unary_expr(), pos=op.line)
            return left

    # unaryExpr ::= '-' unaryExpr | '!' unaryExpr | primaryExpr ;
    def unary_expr(self) -> Node:
        with self.production("unaryExpr"):
            if self.current.kind in {"MINUS", "NOT"}:
                op = self.expect(self.current.kind)
                return UnaryExpr(op.value, self.unary_expr(), pos=op.line)
            return self.primary_expr()

    # primaryExpr ::= ID ('(' args? ')')? | INT | true | false | '(' expr ')' ;
    def primary_expr(self) -> Node:
        with self.production("primaryExpr"):
            name = self.accept("ID")
            if name is not None:
                if self.accept("LPAREN"):
                    args = self.args() if self.current.kind != "RPAREN" else []
                    self.expect("RPAREN")
                    return CallExpr(name.value, args, pos=name.line)
                return Identifier(name.value, pos=name.line)
            if self.current.kind == "INT":
                token = self.expect("INT")
                return IntLiteral(int(token.value), pos=token.line)
            if self.current.kind in {"TRUE", "FALSE"}:
                token = self.expect(self.current.kind)
                return BoolLiteral(token.kind == "TRUE", pos=token.line)
            paren = self.accept("LPAREN")
            if paren is not None:
                expr = self.expr()
                self.expect("RPAREN")
                return ParenExpr(expr, pos=paren.line)
            self.fail()

    # args ::= expr ( ',' expr )* ;
    def args(self) -> list[Node]:
        with self.production("args"):
            args = [self.expr()]
            while self.accept("COMMA"):
                args.append(self.expr())
            return args


def error_line(token: Token) -> str:
    # A token the grammar cannot accept, including the lexer's ERROR_CHAR('c').
    return f"ERROR at {token.line}: {token}"


def ast_json(tree: Program) -> str:
    """The annotated AST (after semantic analysis) as the ast.json text, the
    same text as json.dumps(tree.to_dict(), indent=2, ensure_ascii=False)
    (written here because loading json takes a millisecond)."""
    parts: list = []
    _write_json(tree.to_dict(), "", parts)
    parts.append("\n")
    return "".join(parts)


_JSON_ESCAPES = {"\\": "\\\\", '"': '\\"', "\b": "\\b", "\f": "\\f", "\n": "\\n",
                 "\r": "\\r", "\t": "\\t"}


def _json_string(text: str) -> str:
    if text.isidentifier():  # names, types: nothing to escape
        return f'"{text}"'
    return '"' + "".join(_JSON_ESCAPES.get(c) or (f"\\u{ord(c):04x}" if c < " " else c)
                         for c in text) + '"'


def _write_json(value, indent: str, parts: list) -> None:
    if isinstance(value, dict):
        if not value:
            parts.append("{}")
            return
        inner = indent + "  "
        parts.append("{")
        separator = "\n"
        for key, item in value.items():
            parts.append(f"{separator}{inner}{_json_string(key)}: ")
            _write_json(item, inner, parts)
            separator = ",\n"
        parts.append(f"\n{indent}}}")
    elif isinstance(value, list):
        if not value:
            parts.append("[]")
            return
        inner = indent + "  "
        parts.append("[")
        separator = "\n"
        for item in value:
            parts.append(separator + inner)
            _write_json(item, inner, parts)
            separator = ",\n"
        parts.append(f"\n{indent}]")
    elif value is True:
        parts.append("true")
    elif value is False:
        parts.append("false")
    elif value is None:
        parts.append("null")
    elif isinstance(value, int):
        parts.append(int.__repr__(value))
    else:
        parts.append(_json_string(value))
