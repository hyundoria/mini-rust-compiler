"""Mini-Rust lexical analyzer (03), used by compiler.py.

Each token is written on its own line as TYPE('value'). Whitespace and
comments are skipped. The lexer deliberately does not perform parsing.

A character that no token can start with (@, #, a lone & or |, non-ASCII
characters such as an arrow, ...) becomes an ERROR_CHAR('c') token, and an
unterminated block comment becomes ERROR_CHAR('/*'). Lexing stops there: the
ERROR_CHAR is the last token (no EOF follows). The parser stops at it, and the
log ends with "ERROR at N: ERROR_CHAR('c')" (N = its line in tokens.txt).
"""

from __future__ import annotations


KEYWORDS = {
    "fn": "FN", "let": "LET", "mut": "MUT", "if": "IF",
    "else": "ELSE", "while": "WHILE", "return": "RETURN",
    "print": "PRINT", "i32": "I32", "bool": "BOOL",
    "true": "TRUE", "false": "FALSE",
}

OPERATORS = {
    "->": "ARROW", "==": "EQ", "!=": "NEQ", "<=": "LE", ">=": "GE",
    "&&": "AND", "||": "OR", "<": "LT", ">": "GT", "=": "ASSIGN",
    "+": "PLUS", "-": "MINUS", "*": "STAR", "/": "SLASH", "!": "NOT",
    "(": "LPAREN", ")": "RPAREN", "{": "LBRACE", "}": "RBRACE",
    ",": "COMMA", ":": "COLON", ";": "SEMI",
}


class Token:
    __slots__ = ('type', 'value', 'line', 'column',)

    def __init__(self, type: str, value: str, line: int, column: int) -> None:
        self.type = type
        self.value = value
        self.line = line
        self.column = column

    def __str__(self) -> str:
        # The assignment examples show token values in single quotes,
        # including the empty value of EOF.
        return f"{self.type}('{self.value}')"


def printable(ch: str) -> str:
    # Control and separator characters (form feed, U+2028, ...) would break the
    # one-token-per-line file, so they are written as their code point.
    return ch if ch.isprintable() else f"U+{ord(ch):04X}"


def tokenize(source: str) -> list[Token]:
    tokens: list[Token] = []
    i = 0
    line = 1
    column = 1
    length = len(source)

    def advance(count: int) -> None:
        nonlocal i, line, column
        for ch in source[i:i + count]:
            if ch == "\n":
                line += 1
                column = 1
            else:
                column += 1
        i += count

    while i < length:
        ch = source[i]
        if ch in " \t\r\n":
            advance(1)
            continue
        if source.startswith("//", i):
            while i < length and source[i] != "\n":
                advance(1)
            continue
        if source.startswith("/*", i):
            comment_line, comment_column = line, column
            advance(2)
            while i < length and not source.startswith("*/", i):
                advance(1)
            if i >= length:
                # The rest of the file is an unclosed comment.
                tokens.append(Token("ERROR_CHAR", "/*", comment_line, comment_column))
                return tokens
            advance(2)
            continue

        start_line, start_column = line, column
        matched = next((op for op in sorted(OPERATORS, key=len, reverse=True)
                        if source.startswith(op, i)), None)
        if matched is not None:
            tokens.append(Token(OPERATORS[matched], matched, start_line, start_column))
            advance(len(matched))
            continue

        if ch.isascii() and ch.isdigit():
            start = i
            while i < length and source[i].isascii() and source[i].isdigit():
                advance(1)
            value = source[start:i]
            tokens.append(Token("INT", value, start_line, start_column))
            continue

        if ch.isascii() and (ch.isalpha() or ch == "_"):
            start = i
            while i < length and source[i].isascii() and (source[i].isalnum() or source[i] == "_"):
                advance(1)
            value = source[start:i]
            tokens.append(Token(KEYWORDS.get(value, "ID"), value, start_line, start_column))
            continue

        # Undefined character: a lexical error, so lexing stops here.
        tokens.append(Token("ERROR_CHAR", printable(ch), start_line, start_column))
        return tokens

    tokens.append(Token("EOF", "", line, column))
    return tokens
