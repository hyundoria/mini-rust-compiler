#!/usr/bin/env python3
"""Mini-Rust compiler (Term Project 2: the End to End compiler of Term
Project 1 with an optimizer; Python 3.8 or later, nothing to install).

    ./run.sh <source file> <output folder>

Compiles one Mini-Rust source file (it is never run). With STEM the source
file name without its extension, these files are written to the output folder
(created when it does not exist):

    tokens.txt   lexer.py      token stream                          (03)
    STEM.log     mrs_parser.py parse trace + ACCEPT,
                 semantic.py   declarations / uses + OK, or ERROR    (09)
    ast.json     mrs_parser.py annotated AST                         (09)
    STEM.tac     tacgen.py     three-address code                    (11)
    Main.j       evaluator.py  the program run at compile time: Main prints
                               its output, or else
                 optimizer.py  optimized copy of the 3AC, then
                 jgen.py       JVM assembly                          (12)
    Main.class   krakatau_v1   bytecode                              (12)

A lexical, syntax or semantic error is written as the last line of STEM.log
("ERROR at N: ...", N = line of the token in tokens.txt) and compilation stops
there: no file of a later stage is written. These six files left by an earlier
run are removed first, so the folder always shows the latest compilation.
"""

from __future__ import annotations

import io
import sys
import os

# Compile time counts in Term Project 2: Python keeps the compiled modules in
# __pycache__ (when the folder is writable), so only the first run compiles
# the sources of the compiler and of krakatau_v1.
import evaluator
import lexer
import mrs_parser
import semantic
import tacgen

# optimizer.py and jgen.py are imported only when they are needed (a program
# that cannot be evaluated at compile time), which saves their loading time.

HERE = os.path.dirname(os.path.realpath(__file__))
KRAKATAU = os.path.join(HERE, "krakatau_v1")
STUDENT = "202202496"


def say(tag: str, message: str) -> None:
    # Screen output only; the graded results are the files.
    print(f"[{STUDENT}][{tag:_<6}] {message}", flush=True)


# Paths are handled with os.path (pathlib takes several milliseconds to load,
# and compile time counts in Term Project 2).

def file_name(path) -> str:
    name = os.path.basename(os.path.normpath(os.fspath(path)))
    return "" if name == "." else name


def file_stem(path) -> str:
    """The file name without its last suffix (as pathlib's PurePath.stem)."""
    name = file_name(path)
    dot = name.rfind(".")
    return name[:dot] if 0 < dot < len(name) - 1 else name


class Outputs:
    def __init__(self, folder, stem: str) -> None:
        self.tokens = os.path.join(folder, "tokens.txt")
        self.log = os.path.join(folder, f"{stem}.log")
        self.ast = os.path.join(folder, "ast.json")
        self.tac = os.path.join(folder, f"{stem}.tac")
        self.j = os.path.join(folder, "Main.j")
        self.cls = os.path.join(folder, "Main.class")

    def all(self) -> list:
        return [self.tokens, self.log, self.ast, self.tac, self.j, self.cls]


class JvmLimitError(Exception):
    """A valid program too big for one JVM method (javac: "code too large")."""


def assemble(j_text: str, quiet: bool = False) -> bytes:
    """Main.j text -> Main.class bytes with the course's Krakatau assembler.
    (Its assemble.py script writes files with Python 2 code, so the assembler
    module is called directly.) quiet: keep Krakatau's messages off stderr."""
    if str(KRAKATAU) not in sys.path:
        sys.path.insert(0, KRAKATAU)
    from Krakatau.assembler import parse as krakatau

    source = j_text.replace("\t", "  ") + "\n"
    stderr = sys.stderr
    if quiet:
        sys.stderr = io.StringIO()
    try:
        classes = list(krakatau.assemble(source, "Main.j", fatal=True))
    finally:
        sys.stderr = stderr
    if len(classes) != 1 or classes[0][0] not in ("Main", b"Main"):
        raise RuntimeError("Krakatau did not produce exactly one class Main")
    return classes[0][1]


def check_jvm_limits(class_bytes: bytes) -> None:
    # Krakatau writes a method of any size, but the JVM refuses code longer
    # than 65535 bytes and more than 255 parameters (ClassFormatError), so
    # such a class is not kept.
    from Krakatau.classfileformat.classdata import ClassData
    from Krakatau.classfileformat.reader import Reader

    cls = ClassData(Reader(class_bytes))
    for method in cls.methods:
        desc = cls.pool.getutf(method.desc).decode()
        slots = len(desc[1:desc.index(")")].replace("[Ljava/lang/String;", "A"))
        if slots > 255:  # (only I and Z parameters, one slot each; main: String[])
            name = cls.pool.getutf(method.name).decode()
            raise JvmLimitError(f"function {name} has {slots} parameters "
                                f"(a JVM method takes at most 255)")
        for attr in method.attributes:
            if cls.pool.getutf(attr.name) == b"Code":
                code = attr.stream()
                code.u16(), code.u16()  # max stack, max locals
                length = code.u32()
                if length > 65535:
                    name = cls.pool.getutf(method.name).decode()
                    raise JvmLimitError(f"method {name} is too large for the JVM "
                                        f"({length} bytes of code, limit 65535)")


def class_from(tac: str, tree) -> tuple[str, bytes]:
    """(Main.j text, Main.class bytes) for one 3AC text. The normal form
    follows the course rules (ldc, goto, ifeq, ...); only when Krakatau
    rejects it (more than 256 constants for ldc, or a branch farther than
    32767 bytes) is the large form with ldc_w / goto_w used. When prints of
    constants follow each other, the class printing each run as one string
    is made too, and the smaller class is kept."""
    import jgen

    made = []
    first_error = None
    for merge in (False, True):
        j_text = jgen.generate(tac, tree, merge=merge)
        if merge and made and j_text == made[0][0]:
            break  # no run of constant prints: the same class
        try:
            try:
                class_bytes = assemble(j_text, quiet=True)
            except Exception:  # noqa: BLE001 - Krakatau's AsssemblerError
                j_text = jgen.generate(tac, tree, large=True, merge=merge)
                class_bytes = assemble(j_text)
            check_jvm_limits(class_bytes)
        except Exception as error:  # noqa: BLE001 - keep the other form
            first_error = first_error or error
            continue
        made.append((j_text, class_bytes))
    if not made:
        raise first_error
    return min(made, key=lambda m: len(m[1]))


# False: never run the program at compile time (Main always computes).
RUN_AT_COMPILE_TIME = True

# Run time of the computing class, counted in bytes of class size when the
# two kinds of class are compared (about what one byte and one millisecond
# are worth in the scoring): 3AC instructions run per byte, and the extra
# cost of one println compared with printing all the output at once.
STEPS_PER_BYTE = 18_000
PRINTLN_BYTES = 0.03
CLASS_OVERHEAD = 230  # bytes of a printing Main class besides its code, at least


def build_class(tac: str, tree) -> tuple[str, bytes]:
    """The .tac file keeps the plain 3AC. A program evaluated at compile time
    (evaluator.py) can become a Main that prints its output. When a print
    instruction ran more than once (in a loop or a function), the class computing
    the output from the optimized 3AC can be smaller, so it is made too and
    the smaller one is used (its run time counted as a few bytes). A printing
    class is not even assembled when it cannot be the smaller one (a long
    output: the text alone is longer than the computing class). Should the
    computing class fail (inlining can make a method too big for the JVM),
    the copy optimized without inlining is used, and last the plain 3AC
    itself, so optimizing never stops a program that compiles without it."""
    known = evaluator.evaluate(tac) if RUN_AT_COMPILE_TIME else None
    if known is None:
        return compute_class(tac, tree)
    printed, divides_by_zero, steps, repeats = known
    computed = None
    if repeats:  # some print ran more than once: a loop may print it all
        try:
            computed = compute_class(tac, tree)
        except Exception:  # noqa: BLE001 - the printing class is fine
            computed = None
    best = None
    if computed is not None:
        cost = len(computed[1]) + steps / STEPS_PER_BYTE + len(printed) * PRINTLN_BYTES
        best = (cost, computed)
    text_length = sum(len(evaluator.line(*p)) for p in printed)
    for kind, least in (("string", text_length), ("values", 4 * len(printed))):
        if best is not None and CLASS_OVERHEAD + least >= best[0]:
            continue  # cannot be smaller: not even made
        j = evaluator.constant_class(kind, printed, divides_by_zero, steps)
        try:
            made = (j, assemble(j, quiet=True))
        except Exception:  # noqa: BLE001 - e.g. over 256 constants for ldc
            continue
        if best is None or len(made[1]) < best[0]:
            best = (len(made[1]), made)
    return best[1] if best is not None else compute_class(tac, tree)


def compute_class(tac: str, tree) -> tuple[str, bytes]:
    import optimizer

    tries = [lambda: optimizer.optimize(tac),
             lambda: optimizer.optimize(tac, inline=False),
             lambda: tac]
    first_error = None
    for make in tries:
        try:
            return class_from(make(), tree)
        except RecursionError:
            raise
        except Exception as error:  # noqa: BLE001 - try the next, simpler form
            first_error = first_error or error
    raise first_error


def write(path, text: str) -> None:
    with open(path, "w", encoding="utf-8") as file:
        file.write(text)


def compile_file(source, folder) -> int:
    source, folder = os.fspath(source), os.fspath(folder)
    out = Outputs(folder, file_stem(source))
    if os.path.realpath(source) in [os.path.realpath(p) for p in out.all()]:
        say("ERROR", f"the source file would be overwritten by an output file: {source}")
        return 2
    say("INFO", f"입력 파일 확인: {file_name(source)}")
    try:
        os.makedirs(folder, exist_ok=True)
        for path in out.all():
            if os.path.isfile(path):
                os.remove(path)  # results of an earlier run
    except OSError as error:
        say("ERROR", f"출력 폴더를 준비하지 못했습니다: {error}")
        return 2

    log: list[str] = []
    try:
        with open(source, encoding="utf-8") as file:
            text = file.read()
    except (OSError, UnicodeDecodeError) as error:
        log.append(f"ERROR at 1: INVALID('{error}')")
        write(out.log, "\n".join(log) + "\n")
        say("ERROR", f"소스 파일을 읽지 못했습니다: {error}")
        return 1

    # 1. Lexer -> tokens.txt (stops at an undefined character: ERROR_CHAR)
    say("INFO", "렉싱 중...")
    tokens = lexer.tokenize(text)
    write(out.tokens, "\n".join(map(str, tokens)) + "\n")
    if tokens[-1].type == "ERROR_CHAR":
        say("INFO", f"정의되지 않은 문자 → {tokens[-1]} 에서 렉싱 중단")
    else:
        say("ACCEPT", "렉싱 성공")

    # 2. Parser (reads tokens.txt as in 05~09) -> parse trace
    say("INFO", "파싱 중...")
    parser = mrs_parser.Parser(mrs_parser.read_tokens(out.tokens))
    stage = "syntax"
    analyzer = None
    try:
        tree = parser.parse()
        say("ACCEPT", "파싱 성공")

        # 3. Semantic analysis -> declarations / uses, OK
        stage = "semantic"
        say("INFO", "의미 분석 중...")
        analyzer = semantic.Analyzer(parser.lines)
        analyzer.analyze(tree)
        say("ACCEPT", "의미 분석 성공")
        write(out.ast, mrs_parser.ast_json(tree))
        say("INFO", f"AST 파일 생성 완료: {file_name(out.ast)}")

        # 4. 3AC, 5. JVM assembly, 6. bytecode
        stage = "backend"
        tac = tacgen.generate(tree)
        write(out.tac, tac)
        say("INFO", f"3AC 파일 생성 완료: {file_name(out.tac)}")
        say("INFO", "어셈블리 생성 및 Class 파일 생성 중 (Krakatau 실행 중)...")
        j_text, class_bytes = build_class(tac, tree)
        write(out.j, j_text)
        say("INFO", f"어셈블리 파일 생성 완료: {file_name(out.j)}")
        with open(out.cls, "wb") as file:
            file.write(class_bytes)
    except mrs_parser.ParseError as error:
        # A lexical error comes first: when the lexer stopped at an undefined
        # character, that is the error even if the parser failed on an earlier
        # token (e.g. "boo@l" fails at ID('boo')).
        token = next((t for t in parser.tokens if t.kind == "ERROR_CHAR"), error.token)
        parser.lines.append(mrs_parser.error_line(token))
        what = "어휘 오류" if token.kind == "ERROR_CHAR" else "문법 오류"
        return finish(out, parser.lines, f"{what}: {parser.lines[-1]}")
    except semantic.SemanticError as error:
        parser.lines.append(f"ERROR at {error.line}: {error.code} {error.message}")
        return finish(out, parser.lines, f"의미 오류: {parser.lines[-1]}")
    except Exception as error:  # noqa: BLE001 - also RecursionError, Krakatau errors
        # Not an input error (a valid program reached this point) but nesting
        # too deep for Python, a method too big for the JVM, or a compiler
        # bug. The log must still end with ERROR, and no file of the failed
        # stage is kept.
        if not isinstance(error, (RecursionError, JvmLimitError)):
            import traceback  # only for this unexpected case

            traceback.print_exc()
        lines = parser.lines
        if lines and lines[-1] == "OK":
            lines.pop()  # the log must end with ERROR, not OK
        line = analyzer.line if analyzer is not None else parser.current.line
        if isinstance(error, RecursionError):
            reason = "program is nested too deeply"
        elif isinstance(error, JvmLimitError):
            reason = str(error)
        else:
            reason = f"{stage} stage failed"
        lines.append(f"ERROR at {line}: INTERNAL {reason}")
        for path in (out.j, out.cls):  # never keep a half-made Main.j / Main.class
            if os.path.isfile(path):
                os.remove(path)
        return finish(out, lines, f"내부 오류: {lines[-1]}")

    write(out.log, "\n".join(parser.lines) + "\n")
    say("INFO", f"로그 파일 생성 완료: {file_name(out.log)}")
    say("DONE", f"바이트코드 파일 생성 완료: {file_name(out.cls)}")
    return 0


def finish(out: Outputs, lines: list, message: str) -> int:
    write(out.log, "\n".join(lines) + "\n")
    say("ERROR", message)
    say("INFO", f"로그 파일 생성 완료: {file_name(out.log)}")
    return 1


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(f"usage: {argv[0]} <source file> <output folder>", file=sys.stderr)
        return 2
    return compile_file(argv[1], argv[2])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
