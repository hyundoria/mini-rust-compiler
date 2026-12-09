"""3AC optimizer (back end, between the .tac file and Main.j).

The .tac file stays the plain translation of the 11 rules; this pass rewrites
a copy of it for jgen.py. Every pass keeps what a program does: the printed
output, the order of calls and prints, and where a division by zero stops the
program. Passes, repeated until nothing changes:

  propagate   constant and copy propagation (data flow over the whole
              function), constant folding with i32 wrapping, algebraic
              identities (x + 0, x * 1, x * 0, ...), branches on known values
  thread      a jump into "L: ifFalse t goto X" right after t = value jumps
              straight to where that test leads (&& / || used as conditions)
  jumps       unreachable code, jumps to jumps, jumps to the next line,
              "if c goto A; goto B; A:" -> "ifFalse c goto B; A:", unused labels
  coalesce    t = <expr>; x = t   ->  x = <expr>     (t used only there)
  fuse        t = a < b; ifFalse t goto L  ->  if a >= b goto L
              t = ! a;  ifFalse t goto L  ->  if a goto L
  remainder   t = a / b; u = t * b; if u == a  ->  u = a % b; if u == 0
              and a - a / b * b  ->  a % b
  dead        assignments whose value is never used (liveness); a call is
              kept and only loses its result, a division that may divide by
              zero is kept
  cse         inside a block, an operation already computed is reused
  reassociate inside a block, a tree of +, -, * by constants is a sum of
              coefficient * name + constant (exact, as i32 wraps) and is
              computed again in fewer operations, invariant names first
Once per function, around those:
  tail calls  return f(args) inside f  ->  parameters = args; goto start
  tail copies a goto to a short piece of code gets a copy of it; for a while
              loop the test moves to the bottom (one jump less per iteration)
  hoisting    loop-invariant operations move before the loop (into a new
              temporary when their name is assigned elsewhere too)
  variables   last: after v = t, later reads of t read v, so that
              t = a + b; v = t; if t < c  becomes  v = a + b; if v < c
And for the whole program: calls of small functions that call nothing, and
the only call of a function that is not recursive, are replaced by a copy of
its body (inlining); a function then called nowhere is dropped.
"""

from __future__ import annotations

import itertools

import ir

I32 = 1 << 32


def wrap(value: int) -> int:
    return (value + (1 << 31)) % I32 - (1 << 31)


def divide(a: int, b: int) -> int:
    quotient = abs(a) // abs(b)  # Java and 3AC: truncate toward zero
    return wrap(quotient if (a < 0) == (b < 0) else -quotient)


def compare(a: int, op: str, b: int) -> bool:
    return {"<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b, "==": a == b, "!=": a != b}[op]


def fold(op: str, a: int, b: int) -> Optional[int]:
    if op in ir.RELOPS:
        return int(compare(a, op, b))
    if op == "/":
        return None if b == 0 else divide(a, b)
    if op == "%":  # Java irem: the sign of a (never overflows)
        return None if b == 0 else (abs(a) % abs(b)) * (-1 if a < 0 else 1)
    return wrap({"+": a + b, "-": a - b, "*": a * b}[op])


# ---------------------------------------------------------------- control flow

def blocks_of(body: list) -> List[list]:
    """Basic blocks: a block starts at its labels and ends at a jump/return."""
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
    return blocks


def successors(blocks: List[list]) -> List[List[int]]:
    where = {ins[1]: n for n, block in enumerate(blocks) for ins in block if ins[0] == "label"}
    result = []
    for n, block in enumerate(blocks):
        last = block[-1]
        following = [n + 1] if n + 1 < len(blocks) else []
        if last[0] == "goto":
            result.append([where[last[1]]])
        elif last[0] in ir.JUMPS:
            result.append([where[last[-1]]] + following)
        elif last[0] == "return":
            result.append([])
        else:
            result.append(following)
    return result


def flatten(blocks: List[list]) -> list:
    return [ins for block in blocks for ins in block]


# ---------------------------------------------------------------- propagation

def read_before_written(blocks) -> set:
    """Names some block reads before assigning them: the only names whose
    values flow from one block into another."""
    names = set()
    for block in blocks:
        written = set()
        for ins in block:
            names.update(o for o in ir.used(ins) if isinstance(o, str) and o not in written)
            name = ir.defined(ins)
            if name is not None:
                written.add(name)
    return names


def forward(blocks, succ, entry, transfer, meet, keep=None):
    """Forward data flow. Returns the state at the start of every block
    (None: the block cannot be reached). Only names in `keep` are passed from
    block to block (a name no other block reads needs no entry state)."""
    state_in: List[Optional[dict]] = [None] * len(blocks)
    state_in[0] = entry
    # Sweeps in reverse postorder: a block comes after the blocks that lead
    # to it (except along loops), so each sweep is linear and few are needed.
    order, seen, stack = [], {0}, [(0, iter(succ[0]))]
    while stack:
        n, children = stack[-1]
        child = next((c for c in children if c not in seen), None)
        if child is None:
            order.append(n)
            stack.pop()
        else:
            seen.add(child)
            stack.append((child, iter(succ[child])))
    order.reverse()
    changed = True
    while changed:
        changed = False
        for n in order:
            state = dict(state_in[n])
            for ins in blocks[n]:
                transfer(state, ins)
            if keep is not None:
                state = {k: v for k, v in state.items() if k in keep}
            for s in succ[n]:
                merged = state if state_in[s] is None else meet(state_in[s], state)
                if merged != state_in[s]:
                    state_in[s] = merged
                    changed = True
    return state_in


NOT_CONSTANT = "?"


def meet_constants(a: dict, b: dict) -> dict:
    # A name missing from a state has no value on that path yet (it is assigned
    # before every use in a valid program), so the other path decides.
    result = dict(a)
    for name, value in b.items():
        if name in result and result[name] != value:
            result[name] = NOT_CONSTANT
        elif name not in result:
            result[name] = value
    return result


def meet_copies(a: dict, b: dict) -> dict:
    return {name: source for name, source in a.items() if b.get(name) == source}


def evaluate(state: dict, ins):
    """The constant an instruction assigns, if known (else NOT_CONSTANT)."""
    value = lambda o: o if isinstance(o, int) else state.get(o, NOT_CONSTANT)
    if ins[0] == "copy":
        return value(ins[2])
    if ins[0] == "unary":
        v = value(ins[3])
        if isinstance(v, int):
            return wrap(-v) if ins[2] == "-" else int(v == 0)
    if ins[0] == "binary":
        a, b = value(ins[2]), value(ins[4])
        if isinstance(a, int) and isinstance(b, int):
            result = fold(ins[3], a, b)
            return NOT_CONSTANT if result is None else result
        if ins[3] == "*" and 0 in (a, b):
            return 0
    return NOT_CONSTANT


def constant_transfer(state: dict, ins) -> None:
    name = ir.defined(ins)
    if name is not None:
        state[name] = evaluate(state, ins)


def copy_transfer(state: dict, ins) -> None:
    name = ir.defined(ins)
    if name is None:
        return
    for key in [k for k, v in state.items() if name in (k, v)]:
        del state[key]
    if ins[0] == "copy" and isinstance(ins[2], str) and ins[2] != name:
        state[name] = state.get(ins[2], ins[2])


def simplify(ins):
    """Constant folding and algebraic identities on one instruction whose
    known operands are already constants."""
    k = ins[0]
    if k == "unary" and isinstance(ins[3], int):
        return ("copy", ins[1], wrap(-ins[3]) if ins[2] == "-" else int(ins[3] == 0))
    if k == "binary":
        dst, a, op, b = ins[1:]
        if isinstance(a, int) and isinstance(b, int):
            result = fold(op, a, b)
            return ins if result is None else ("copy", dst, result)
        if (op == "+" and b == 0) or (op in "-" and b == 0) or (op in "*/" and b == 1):
            return ("copy", dst, a)
        if op in "+*" and a == (0 if op == "+" else 1):
            return ("copy", dst, b)
        if op == "*" and 0 in (a, b) or op == "%" and b in (1, -1):
            return ("copy", dst, 0)
        if (op in "*/" and b == -1) or (op == "*" and a == -1):
            return ("unary", dst, "-", a if b == -1 else b)
        if op == "-" and a == 0:
            return ("unary", dst, "-", b)
        if a == b and isinstance(a, str) and op in ("-", "==", "!=", "<", "<=", ">", ">="):
            return ("copy", dst, int(op in ("==", "<=", ">=")) if op != "-" else 0)
    if k in ("iffalse", "if") and isinstance(ins[1], int):
        taken = (ins[1] == 0) == (k == "iffalse")
        return ("goto", ins[2]) if taken else None
    if k == "ifrel":
        a, op, b, label = ins[1:]
        if isinstance(a, int) and isinstance(b, int):
            return ("goto", label) if compare(a, op, b) else None
        if a == b and isinstance(a, str):
            return ("goto", label) if op in ("==", "<=", ">=") else None
    return ins


def propagate(params: List[str], body: list) -> list:
    blocks = blocks_of(body)
    succ = successors(blocks)
    entry = {p: NOT_CONSTANT for p in params}
    keep = read_before_written(blocks)
    constants = forward(blocks, succ, entry, constant_transfer, meet_constants, keep)
    copies = forward(blocks, succ, {}, copy_transfer, meet_copies, keep)
    result = []
    for block, const_state, copy_state in zip(blocks, constants, copies):
        if const_state is None:
            continue  # unreachable
        const_state, copy_state = dict(const_state), dict(copy_state)
        for ins in block:
            def substitute(o):
                if isinstance(o, str):
                    value = const_state.get(o, NOT_CONSTANT)
                    if isinstance(value, int):
                        return value
                    return copy_state.get(o, o)
                return o
            new = simplify(ir.replace_uses(ins, substitute))
            constant_transfer(const_state, ins)
            copy_transfer(copy_state, ins)
            if new is not None:
                result.append(new)
    return result


# ---------------------------------------------------------------- jumps

class Labels:
    def __init__(self, body: list) -> None:
        used = [int(i[1][1:]) for i in body if i[0] == "label" and i[1][1:].isdigit()]
        self.counter = itertools.count(max(used, default=0) + 1)

    def new(self) -> str:
        return f"L{next(self.counter)}"


def thread(body: list, labels: Labels) -> list:
    """t = v; (goto) L: ifFalse t goto X  ->  jump on v directly.

    A "test block" is one or more labels followed by ifFalse t / if t. A
    predecessor that has just done t = v and then jumps (or falls) into it
    can take the test's decision itself: if v is a constant it jumps straight
    to the test's target or past the test, else it tests v."""
    tests = {}  # label of a test block -> index of its test
    for k, ins in enumerate(body):
        if ins[0] in ("iffalse", "if") and isinstance(ins[1], str):
            start = k
            while start > 0 and body[start - 1][0] == "label":
                start -= 1
                tests[body[start][1]] = k

    def test_entered(j: int) -> Optional[int]:
        """Index of the test that instruction j jumps or falls into right
        after an assignment to the tested name, or None."""
        ins = body[j]
        if j == 0 or body[j - 1][0] != "copy":
            return None
        if ins[0] == "goto" and ins[1] in tests:
            k = tests[ins[1]]
        elif ins[0] == "label" and ins[1] in tests:
            k = tests[ins[1]]  # falls in: j is the first label of the block
        else:
            return None
        return k if body[j - 1][1] == body[k][1] else None

    entered = {j: k for j in range(len(body)) if (k := test_entered(j)) is not None}
    after = {}  # test index -> label just after the test (existing or new)
    for k in set(entered.values()):
        has_label = k + 1 < len(body) and body[k + 1][0] == "label"
        after[k] = body[k + 1][1] if has_label else labels.new()

    result: list = []
    for j, ins in enumerate(body):
        if j in entered:
            k = entered[j]
            test, value = body[k], body[j - 1][2]
            if isinstance(value, int):
                taken = (value == 0) == (test[0] == "iffalse")
                result.append(("goto", test[2] if taken else after[k]))
            else:
                result += [(test[0], value, test[2]), ("goto", after[k])]
            if ins[0] == "goto":
                continue  # replaced; a label (fall-in) stays for other paths
        result.append(ins)
        if j in after and not (j + 1 < len(body) and body[j + 1] == ("label", after[j])):
            result.append(("label", after[j]))
    return result


def tidy_jumps(body: list) -> list:
    blocks = blocks_of(body)
    succ = successors(blocks)
    reachable, work = {0}, [0]
    while work:
        for s in succ[work.pop()]:
            if s not in reachable:
                reachable.add(s)
                work.append(s)
    body = flatten(b for n, b in enumerate(blocks) if n in reachable)

    # Where control really goes from a label (following labels and gotos).
    position = {x[1]: n for n, x in enumerate(body) if x[0] == "label"}

    def final(label: str) -> str:
        seen = set()
        while label not in seen:
            seen.add(label)
            i = position[label]
            while i < len(body) and body[i][0] == "label":
                i += 1
            if i < len(body) and body[i][0] == "goto":
                label = body[i][1]
            else:
                break
        return label

    body = [ir.retarget(x, final(x[-1])) if x[0] in ir.JUMPS else x for x in body]

    result: list = []
    for n, ins in enumerate(body):
        if ins[0] in ir.JUMPS:
            # A jump to a label that directly follows does nothing.
            i = n + 1
            while i < len(body) and body[i][0] == "label" and body[i][1] != ins[-1]:
                i += 1
            if i < len(body) and body[i] == ("label", ins[-1]):
                continue
            # if c goto A; goto B; A:  ->  ifFalse c goto B; A:
            if (ins[0] in ("iffalse", "if", "ifrel") and n + 2 < len(body)
                    and body[n + 1][0] == "goto" and body[n + 2] == ("label", ins[-1])):
                body[n + 1] = negate(ins, body[n + 1][1])
                continue
        result.append(ins)
    targets = {x[-1] for x in result if x[0] in ir.JUMPS}
    return [x for x in result if x[0] != "label" or x[1] in targets]


def negate(ins, label: str):
    if ins[0] == "iffalse":
        return ("if", ins[1], label)
    if ins[0] == "if":
        return ("iffalse", ins[1], label)
    return ("ifrel", ins[1], ir.NEGATE[ins[2]], ins[3], label)


# ---------------------------------------------------------------- local rewrites

def counts(body: list):
    defs: Dict[str, int] = {}
    uses: Dict[str, int] = {}
    for ins in body:
        name = ir.defined(ins)
        if name is not None:
            defs[name] = defs.get(name, 0) + 1
        for o in ir.used(ins):
            if isinstance(o, str):
                uses[o] = uses.get(o, 0) + 1
    return defs, uses


def coalesce_and_fuse(body: list) -> list:
    defs, uses = counts(body)
    single = lambda t: ir.is_temp(t) and defs.get(t) == 1 and uses.get(t) == 1
    result: list = []
    i = 0
    while i < len(body):
        ins = body[i]
        nxt = body[i + 1] if i + 1 < len(body) else None
        t = ir.defined(ins)
        if nxt is not None and t is not None and single(t):
            if nxt[0] == "copy" and nxt[2] == t:
                result.append((ins[0], nxt[1]) + tuple(ins[2:]))
                i += 2
                continue
            # - - x and ! ! x are x (also for -2147483648, and bools are 0 / 1)
            if ins[0] == "unary" and nxt[0] == "unary" and nxt[2] == ins[2] and nxt[3] == t:
                result.append(("copy", nxt[1], ins[3]))
                i += 2
                continue
            if nxt[0] in ("iffalse", "if") and nxt[1] == t:
                if ins[0] == "binary" and ins[3] in ir.RELOPS:
                    op = ins[3] if nxt[0] == "if" else ir.NEGATE[ins[3]]
                    result.append(("ifrel", ins[2], op, ins[4], nxt[2]))
                    i += 2
                    continue
                if ins[0] == "unary" and ins[2] == "!":
                    result.append(("iffalse" if nxt[0] == "if" else "if", ins[3], nxt[2]))
                    i += 2
                    continue
        result.append(ins)
        i += 1
    return result


def eliminate_dead(body: list) -> list:
    blocks = blocks_of(body)
    succ = successors(blocks)
    live_in = [set() for _ in blocks]
    changed = True
    while changed:
        changed = False
        for n in reversed(range(len(blocks))):
            live = set().union(*(live_in[s] for s in succ[n])) if succ[n] else set()
            for ins in reversed(blocks[n]):
                name = ir.defined(ins)
                if name is not None:
                    live.discard(name)
                live.update(o for o in ir.used(ins) if isinstance(o, str))
            if live != live_in[n]:
                live_in[n] = live
                changed = True
    result = []
    for n, block in enumerate(blocks):
        live = set().union(*(live_in[s] for s in succ[n])) if succ[n] else set()
        kept = []
        for ins in reversed(block):
            name = ir.defined(ins)
            if name is not None and name not in live:
                if ins[0] == "copy" and ins[2] == name or ir.is_pure(ins):
                    continue
                if ins[0] == "call":
                    ins = ("call", None, ins[2], ins[3])
            elif ins[0] == "copy" and ins[2] == ins[1]:
                continue  # x = x
            name = ir.defined(ins)
            if name is not None:
                live.discard(name)
            live.update(o for o in ir.used(ins) if isinstance(o, str))
            kept.append(ins)
        result.extend(reversed(kept))
    return result


class Temps:
    """Fresh temporaries tN, numbered after the ones a function already has."""

    def __init__(self, body: list) -> None:
        numbers = [int(o[1:]) for ins in body for o in [ir.defined(ins), *ir.used(ins)]
                   if ir.is_temp(o)]
        self.counter = itertools.count(max(numbers, default=0) + 1)

    def new(self) -> str:
        return f"t{next(self.counter)}"


def remainders(body: list) -> list:
    """t = a / b; u = t * b; if u == a  ->  u = a % b; if u == 0  (also !=, and
    u = (t * b == a) as a value). Mini-Rust has no %, so "is a a multiple of b"
    is written a / b * b == a; Java guarantees (a / b) * b + a % b == a, so both
    tests agree for every a and b, and both divide by zero exactly when b == 0.
    Everything happens inside one block, with a, b and t not assigned between."""
    defs, uses = counts(body)
    body = list(body)
    removed = set()
    for block_start, block in block_ranges(body):
        for u_at in range(block_start, block_start + len(block)):
            ins = body[u_at]
            if not (ins[0] == "binary" and ins[3] == "*"):
                continue
            u = ins[1]
            for t, b in ((ins[2], ins[4]), (ins[4], ins[2])):
                if not (ir.is_temp(t) and defs.get(t) == 1):
                    continue
                d_at = next((k for k in range(u_at - 1, block_start - 1, -1)
                             if ir.defined(body[k]) == t), None)
                if d_at is None or not (body[d_at][0] == "binary" and body[d_at][3] == "/"
                                        and body[d_at][4] == b):
                    continue
                a = body[d_at][2]
                if not (ir.is_temp(u) and defs.get(u) == 1 and uses.get(u) == 1):
                    continue
                c_at = next((k for k in range(u_at + 1, block_start + len(block))
                             if u in ir.used(body[k])), None)
                if c_at is None:
                    continue
                test = body[c_at]
                if test[0] == "ifrel":
                    sides, op = (test[1], test[3]), test[2]
                elif test[0] == "binary":
                    sides, op = (test[2], test[4]), test[3]
                else:
                    continue
                if op not in ("==", "!=") or sorted(map(str, sides)) != sorted(map(str, (u, a))) or u == a:
                    continue
                watched = {x for x in (a, b, t) if isinstance(x, str)}
                if any(ir.defined(body[k]) in watched for k in range(d_at + 1, c_at) if k != u_at):
                    continue
                body[u_at] = ("binary", u, a, "%", b)
                if test[0] == "ifrel":
                    body[c_at] = ("ifrel", u, op, 0, test[4])
                else:
                    body[c_at] = ("binary", test[1], u, op, 0)
                # t only fed this test: drop the division (the remainder fails
                # in its place, with nothing observable in between).
                if uses.get(t) == 1 and all(ir.is_pure(body[k]) or body[k][0] == "label"
                                            for k in range(d_at + 1, u_at)):
                    removed.add(d_at)
                break
    for block_start, block in block_ranges(body):
        for v_at in range(block_start, block_start + len(block)):
            found = remainder_of(body, block_start, v_at, defs, uses)
            if found is None:
                continue
            a, b, t, u_at, d_at = found
            if removed & {v_at, u_at, d_at}:
                continue
            body[v_at] = ("binary", body[v_at][1], a, "%", b)
            removed.add(u_at)
            if uses.get(t) == 1 and all(ir.is_pure(body[k]) or body[k][0] == "label"
                                        for k in range(d_at + 1, v_at) if k != u_at):
                removed.add(d_at)
    return [ins for k, ins in enumerate(body) if k not in removed]


def remainder_of(body: list, block_start: int, v_at: int, defs: dict, uses: dict):
    """v = a - u with u = t * b (or b * t, or t * -b added) and t = a / b in the
    same block: v is a % b (Java: a - (a / b) * b == a % b for all a and b,
    wrapping included, and both fail exactly when b == 0). Returns
    (a, b, t, where u is computed, where t is computed) or None."""
    ins = body[v_at]
    if ins[0] != "binary" or ins[3] not in ("-", "+"):
        return None
    pairs = [(ins[2], ins[4])] if ins[3] == "-" else [(ins[2], ins[4]), (ins[4], ins[2])]
    for a, u in pairs:
        if not (ir.is_temp(u) and defs.get(u) == 1 and uses.get(u) == 1):
            continue
        u_at = next((k for k in range(v_at - 1, block_start - 1, -1)
                     if ir.defined(body[k]) == u), None)
        if u_at is None or body[u_at][0] != "binary" or body[u_at][3] != "*":
            continue
        for t, m in ((body[u_at][2], body[u_at][4]), (body[u_at][4], body[u_at][2])):
            if not (ir.is_temp(t) and defs.get(t) == 1):
                continue
            d_at = next((k for k in range(u_at - 1, block_start - 1, -1)
                         if ir.defined(body[k]) == t), None)
            if d_at is None or body[d_at][0] != "binary" or body[d_at][3] != "/" \
                    or body[d_at][2] != a:
                continue
            b = body[d_at][4]
            if ins[3] == "-" and m != b:
                continue
            if ins[3] == "+" and not (isinstance(m, int) and isinstance(b, int)
                                      and wrap(-b) == m):
                continue
            watched = {x for x in (a, b, t) if isinstance(x, str)}
            if any(ir.defined(body[k]) in watched for k in range(d_at + 1, v_at)):
                continue
            return a, b, t, u_at, d_at
    return None


def block_ranges(body: list):
    start = 0
    for block in blocks_of(body):
        yield start, block
        start += len(block)


TAIL_LIMIT = 6  # instructions copied in place of one goto


def duplicate_tails(body: list, labels: Labels, temps: Temps) -> list:
    """Copy a short piece of code in place of a goto to it (one pass).

    goto L; X: ... L: <code> if c goto X; Y:   (a while loop's back edge)
        ->  <code> ifFalse c goto Y; X:        (loop test at the bottom)
    goto L; ... L: <code> goto M / return            ->  <code> goto M / return
    Each loop iteration then does one jump fewer. Temporaries made and used
    only inside the copy get new names; nothing else changes."""
    position = {x[1]: n for n, x in enumerate(body) if x[0] == "label"}
    defs, uses = counts(body)
    plans = {}  # goto index -> (first, last) index range of the piece to copy
    after = {}  # index of a copied conditional jump -> label of the line after it
    for i, ins in enumerate(body):
        if ins[0] != "goto":
            continue
        j = position[ins[1]]
        while j < len(body) and body[j][0] == "label":
            j += 1
        first = j
        while j < len(body) and j - first < TAIL_LIMIT and body[j][0] != "label":
            if body[j][0] in ir.JUMPS or body[j][0] == "return":
                break
            j += 1
        if j >= len(body) or j - first >= TAIL_LIMIT or body[j][0] == "label":
            continue
        if first <= i <= j:
            continue  # the goto is inside the piece itself
        last = body[j]
        if last[0] in ("iffalse", "if", "ifrel"):
            following = set()
            k = i + 1
            while k < len(body) and body[k][0] == "label":
                following.add(body[k][1])
                k += 1
            if last[-1] not in following:
                continue  # inverting the test would not save the jump
            if j not in after:
                has_label = j + 1 < len(body) and body[j + 1][0] == "label"
                after[j] = body[j + 1][1] if has_label else labels.new()
        plans[i] = (first, j)

    result: list = []
    for i, ins in enumerate(body):
        if i in plans:
            first, last = plans[i]
            piece = body[first:last + 1]
            renamed = fresh_names(piece, defs, uses, temps)
            piece = [ir.replace_uses(x, lambda o: renamed.get(o, o)) for x in piece]
            piece = [rename_destination(x, renamed) for x in piece]
            if last in after:
                piece[-1] = negate(piece[-1], after[last])
            result.extend(piece)
            continue
        result.append(ins)
        if i in after and not (i + 1 < len(body) and body[i + 1] == ("label", after[i])):
            result.append(("label", after[i]))
    return result


def fresh_names(piece: list, defs: dict, uses: dict, temps: Temps) -> dict:
    """Temporaries assigned (before any use) and used only inside piece."""
    seen, local_defs, local_uses, renamed = set(), {}, {}, {}
    defined_first = set()
    for ins in piece:
        for o in ir.used(ins):
            if isinstance(o, str):
                local_uses[o] = local_uses.get(o, 0) + 1
                seen.add(o)
        name = ir.defined(ins)
        if name is not None:
            local_defs[name] = local_defs.get(name, 0) + 1
            if name not in seen:
                defined_first.add(name)
            seen.add(name)
    for name in defined_first:
        if (ir.is_temp(name) and defs.get(name) == local_defs[name]
                and uses.get(name, 0) == local_uses.get(name, 0)):
            renamed[name] = temps.new()
    return renamed


def rename_destination(ins, renamed: dict):
    name = ir.defined(ins)
    if name in renamed:
        return (ins[0], renamed[name]) + tuple(ins[2:])
    return ins


def eliminate_tail_calls(name: str, params: List[str], body: list,
                         labels: Labels, temps: Temps) -> list:
    """t = call f(args); return t  inside f  ->  params = args; goto start.
    The recursion becomes a loop (same results, no stack growth)."""
    if name == "main":
        return body
    hits = [k for k in range(len(body) - 1)
            if body[k][0] == "call" and body[k][2] == name
            and body[k + 1] == ("return", body[k][1])]
    if not hits:
        return body
    start = labels.new()
    result: list = [("label", start)]
    skip = set()
    for k, ins in enumerate(body):
        if k in skip:
            continue
        if k in hits:
            # All arguments are read before any parameter is assigned.
            fresh = [temps.new() for _ in params]
            result += [("copy", t, a) for t, a in zip(fresh, ins[3])]
            result += [("copy", p, t) for p, t in zip(params, fresh)]
            result.append(("goto", start))
            skip.add(k + 1)
            continue
        result.append(ins)
    return result


COMMUTATIVE = ("+", "*", "==", "!=")


def expression_key(ins):
    if ins[0] == "unary":
        return ("unary", ins[2], ins[3])
    a, op, b = ins[2], ins[3], ins[4]
    if op in COMMUTATIVE and repr(b) < repr(a):
        a, b = b, a
    return ("binary", op, a, b)


def common_subexpressions(body: list) -> list:
    """Inside a block, an operation already computed on the same operands
    (none of them assigned since) reuses that value: t2 = a * b  ->  t2 = t1.
    Then propagation and dead code removal leave one computation. A division
    is reused too: the first one already divided by the same value."""
    result: list = []
    available: Dict[tuple, str] = {}  # expression -> name holding its value
    operations: Dict[str, int] = {}    # temporary -> operations computing it
    mentions: Dict[str, set] = {}      # name -> expressions that hold or read it
    for ins in body:
        if ins[0] == "label":
            available.clear()
            operations.clear()
            mentions.clear()
        new = ins
        if ins[0] in ("binary", "unary"):
            work = 1 + sum(operations.get(o, 0) for o in ir.used(ins) if ir.is_temp(o))
            key = expression_key(ins)
            holder = available.get(key)
            # Reusing one operation kept in a temporary saves nothing (the
            # temporary then needs a slot), and x = x + c is one iinc.
            if (holder is not None and holder != ins[1]
                    and not (ins[0] == "binary" and ins[1] in (ins[2], ins[4]))):
                new = ("copy", ins[1], holder)
            elif ir.is_temp(ins[1]):
                operations[ins[1]] = work
        name = ir.defined(new)
        if name is not None:
            for key in mentions.pop(name, ()):
                available.pop(key, None)
            if new[0] in ("binary", "unary") and name not in ir.used(new):
                key = expression_key(new)
                available[key] = name
                for o in (name, *key[1:]):
                    if isinstance(o, str):
                        mentions.setdefault(o, set()).add(key)
        result.append(new)
        if new[0] in ir.JUMPS or new[0] == "return":
            available.clear()
            mentions.clear()
    return result


def loop_assigned(blocks, succ) -> list:
    """For each block inside a loop, the names assigned in the innermost loop
    holding it (None for a block in no loop)."""
    preds: List[List[int]] = [[] for _ in blocks]
    for n, targets in enumerate(succ):
        for t in targets:
            preds[t].append(n)
    loops = []
    for n in range(len(blocks)):
        for h in succ[n]:
            if h > n:
                continue
            loop = {h, n}
            work = [n] if n != h else []
            while work:
                for p in preds[work.pop()]:
                    if p not in loop:
                        loop.add(p)
                        work.append(p)
            loops.append(loop)
    result = []
    for n in range(len(blocks)):
        holding = [loop for loop in loops if n in loop]
        if not holding:
            result.append(None)
            continue
        inner = min(holding, key=len)
        result.append({ir.defined(x) for m in inner for x in blocks[m]} - {None})
    return result


TREE_LIMIT = 300  # operations in one tree reassociate looks at, at most


def reassociate(body: list, temps: "Temps", loose: bool = False) -> list:
    """Inside a block, a tree of +, -, * by constants and unary - (operands
    that are temporaries computed in the block) is a sum of coefficient * name
    plus a constant; i32 arithmetic wraps, so this is exact. It is computed
    again when that takes fewer operations:
        t = s + 58; u = t + 2*i; v = u + 49; w = v - (2*i + 1)  ->  w = s + 106 + i
    Names not assigned in the loop come first, with the constant, so that
    their part is one value hoist_invariants can move out. loose (once, after
    hoisting): count that part as free in a loop, and also look into
    temporaries used more than once."""
    defs, uses = counts(body)
    blocks = blocks_of(body)
    assigned_in_loop = loop_assigned(blocks, successors(blocks))
    result: list = []
    for block, in_loop in zip(blocks, assigned_in_loop):
        local = {ir.defined(x) for x in block} - {None}
        if in_loop is not None:
            steady = lambda a, _l=in_loop: a not in _l
        else:
            steady = lambda a, _l=local: a not in _l and defs.get(a, 0) <= 1
        forms: dict = {}    # temporary -> (form, constant, atoms with versions, members)
        version: dict = {}  # name -> how often assigned so far in this block
        info = {}
        absorbed_once = set()  # single-use temporaries inside a bigger tree
        for k, ins in enumerate(block):
            def form_of(o):
                if isinstance(o, int):
                    return {}, o, {}
                known = forms.get(o)
                if (known is not None and (uses.get(o) == 1 or loose)
                        and len(known[3]) < TREE_LIMIT
                        and all(version.get(a, 0) == v for a, v in known[2])):
                    return known[0], known[1], known[3]
                return {o: 1}, 0, {}
            lf = None
            if ins[0] == "unary" and ins[2] == "-":
                f, c, m = form_of(ins[3])
                lf = ({x: -y for x, y in f.items()}, -c, m)
            elif ins[0] == "binary" and ins[3] in ("+", "-", "*"):
                fa, ca, ma = form_of(ins[2])
                fb, cb, mb = form_of(ins[4])
                members = dict(ma)
                members.update(mb)
                if ins[3] == "*":
                    if fa and fb:
                        lf = None
                    else:
                        if not fb:
                            fa, ca, fb, cb = fb, cb, fa, ca
                        lf = ({x: wrap(y * ca) for x, y in fb.items()}, wrap(cb * ca), members)
                else:
                    sign = 1 if ins[3] == "+" else -1
                    f = dict(fa)
                    for x, y in fb.items():
                        f[x] = wrap(f.get(x, 0) + sign * y)
                    lf = (f, wrap(ca + sign * cb), members)
            name = ir.defined(ins)
            if lf is not None:
                f, c, members = lf
                f = {x: y for x, y in f.items() if y}
                members = dict(members)
                for o in ir.used(ins):
                    if isinstance(o, str) and o in forms and form_of(o)[0] is forms[o][0]:
                        members[forms[o][4]] = None
                        if uses.get(o) == 1:
                            absorbed_once.add(o)
                info[k] = (f, c, members)
            if name is not None:
                version[name] = version.get(name, 0) + 1
            if lf is not None and ir.is_temp(name) and defs.get(name) == 1:
                f, c, members = info[k]
                forms[name] = (f, c, tuple((a, version.get(a, 0)) for a in f), members, k)
        replace = {}
        for k, (f, c, members) in info.items():
            ins = block[k]
            name = ir.defined(ins)
            if name in absorbed_once:
                continue  # part of a bigger tree
            if loose:
                refs: Dict[str, int] = {}
                for m in list(members) + [k]:
                    for o in ir.used(block[m]):
                        if isinstance(o, str):
                            refs[o] = refs.get(o, 0) + 1
                ops = 1 + sum(1 for m in members if refs.get(block[m][1], 0) == uses.get(block[m][1]))
            else:
                ops = 1 + len(members)  # all used once, inside this tree
            code, prefix = emit_linear(name, f, c, steady, temps)
            new_ops = sum(1 for x in code if x[0] != "copy")
            if loose and in_loop is not None:
                new_ops -= prefix
            if new_ops < ops:
                replace[k] = code
        for k, x in enumerate(block):
            result.extend(replace.get(k, [x]))
    return result


def emit_linear(dst, f, c, steady, temps):
    """(instructions computing dst = sum of coefficient * name + c, how many
    of them only combine steady names and the constant)."""
    c = wrap(c)
    terms = sorted(f.items(), key=lambda t: (not steady(t[0]), t[0] != dst, str(t[0])))
    if not terms:
        return [("copy", dst, c)], 0
    code: list = []
    acc = None
    prefix = None

    def add(op, value):
        nonlocal acc
        if acc is None:
            if op == "+":
                acc = value
                return
            t = temps.new()
            code.append(("unary", t, "-", value))
        else:
            t = temps.new()
            code.append(("binary", t, acc, op, value))
        acc = t

    for a, x in terms:
        if prefix is None and not steady(a):
            if c:
                add("+", c)
                c = 0
            prefix = len(code)
        if x == 1:
            add("+", a)
        elif x == -1:
            add("-", a)
        else:
            t = temps.new()
            code.append(("binary", t, a, "*", x))
            add("+", t)
    if c:
        add("+", c)
    if prefix is None:
        prefix = 0  # all steady: nothing to gain from moving part of it
    if code and code[-1][1] == acc:
        code[-1] = (code[-1][0], dst) + code[-1][2:]
    else:
        code.append(("copy", dst, acc))
    return code, prefix


def hoist_invariants(body: list) -> list:
    """Loop-invariant code motion. In a loop with one entry (its header, the
    target of the back edge, entered from outside only by falling in from
    the line before), an operation is moved to just before the header when
    its operands are not assigned inside the loop, it cannot fail (no division
    by a value that may be 0) and its destination is assigned nowhere else in
    the function: it then gets the same value once instead of every time."""
    temps = Temps(body)
    for _ in range(100):
        blocks = blocks_of(body)
        succ = successors(blocks)
        preds: List[List[int]] = [[] for _ in blocks]
        for n, targets in enumerate(succ):
            for t in targets:
                preds[t].append(n)
        defs, _ = counts(body)
        moved = None
        for n in range(len(blocks)):
            for h in succ[n]:
                if h > n or h == 0:
                    continue
                loop = {h, n}
                work = [n] if n != h else []
                while work:
                    for p in preds[work.pop()]:
                        if p not in loop:
                            loop.add(p)
                            work.append(p)
                if 0 in loop:
                    continue
                if any(p not in loop for m in loop if m != h for p in preds[m]):
                    continue  # entered somewhere else than its header
                if [p for p in preds[h] if p not in loop] != [h - 1]:
                    continue
                last = blocks[h - 1][-1]
                if last[0] in ("goto", "return") or ir.jump_target(last) in {
                        x[1] for x in blocks[h] if x[0] == "label"}:
                    continue  # no fall-in edge to put the code on
                assigned = {ir.defined(x) for m in loop for x in blocks[m]} - {None}
                chosen = []
                split = {}  # id of x = invariant operation -> x = t, t computed before the loop
                progress = True
                while progress:
                    progress = False
                    for m in sorted(loop):
                        for x in blocks[m]:
                            if (x[0] in ("copy", "unary", "binary") and ir.is_pure(x)
                                    and x[1] in assigned
                                    and not any(isinstance(o, str) and o in assigned
                                                for o in ir.used(x))
                                    and not any(x is c for c in chosen) and id(x) not in split):
                                if defs.get(x[1]) == 1:
                                    chosen.append(x)
                                    assigned.discard(x[1])
                                    progress = True
                                elif x[0] != "copy":
                                    # The name is assigned elsewhere too: the value
                                    # is made once in a new temporary instead.
                                    t = temps.new()
                                    chosen.append((x[0], t) + tuple(x[2:]))
                                    split[id(x)] = ("copy", x[1], t)
                if chosen:
                    moved = (h, loop, chosen, split)
                    break
            if moved:
                break
        if not moved:
            return body
        h, loop, chosen, split = moved
        result = []
        for m, block in enumerate(blocks):
            if m == h:
                result.extend(chosen)
            for x in block:
                if m in loop and id(x) in split:
                    result.append(split[id(x)])
                elif not (m in loop and any(x is c for c in chosen)):
                    result.append(x)
        body = result
    return body


def prefer_variables(body: list) -> list:
    """After v = t (t a temporary), later uses of t read v while
    neither is assigned again: t = a + b; v = t; if t < c  ->  v = a + b;
    if v < c (t is then used once and coalesced). Copy propagation does the
    opposite, so this runs last."""
    result: list = []
    same: Dict[str, str] = {}  # temporary -> variable holding its value
    for ins in body:
        if ins[0] == "label":
            same.clear()
        if same:
            ins = ir.replace_uses(ins, lambda o: same.get(o, o))
        name = ir.defined(ins)
        if name is not None:
            for t in [t for t, v in same.items() if name in (t, v)]:
                del same[t]
            if ins[0] == "copy" and ir.is_temp(ins[2]) and not ir.is_temp(name):
                same[ins[2]] = name
        result.append(ins)
        if ins[0] in ("goto", "return"):
            same.clear()  # (after a conditional jump, the next line is reached
                          # only from it: the values still agree there)
    return result


def sink_temporaries(body: list) -> list:
    """Inside a block, move the computation of a temporary that is used once
    to just before its use, in operand order: jgen.py then keeps it on the
    operand stack instead of storing and loading it. Only operations that
    cannot fail move, and only when none of their operands is assigned
    between the old and the new place."""
    defs, uses = counts(body)
    result: list = []
    for start, block in block_ranges(body):
        where = {}  # temporary -> index in block of its computation
        for k, ins in enumerate(block):
            name = ir.defined(ins)
            if (name is not None and ir.is_temp(name) and defs.get(name) == 1
                    and uses.get(name) == 1 and ins[0] in ("copy", "unary", "binary")
                    and ir.is_pure(ins)):
                where[name] = k
        user = {}  # index of a computation -> index of the instruction using it
        for k, ins in enumerate(block):
            for o in ir.used(ins):
                if o in where and where[o] < k:
                    user[where[o]] = k
        root = {}

        def root_of(k):
            while k in user and k in sunk_candidates:
                k = user[k]
            return k

        sunk_candidates = set(user)
        # A computation moves to (just before) the first instruction that is
        # not itself moved; its operands must keep their values until there.
        changed = True
        while changed:
            changed = False
            for k in sorted(sunk_candidates):
                r = root_of(k)
                operands = {o for o in ir.used(block[k]) if isinstance(o, str)}
                if any(ir.defined(block[m]) in operands for m in range(k + 1, r)
                       if m not in sunk_candidates):
                    sunk_candidates.discard(k)
                    changed = True
        sunk = sunk_candidates

        out: list = []

        def emit(k):
            for o in ir.used(block[k]):
                if o in where and where[o] in sunk and user.get(where[o]) == k:
                    emit(where[o])
            out.append(block[k])

        for k in range(len(block)):
            if k not in sunk:
                emit(k)
        result.extend(out)
    return result


def optimize_function(name: str, params: List[str], body: list) -> list:
    labels, temps = Labels(body), Temps(body)
    body = eliminate_tail_calls(name, params, body, labels, temps)
    body = fixpoint(params, body, labels)
    body = duplicate_tails(body, labels, temps)
    body = fixpoint(params, body, labels)
    body = hoist_invariants(body)
    body = fixpoint(params, body, labels)
    body = eliminate_dead(reassociate(body, Temps(body), loose=True))
    body = hoist_invariants(body)
    body = fixpoint(params, body, labels)
    body = eliminate_dead(coalesce_and_fuse(prefer_variables(body)))
    return sink_temporaries(body)


def fixpoint(params: List[str], body: list, labels: Labels) -> list:
    temps = Temps(body)
    for _ in range(50):
        before = body
        body = propagate(params, body)
        body = thread(body, labels)
        body = tidy_jumps(body)
        body = coalesce_and_fuse(body)
        body = remainders(body)
        body = common_subexpressions(body)
        body = eliminate_dead(body)
        body = reassociate(body, temps)
        body = eliminate_dead(body)
        if body == before:
            break
    return body


# ---------------------------------------------------------------- inlining

INLINE_LIMIT = 12      # instructions in a function that is copied into callers
GROWTH_LIMIT = 400     # instructions inlining may add to one function
SINGLE_LIMIT = 2000    # instructions in a function called from one place only,
                       # which is moved into its caller (the method disappears)
INLINE_ROUNDS = 3      # a function moved into one moved into main, ...


def size(body: list) -> int:
    return sum(1 for ins in body if ins[0] != "label")


def variable_number(name: str) -> int:
    return int(name.rsplit("_", 1)[1])


def inline_calls(name: str, params: List[str], body: list, leaves: dict,
                 single: set = frozenset()) -> list:
    """Replace calls of small functions that call nothing ("leaves") by a copy
    of their body: parameters become new variables set to the arguments, and
    return v becomes dst = v; goto end. Variables get numbers after the
    caller's own (jgen.py puts a variable numbered n in slot n), temporaries
    and labels get new names."""
    labels, temps = Labels(body), Temps(body)
    names = set(params) | {o for ins in body for o in [ir.defined(ins), *ir.used(ins)]
                           if isinstance(o, str) and not ir.is_temp(o)}
    next_number = max(map(variable_number, names), default=-1) + 1
    budget = GROWTH_LIMIT
    result: list = []
    for ins in body:
        callee = leaves.get(ins[2]) if ins[0] == "call" else None
        moved = callee is not None and callee[0] in single  # its only call: no growth
        if callee is None or callee[0] == name or (not moved and size(callee[2]) > budget):
            result.append(ins)
            continue
        _, callee_params, callee_body = callee
        if not moved:
            budget -= size(callee_body)
        callee_names = set(callee_params) | {
            o for x in callee_body for o in [ir.defined(x), *ir.used(x)]
            if isinstance(o, str) and not ir.is_temp(o)}
        renamed = {}
        for v in callee_names:
            renamed[v] = f"{v.rsplit('_', 1)[0]}_{next_number + variable_number(v)}"
        next_number += max(map(variable_number, callee_names), default=-1) + 1
        for x in callee_body:
            for o in [ir.defined(x), *ir.used(x)]:
                if ir.is_temp(o) and o not in renamed:
                    renamed[o] = temps.new()
        label_map = {x[1]: labels.new() for x in callee_body if x[0] == "label"}
        end = labels.new()
        dst = ins[1]
        result += [("copy", renamed[p], a) for p, a in zip(callee_params, ins[3])]
        for x in callee_body:
            x = rename_destination(ir.replace_uses(x, lambda o: renamed.get(o, o)), renamed)
            if x[0] == "label":
                result.append(("label", label_map[x[1]]))
            elif x[0] in ir.JUMPS:
                result.append(ir.retarget(x, label_map[x[-1]]))
            elif x[0] == "return":
                if dst is not None and x[1] is not None:
                    result.append(("copy", dst, x[1]))
                result.append(("goto", end))
            else:
                result.append(x)
        result.append(("label", end))
    return result


# ---------------------------------------------------------------- driver

CALL_STEPS = 100_000  # 3AC instructions spent on folding calls, per program
CALL_LIMIT = 30_000   # ... and on one call


def print_free(functions) -> set:
    """Functions that never print, also through the functions they call."""
    calls = {name: {ins[2] for ins in body if ins[0] == "call"} for name, _, body in functions}
    printing = {name for name, _, body in functions if any(ins[0] == "print" for ins in body)}
    changed = True
    while changed:
        changed = False
        for name in calls:
            if name not in printing and calls[name] & printing:
                printing.add(name)
                changed = True
    return set(calls) - printing


def fold_constant_calls(functions, budget: list):
    """dst = call f(constants), f printing nothing: run f now (evaluator.py)
    and use its value, when it returns within the budget without dividing by
    zero. A call whose value is not used and that ends that way does nothing,
    so it is removed."""
    import evaluator

    pure = print_free(functions)
    known: dict = {}
    program = None
    result, changed = [], set()
    for name, params, body in functions:
        new_body = []
        for ins in body:
            if (ins[0] == "call" and ins[2] in pure and budget[0] > 0
                    and all(isinstance(a, int) for a in ins[3])):
                key = (ins[2], tuple(ins[3]))
                if key not in known:
                    if program is None:
                        try:
                            program = evaluator.Program(functions)
                        except (evaluator.GiveUp, SyntaxError, KeyError, MemoryError, RecursionError):
                            program = False  # too big to run: fold nothing
                    if program is False:
                        known[key] = None
                    else:
                        value, steps = evaluator.call_value(program, ins[2], key[1],
                                                           min(budget[0], CALL_LIMIT))
                        budget[0] -= steps
                        known[key] = value
                if known[key] is not None:
                    changed.add(name)
                    if ins[1] is not None:
                        new_body.append(("copy", ins[1], known[key]))
                    continue
            new_body.append(ins)
        result.append((name, params, new_body))
    return result, changed


def recursive_functions(functions) -> set:
    """Functions that can call themselves (directly or through others)."""
    calls = {name: {ins[2] for ins in body if ins[0] == "call"} for name, _, body in functions}
    result = set()
    for name in calls:
        seen, work = set(), list(calls[name])
        while work:
            callee = work.pop()
            if callee not in seen and callee in calls:
                seen.add(callee)
                work += calls[callee]
        if name in seen:
            result.add(name)
    return result


def reachable_functions(functions):
    """Only the functions main can call (others are left after inlining and
    folding)."""
    calls = {name: {ins[2] for ins in body if ins[0] == "call"} for name, _, body in functions}
    seen, work = {"main"}, ["main"]
    while work:
        for callee in calls.get(work.pop(), ()):
            if callee not in seen:
                seen.add(callee)
                work.append(callee)
    return [f for f in functions if f[0] in seen]


def optimize(tac: str, inline: bool = True) -> str:
    """Optimized 3AC text for 3AC text (same format; % may appear).
    inline=False: no call is replaced by the function's body."""
    functions = [(name, params, optimize_function(name, params, body))
                 for name, params, body in ir.parse(tac)]
    budget = [CALL_STEPS]
    for _ in range(3):
        functions, changed = fold_constant_calls(functions, budget)
        if not changed:
            break
        functions = [(name, params, optimize_function(name, params, body) if name in changed else body)
                     for name, params, body in functions]
    for _ in range(INLINE_ROUNDS if inline else 0):
        sites: Dict[str, int] = {}
        for _, _, body in functions:
            for ins in body:
                if ins[0] == "call":
                    sites[ins[2]] = sites.get(ins[2], 0) + 1
        recursive = recursive_functions(functions)
        single = {name for name, _, body in functions
                  if sites.get(name) == 1 and name != "main" and name not in recursive
                  and size(body) <= SINGLE_LIMIT}
        leaves = {name: (name, params, body) for name, params, body in functions
                  if name in single or (name != "main" and size(body) <= INLINE_LIMIT
                                        and not any(ins[0] == "call" for ins in body))}
        result = []
        changed = False
        for name, params, body in functions:
            if any(ins[0] == "call" and ins[2] in leaves and ins[2] != name for ins in body):
                body = optimize_function(name, params,
                                         inline_calls(name, params, body, leaves, single))
                changed = True
            result.append((name, params, body))
        functions = reachable_functions(result)
        if not changed:
            break
    return ir.format_tac(reachable_functions(functions))
