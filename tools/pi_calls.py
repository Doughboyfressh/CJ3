"""Follow Pi function values from a chosen entry, without running user code.

Collect value flows once per source. Resolve each invocation through the
arguments and returns of reachable callers only. An unused
closure contributes no calls. This is a may-call analysis: conditional paths
and repeated calls to the same skill are joined. It does not predict a result.
"""
from collections import defaultdict, deque
import re


TOKEN = re.compile(r"""^[ \t]*//[^\n]*|\#[^\n]*|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\w+|=>|==|!=|<=|>=|//|\+\+|\S""", re.M)
BINARY = set("and or + - * / // % ^ ++ == != < > <= >=".split())
MAX_RECURSIVE_FIELDS = 4
CLOSE = {"(": ")", "[": "]", "{": "}"}


class Slot:
    """An expression, formal parameter, local variable or return value."""

    def __init__(self, name=None, kind=None, size=None):
        self.name = name
        self.kind = kind
        self.size = size
        self.replaced = None
        self.sources = []

    def add(self, source, field=None, select=False):
        if source is not None and source is not self:
            self.sources.append((source, field, select))
        return self

    def update(self, old, key, value):
        # A known key masks the old value. A computed key can still
        # change any member, so retain the old collection in that case.
        self.kind = "data"
        self.size = old.size if old else None
        self.replaced = key if key != "*" else None
        return self.add(old).add(value, key)

    def concat(self, left, right):
        # The second list starts after the last item of the first one.
        # If its offset is unknown, retain all of its possible items.
        offset = left.size if left else None
        if offset is not None and right and right.size is not None:
            self.size = offset + right.size
        self.kind = "data"
        return self.add(left).add(right, offset if offset is not None else -1)


def index(value, key="*"):
    # Keep one explicit path intact, even when a shallower path has
    # already reached the same record through another branch.
    if value and len(value.sources) == 1 and value.sources[0][2]:
        source, path, _ = value.sources[0]
        return Slot().add(source, (key, *path), True)
    return Slot().add(value, (key,), True)


class Skill:
    def __init__(self, name, params, parent=None):
        self.name = name
        self.locals = parent.locals.copy() if parent else {}
        self.params = [Slot(kind="parameter") for _ in params]
        self.locals.update(zip(params, self.params))
        self.result = Slot()
        self.calls = []
        self.closures = 0

    def variable(self, name):
        return self.locals.get(name) or Slot(name)

    def bind(self, name, value):
        # pic captures values at the definition of a closure. Rebinding
        # cannot change a prior capture, invocation or saved collection.
        self.locals[name] = value if value and value.name is None else Slot().add(value)

    def call(self, name, args, field='*'):
        result = Slot()
        self.calls.append((name, self.variable(name), args, result))
        # The runtime stores collections as packed data. Track the fields
        # relevant to dispatch before that representation loses their types.
        if name == "release" and len(args) == 2:
            result.add(args[1])
        if name in ("append", "put", "push") and len(args) > 1:
            if name != "put" and args[0] and args[0].size is not None:
                field = str(args[0].size)
            result.update(args[0], field, args[-1])
            if name != "put" and result.size is not None:
                result.size += 1
        if name in ("slice", "reverse", "sort", "filter") and args:
            result.add(args[0])
        if name == "extend" and len(args) == 2:
            result.concat(args[0], args[1])
        if name == "get" and len(args) >= 2:
            result.add(index(args[0], field))
            if len(args) == 3:
                result.add(args[2])
        return result


class Reader:
    """Read the value-carrying subset of pic's expressions and statements.

    Arithmetic and tests cannot return a function. Visit their operands
    for invocations, discarding scalar results. Keep lambda bodies separate
    from the skill which builds them, including inline expression lambdas.
    """

    def __init__(self, text):
        self.tokens = [t for t in TOKEN.findall(text) if t == "//" or not t.lstrip().startswith(("#", "//"))]
        self.tokens += [""] * 4
        self.end = {}
        stack = []
        for i, t in enumerate(self.tokens):
            if t in CLOSE:
                stack.append(i)
            elif t in CLOSE.values() and stack:
                self.end[stack.pop()] = i
        self.skills = {}
        self.i = 0
        while self.peek():
            if self.take() != "skill" or self.peek(1) != "(":
                continue
            name = self.take()
            skill = Skill(name, self.params())
            self.skills[name] = skill
            while self.peek() and self.peek() != "{":
                self.take()
            end = self.end.get(self.i)
            self.block(skill)
            if end is None or self.i != end + 1:
                raise ValueError(f"Could not trace the full body of {name}")

    def peek(self, offset=0):
        return self.tokens[self.i + offset]

    def take(self):
        self.i += 1
        return self.tokens[self.i - 1]

    def accept(self, t):
        if self.peek() == t:
            self.take()
            return True
        return False

    def params(self):
        end = self.end[self.i]
        params = [t for t in self.tokens[self.i + 1:end] if t != ","]
        self.i = end + 1
        return params

    def block(self, skill):
        if not self.accept("{"):
            return
        while self.peek() and not self.accept("}"):
            if self.peek() == "let" and self.peek(1) in ("[", "("):
                self.take()
                names = self.params()
                self.take()  # =
                values = self.expr(skill)
                for i, name in enumerate(names):
                    skill.bind(name, index(values, str(i)))
            elif self.peek() in ("do", "let", "break", "continue"):
                self.take()
            elif self.accept("if"):
                self.branch(skill)
            elif self.accept("while"):
                self.loop(skill)
            elif self.peek() == "{":
                self.block(skill)
            elif self.accept("return"):
                skill.result.add(Slot(kind="null") if self.peek() == "}" else self.expr(skill))
            elif self.peek() == "for" and self.peek(2) == "in":
                self.take()
                target = self.take()
                self.take()
                self.loop(skill, target, index(self.expr(skill)))
            elif self.peek(1) == "=":
                target = self.take()
                self.take()
                skill.bind(target, self.expr(skill))
            elif self.peek(1) in ("[", "++") and self.assignment(skill):
                continue
            else:
                # pic rebinds the receiver of a bare collection update.
                target = None
                if self.peek() in ("append", "put") and self.peek(1) == "(" and self.peek(3) == ",":
                    target = self.peek(2)
                if self.peek(1) == "." and self.peek(2) in ("append", "push", "extend"):
                    target = self.peek()
                value = self.expr(skill)
                if target and target.isidentifier():
                    skill.bind(target, value)

    def branch(self, skill):
        self.expr(skill)
        before = skill.locals.copy()
        self.block(skill)
        yes = skill.locals
        skill.locals = before
        if self.accept("else"):
            if self.accept("if"):
                self.branch(skill)
            else:
                self.block(skill)
        for key, value in yes.items():
            other = skill.locals.get(key)
            if value is not other:
                skill.locals[key] = Slot().add(value).add(other)

    def loop(self, skill, target=None, item=None):
        # Values assigned in a loop can reach the next iteration as well
        # as following statements. Do not change pre-loop captures.
        before = skill.locals.copy()
        heads = {k: Slot().add(v) for k, v in before.items() if v.name is None}
        skill.locals.update(heads)
        if target is not None:
            skill.bind(target, item)
            self.accept("free")
        else:
            self.expr(skill)  # while condition can use the next iteration's binding
        self.block(skill)
        for key, head in heads.items():
            value = skill.locals[key]
            skill.locals[key] = before[key] if value is head else head.add(value)

    def assignment(self, skill):
        # xs[i][j] = v is lowered to two immutable rt_setat calls.
        pos = self.i + 1
        while self.tokens[pos] == "[":
            pos = self.end[pos] + 1
        extend = self.tokens[pos] == "++"
        if self.tokens[pos + extend] != "=":
            return False
        target = self.take()
        value = skill.variable(target)
        path = []
        while self.accept("["):
            key = self.key() if self.peek(1) == "]" else "*"
            self.args(skill, "]")
            path.append((value, key))
            value = index(value, key)
        self.i = pos + extend + 1
        rhs = self.expr(skill)
        value = Slot().concat(value, rhs) if extend else rhs
        for old, key in reversed(path):
            value = Slot().update(old, key, value)
        skill.bind(target, value)
        return True

    def args(self, skill, close):
        items = []
        while self.peek() and not self.accept(close):
            items.append(self.expr(skill))
            self.accept(",")
        return items

    def expr(self, skill):
        value = self.atom(skill)
        while self.peek() in BINARY:
            op = self.take()
            other = self.atom(skill)
            value = Slot().concat(value, other) if op == "++" else None
        return value

    def key(self, offset=0):
        k = self.peek(offset)
        if k.isdigit() or k.startswith(("'", '"')):
            return k.strip("'\"")
        return "*"

    def atom(self, skill):
        t = self.peek()
        if t in ("-", "not", "!"):
            self.take()
            self.atom(skill)
            return None
        if t == "fn" and self.peek(1) == "(":
            self.take()
            params = self.params()
        elif t == "(" and self.tokens[self.end[self.i] + 1] == "=>":
            params = self.params()
        elif self.peek(1) == "=>":
            params = [self.take()]
        else:
            params = None
        if params is not None:
            skill.closures += 1
            name = f"{skill.name}@{skill.closures}"
            nested = Skill(name, params, skill)
            self.skills[name] = nested
            if self.accept("=>"):
                nested.result.add(self.expr(nested))
            else:
                self.block(nested)
            return Slot(name)

        t = self.take()
        if t == "if":
            self.expr(skill)
            self.accept("{")
            value = Slot().add(self.expr(skill))
            self.accept("}")
            if self.accept("else"):
                if self.accept("{"):
                    value.add(self.expr(skill))
                    self.accept("}")
                else:
                    value.add(self.expr(skill))
        elif t in ("(", "["):
            items = self.args(skill, CLOSE[t])
            if t == "(" and len(items) == 1:
                value = items[0]
            else:
                value = Slot(kind="data", size=len(items))
                for i, item in enumerate(items):
                    value.add(item, str(i))
        elif t == "{":
            value = Slot(kind="data")
            while self.peek() and not self.accept("}"):
                k = self.take()
                item = self.expr(skill) if self.accept(":") else skill.variable(k)
                value.add(item, k.strip("'\""))
                self.accept(",")
        elif t == "null":
            value = Slot(kind="null")
        elif not t.isidentifier() or t in ("true", "false"):
            value = None
        elif self.accept("("):
            field = "*"
            if t in ("put", "get") and self.peek(1) == "," and self.peek(3) in (",", ")"):
                field = self.key(2)
            value = skill.call(t, self.args(skill, ")"), field)
        else:
            value = skill.variable(t)
        while self.peek() in ("[", "."):
            if self.accept("["):
                key = self.key() if self.peek(1) == "]" else "*"
                self.args(skill, "]")
                value = index(value, key)
            else:
                self.take()
                name = self.take()
                value = skill.call(name, [value, *self.args(skill, ")")]) if self.accept("(") else None
        return value


def trace(skills, entry="main", builtins=(), *, evidence=None):
    """Find possible targets for calls reachable from entry.

    A demand for a callback flows through actual arguments, function
    returns and field selections. New indirect calls can introduce more
    arguments, including callbacks returning other callbacks. Join keys
    at the same depth to bound loops over collections of task records.

    Each binding is traced separately, even when a local is reused.
    If supplied, evidence records whether every binding under the same
    public name has a target or a concrete null/data input.
    """
    calls = {}
    incoming = defaultdict(set)
    demands = defaultdict(dict)
    targets = defaultdict(set)
    inputs = defaultdict(set)
    pending = deque([entry])
    todo = deque()
    invocations = []
    sites = defaultdict(list)
    parameters = defaultdict(list)
    resolved_groups = {}
    redirect = []
    opaque = Slot()

    def demand(name, group, value):
        site = len(invocations)
        invocations.append(group)
        redirect.append(site)
        sites[name].append(site)
        todo.append((value, site, ()))

    def bind(dest, src):
        if src in incoming[dest]:
            return
        incoming[dest].add(src)
        for name, group in parameters.get(dest, ()):
            demand(name, group, src)
        for (site, _), keys in demands.get(dest, {}).items():
            todo.append((src, site, keys))

    def link(owner, name, args, result):
        calls[owner].add(name)
        if name not in calls:
            pending.append(name)
        for slot, arg in zip(skills[name].params, args):
            bind(slot, arg or opaque)
        bind(result, skills[name].result)

    wild = [("*",) * i for i in range(MAX_RECURSIVE_FIELDS + 1)]
    while pending or todo:
        while pending:
            owner = pending.popleft()
            if owner in calls or owner not in skills:
                continue
            calls[owner] = set()
            bindings = defaultdict(list)
            for name, local, args, result in skills[owner].calls:
                # As in pic.gen_expr, direct calls prefer a named skill.
                if name in skills:
                    link(owner, name, args, result)
                elif local.name is None and name not in builtins:
                    # A single binding can be dispatched at multiple
                    # arities (see rt.pi's apply). Only propagate arguments
                    # and results for the calls matching each target.
                    bindings[owner + "." + name, local].append((owner, args, result))
            for (name, local), group in bindings.items():
                # Peel copies of a formal, including unchanged loop heads.
                # Each caller supplies its own evidence. A null argument
                # from one caller cannot excuse a new, opaque argument.
                while local.kind is None and len(local.sources) == 1 and local.sources[0][1] is None:
                    local = local.sources[0][0]
                if local.kind == "parameter":
                    parameters[local].append((name, group))
                    for src in incoming.get(local, (opaque,)):
                        demand(name, group, src)
                else:
                    demand(name, group, local)
        if not todo:
            break
        slot, site, keys = todo.popleft()
        site = redirect[site]
        state = (site, len(keys))
        prior = demands[slot].get(state)
        if prior is not None:
            if prior == keys or (len(keys) <= MAX_RECURSIVE_FIELDS and prior == wild[len(keys)]):
                continue
            # Keep shared fields of two explicit selectors. Once a path
            # contains a computed key, widen on the next disagreement
            # instead of revisiting every parent of a recursive record.
            if "*" in prior or "*" in keys:
                keys = ("*",) * len(keys)
            else:
                keys = tuple(a if a == b else "*" for a, b in zip(prior, keys))
            if prior == keys:
                continue
        demands[slot][state] = keys
        if slot.kind == "null" or (not keys and slot.kind == "data"):
            inputs[site].add(slot.kind)
        elif not keys and slot.name in skills:
            target = slot.name
            if target not in targets[site]:
                for owner, args, result in invocations[site]:
                    if len(skills[target].params) == len(args):
                        targets[site].add(target)
                        link(owner, target, args, result)
        # Once two actuals have each supplied evidence, the remaining
        # search for more targets can share work within that binding.
        # Otherwise a program walking a common task list via many callers
        # would traverse the entire collection once per caller.
        if (not keys or slot.kind == "null") and (inputs.get(site) or targets.get(site)):
            redirect[site] = resolved_groups.setdefault(id(invocations[site]), site)
        for src in incoming.get(slot, ()):
            todo.append((src, site, keys))
        for src, key, select in slot.sources:
            if key is None:
                if not keys or keys[-1] != slot.replaced:
                    todo.append((src, site, keys))
            elif select:
                # Only limit repeated expansion at the same selector.
                # Never drop a deep path just because its backing record
                # has already been used by a different selector.
                if len(keys) >= MAX_RECURSIVE_FIELDS and any(
                    i == site and depth < len(keys) for i, depth in demands[slot]
                ):
                    continue
                todo.append((src, site, keys + key))
            elif keys and isinstance(key, int):  # concatenation offset
                k = keys[-1]
                if key < 0 or k == "*":
                    todo.append((src, site, (*keys[:-1], "*")))
                elif k.isdigit() and int(k) >= key:
                    todo.append((src, site, (*keys[:-1], str(int(k) - key))))
            elif keys and (key == "*" or keys[-1] in (key, "*")):
                todo.append((src, site, keys[:-1]))
    indirect = {}
    for name, ids in sites.items():
        indirect[name] = sorted(set().union(*(targets[i] for i in ids)))
        if evidence is not None:
            count = sum(len(invocations[i]) for i in ids)
            resolved = sum(len(invocations[i]) for i in ids if targets[i] or inputs[i])
            if resolved < count:
                status = "partial" if resolved else "unknown"
            elif indirect[name]:
                status = "bound"
            else:
                status = "data" if any("data" in inputs[i] for i in ids) else "null"
            evidence[name] = {"status": status, "invocations": count, "resolved": resolved}
    return {k: sorted(v) for k, v in calls.items()}, indirect
