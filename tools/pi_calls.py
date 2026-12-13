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
MAX_FIELDS = 6
CLOSE = {"(": ")", "[": "]", "{": "}"}


class Slot:
    """An expression, formal parameter, local variable or return value."""

    def __init__(self, name=None):
        self.name = name
        self.sources = []

    def add(self, source, field=None, select=False):
        if source is not None and source is not self:
            self.sources.append((source, field, select))
        return self


def index(value, key="*"):
    return Slot().add(value, key, True)


class Skill:
    def __init__(self, name, params, parent=None):
        self.name = name
        self.locals = parent.locals.copy() if parent else {}
        self.params = [Slot() for _ in params]
        self.locals.update(zip(params, self.params))
        self.result = Slot()
        self.calls = []
        self.closures = 0

    def variable(self, name):
        if name not in self.locals:
            self.locals[name] = Slot(name)
        return self.locals[name]

    def bind(self, name, value):
        local = self.variable(name)
        local.name = None
        local.add(value)

    def call(self, name, args, field='*'):
        result = Slot()
        self.calls.append((name, self.variable(name), args, result))
        # The runtime stores collections as packed data. Track the fields
        # relevant to dispatch before that representation loses their types.
        if name == "release" and len(args) == 2:
            result.add(args[1])
        if name in ("append", "put", "push") and len(args) > 1:
            result.add(args[0]).add(args[-1], field)
        if name in ("slice", "reverse", "sort", "filter") and args:
            result.add(args[0])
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
            if self.peek() in ("if", "while", "else", "do", "let", "break", "continue"):
                self.take()
            elif self.peek() == "{":
                self.block(skill)
            elif self.accept("return"):
                skill.result.add(self.expr(skill))
            elif self.peek() == "for" and self.peek(2) == "in":
                self.take()
                target = self.take()
                self.take()
                skill.bind(target, index(self.expr(skill)))
            elif self.peek(1) == "=":
                target = self.take()
                self.take()
                skill.bind(target, self.expr(skill))
            else:
                self.expr(skill)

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
            value = Slot().add(value).add(other) if op == "++" else None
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
                value = Slot()
                for i, item in enumerate(items):
                    value.add(item, str(i))
        elif t == "{":
            value = Slot()
            while self.peek() and not self.accept("}"):
                k = self.take()
                item = self.expr(skill) if self.accept(":") else skill.variable(k)
                value.add(item, k.strip("'\""))
                self.accept(",")
        elif not t.isidentifier() or t in ("null", "true", "false"):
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


def trace(skills, entry="main", builtins=()):
    """Find possible targets for calls reachable from entry.

    A demand for a callback flows through actual arguments, function
    returns and field selections. New indirect calls can introduce more
    arguments, including callbacks returning other callbacks. Join keys
    at the same depth to bound loops over collections of task records.
    """
    calls = {}
    incoming = defaultdict(set)
    demands = defaultdict(dict)
    indirect = defaultdict(set)
    pending = deque([entry])
    todo = deque()
    linked = set()

    def bind(dest, src):
        if src is None or src in incoming[dest]:
            return
        incoming[dest].add(src)
        for (site, _), keys in demands.get(dest, {}).items():
            todo.append((src, site, keys))

    def link(owner, name, args, result):
        calls[owner].add(name)
        if name not in calls:
            pending.append(name)
        for slot, arg in zip(skills[name].params, args):
            bind(slot, arg)
        bind(result, skills[name].result)

    wild = [("*",) * i for i in range(MAX_FIELDS + 1)]
    sites = defaultdict(list)
    while pending or todo:
        while pending:
            owner = pending.popleft()
            if owner in calls or owner not in skills:
                continue
            calls[owner] = set()
            for name, local, args, result in skills[owner].calls:
                # As in pic.gen_expr, direct calls prefer a named skill.
                if name in skills:
                    link(owner, name, args, result)
                elif local.name is None and name not in builtins:
                    site = owner + "." + name
                    if site not in sites:
                        todo.append((local, site, ()))
                        indirect[site] = set()
                    sites[site].append((owner, args, result))
        if not todo:
            break
        slot, site, keys = todo.popleft()
        state = (site, len(keys))
        prior = demands[slot].get(state)
        if prior is not None:
            if prior == keys or prior == wild[len(keys)]:
                continue
            keys = wild[len(keys)]
        demands[slot][state] = keys
        if not keys and slot.name in skills:
            target = slot.name
            for owner, args, result in sites[site]:
                if (result, target) not in linked and len(skills[target].params) == len(args):
                    linked.add((result, target))
                    indirect[site].add(target)
                    link(owner, target, args, result)
        for src in incoming.get(slot, ()):
            todo.append((src, site, keys))
        for src, key, select in slot.sources:
            if key is None:
                todo.append((src, site, keys))
            elif select:
                if len(keys) < MAX_FIELDS:
                    todo.append((src, site, (*keys, key)))
            elif keys and (key == "*" or keys[-1] in (key, "*")):
                todo.append((src, site, keys[:-1]))
    return ({k: sorted(v) for k, v in calls.items()},
            {k: sorted(v) for k, v in indirect.items()})
