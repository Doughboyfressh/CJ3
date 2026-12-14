"""Follow Pi function values from a chosen entry, without running user code.

Collect value flows once per source. Resolve each invocation through the
arguments and returns of reachable callers only. An unused
closure contributes no calls. This is a may-call analysis: conditional paths
and repeated calls to the same skill are joined. It does not predict a result.
"""
from collections import defaultdict, deque
import re


TOKEN = re.compile(r"""^[ \t]*//[^\n]*|\#[^\n]*|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\d+(?:\.\d*)?(?:[eE][+-]?\d+)?|\w+|=>|->|==|!=|<=|>=|//|\+\+|&&|\|\||\S""", re.M)
ALIASES = {"&&": "and", "||": "or", "!": "not", "True": "true", "False": "false", "None": "null"}
BINARY = set("and or + - * / // % ^ ++ == != < > <= >=".split())
MAX_RECURSIVE_FIELDS = 4
CLOSE = {"(": ")", "[": "]", "{": "}"}
ANY = object()  # A computed key is distinct from the literal string "*".
METHODS = {"strip": "trim", "push": "append", "toUpperCase": "upper",
           "toLowerCase": "lower", "size": "len", "length": "len"}


class Slot:
    """An expression, formal parameter, local variable or return value."""

    def __init__(self, name=None, kind=None, size=None):
        self.name = name
        self.kind = kind
        self.size = size
        self.fields = None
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
        if old and old.fields is not None and key is not ANY:
            self.fields = old.fields if key in old.fields else (*old.fields, key)
        if isinstance(key, int) and key < 0 and self.fields is None:
            key = key + self.size if self.size is not None else ANY
        self.replaced = key if key is not ANY else None
        return self.add(old).add(value, key)

    def concat(self, left, right):
        # The second list starts after the last item of the first one.
        # If its offset is unknown, retain all of its possible items.
        offset = left.size if left else None
        if offset is not None and right and right.size is not None:
            self.size = offset + right.size
        self.kind = "data"
        return self.add(left).add(right, ("concat", offset))

    def project(self, source, op, start=ANY, stop=ANY):
        # Keep index changes symbolic. A reverse of a function result can
        # be traced from its last item even before the length is known.
        self.kind = "data"
        if source:
            if op in ("reverse", "sort"):
                self.size = source.size
            if op == "values" and source.fields is not None:
                self.size = len(source.fields)
            if (op == "slice" and source.size is not None and isinstance(start, int)
                    and (stop is None or isinstance(stop, int))):
                start, stop, _ = slice(start, stop).indices(source.size)
                self.size = max(0, stop - start)
        return self.add(source, (op, start, stop))


def index(value, key=ANY):
    # Keep one explicit path intact, even when a shallower path has
    # already reached the same record through another branch.
    if value and len(value.sources) == 1 and value.sources[0][2]:
        source, path, _ = value.sources[0]
        return Slot().add(source, (key, *path), True)
    return Slot().add(value, (key,), True)


def source_index(src, op, key):
    """Map a result position to its source, keeping deeper fields intact."""
    if not isinstance(key, int):
        return ANY
    if op[0] == "concat":
        offset = op[1]
        if offset is None or key < 0:
            return ANY
        return key - offset if key >= offset else None
    if op[0] == "reverse":
        return -1 - key
    if op[0] == "values" and src.fields is not None:
        return src.fields[key] if 0 <= key < len(src.fields) else None
    if op[0] == "slice" and isinstance(op[1], int) and op[1] >= 0 and key >= 0:
        pos = op[1] + key
        return None if isinstance(op[2], int) and 0 <= op[2] <= pos else pos
    if op[0] == "repeat" and src.size:
        return key % src.size
    # A filter, sort or unknown offset may place any item here.
    return ANY


class Skill:
    def __init__(self, name, params, parent=None):
        self.name = name
        self.locals = parent.locals.copy() if parent else {}
        self.params = [Slot(kind="parameter") for _ in params]
        self.locals.update(zip(params, self.params))
        self.result = Slot()
        self.calls = []
        self.closures = 0
        self.loops = []

    def variable(self, name):
        return self.locals.get(name) or Slot(name)

    def bind(self, name, value):
        # pic captures values at the definition of a closure. Rebinding
        # cannot change a prior capture, invocation or saved collection.
        self.locals[name] = value if value and value.name is None else Slot().add(value)

    def call(self, name, args, field=ANY, stop=None):
        result = Slot()
        self.calls.append((name, self.variable(name), args, result))
        # The runtime stores collections as packed data. Track the fields
        # relevant to dispatch before that representation loses their types.
        if name == "release" and len(args) == 2:
            result.add(args[1])
        if name in ("append", "put", "push") and len(args) > 1:
            if name != "put" and args[0] and args[0].size is not None:
                field = args[0].size
            result.update(args[0], field, args[-1])
            if name != "put" and result.size is not None:
                result.size += 1
        if name in ("slice", "reverse", "sort", "values", "filter") and args:
            result.project(args[0], name, field, stop)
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
        self.tokens = [ALIASES.get(t, t) for t in TOKEN.findall(text)
                       if t != ";" and (t == "//" or not t.lstrip().startswith(("#", "//")))]
        self.tokens += [""] * 4
        self.end = {}
        self.comprehensions = {}
        stack = []
        for i, t in enumerate(self.tokens):
            if t in CLOSE:
                stack.append([i, i + 1])
            elif t in CLOSE.values() and stack:
                self.end[stack.pop()[0]] = i
            elif t == "," and stack:
                stack[-1][1] = i + 1
            elif t == "for" and stack and self.tokens[stack[-1][0]] in ("[", "("):
                # The expression *before* for belongs to a generated
                # closure. Parse it only after binding the loop variable.
                self.comprehensions.setdefault(stack[-1][1], i)
        self.skills = {}
        self.i = 0
        while self.peek():
            if self.take() != "skill" or self.peek(1) != "(":
                continue
            name = self.take()
            if name in self.skills:
                raise ValueError(f"Two skills named {name}")
            skill = Skill(name, self.params())
            self.skills[name] = skill
            while self.peek() and self.peek() != "{":
                self.take()
            end = self.end.get(self.i)
            self.block(skill)
            if end is None or self.i != end + 1:
                raise ValueError(f"Could not trace the full body of {name}")

    def literals(self):
        """Include constant ++ chains as well as their individual parts."""
        chain = ""
        owner = None
        for i, token in enumerate(self.tokens):
            if self.tokens[i - 1] == "skill":
                owner = token
            if not token.startswith(("'", '"')):
                continue
            value = token[1:-1].replace(r"\/", "/")
            yield owner, value
            if self.tokens[i - 1] == "++" and self.tokens[i - 2].startswith(("'", '"')):
                chain += value
                yield owner, chain
            else:
                chain = value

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
        end = self.end.get(self.i)
        if not self.accept("{"):
            return True
        while self.peek() and not self.accept("}"):
            live = True
            if self.peek() == "let" and self.peek(1) in ("[", "("):
                self.take()
                names = self.params()
                self.take()  # =
                values = self.expr(skill)
                for i, name in enumerate(names):
                    skill.bind(name, index(values, i))
            elif self.peek() in ("do", "let"):
                self.take()
            elif self.peek() in ("break", "continue"):
                skill.loops[-1][self.take()].append(skill.locals)
                live = False
            elif self.accept("if"):
                live = self.branch(skill)
            elif self.accept("while"):
                self.loop(skill)
            elif self.peek() == "{":
                live = self.block(skill)
            elif self.accept("return"):
                skill.result.add(Slot(kind="null") if self.peek() == "}" else self.expr(skill))
                live = False
            elif self.peek() in ("par", "gpu") and self.peek(1) == "for":
                backend = self.take()
                self.take()
                target = self.take()
                self.take()  # in
                items = self.expr(skill)
                self.take()  # ->
                output = self.take()
                if backend == "gpu":
                    # pic.gpu_loop emits bytecode, never a Pi callback.
                    self.i = self.end[self.i] + 1
                    skill.bind(output, skill.call("gpu_map", []))
                else:
                    # pic.par_loop executes this body in a worker or,
                    # for nested parallelism, serially in this process.
                    skill.call("par_info", [])
                    self.loop(skill, target, index(items))
                    skill.call("par_enc", [skill.variable(output)])
                    skill.call("write_file", [skill.call("par_file", []), None])
                    skill.bind(output, skill.call("par_gather", [None, None, skill.call("par_workers", [])]))
            elif self.accept("for"):
                parens = self.accept("(")
                target = self.take()
                self.take()
                item = index(self.expr(skill))
                if parens:
                    self.accept(")")
                self.loop(skill, target, item)
            elif self.peek(1) == "=":
                target = self.take()
                self.take()
                skill.bind(target, self.expr(skill))
            elif self.peek(1) in ("[", "++") and self.assignment(skill):
                continue
            else:
                # pic rebinds the receiver of a bare collection update.
                target = None
                if (self.peek() in ("append", "put", "reverse", "sort")
                        and self.peek(1) == "(" and self.peek(3) in (",", ")")):
                    target = self.peek(2)
                if self.peek(1) == "." and self.peek(2) in ("append", "push", "extend", "reverse", "sort"):
                    target = self.peek()
                if self.tokens[self.i - 1] == "do" and self.peek(1) == "." and self.peek(2) == "put":
                    target = self.peek()
                value = self.expr(skill)
                if target and target.isidentifier():
                    skill.bind(target, value)
            if not live:
                self.i = end + 1
                return False
        return True

    @staticmethod
    def merge(locals_, other):
        for key, value in other.items():
            current = locals_.get(key)
            if current is not value:
                locals_[key] = Slot().add(value).add(current)

    def branch(self, skill):
        self.expr(skill)
        before = skill.locals.copy()
        take_yes = self.block(skill)
        yes = skill.locals
        skill.locals = before
        take_no = True
        if self.accept("else"):
            if self.accept("if"):
                take_no = self.branch(skill)
            else:
                take_no = self.block(skill)
        if take_yes and take_no:
            self.merge(skill.locals, yes)
        elif take_yes:
            skill.locals = yes
        return take_yes or take_no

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
        exits = {"continue": [], "break": []}
        skill.loops.append(exits)
        if self.block(skill):
            exits["continue"].append(skill.locals)
        skill.loops.pop()
        # A continue reaches the next iteration. A break skips both the
        # remaining updates and the next iteration, reaching only the exit.
        skill.locals = before.copy()
        for state in exits["continue"]:
            for key, value in state.items():
                if key in heads:
                    heads[key].add(value)
                elif key not in before:
                    self.merge(skill.locals, {key: value})
        for key, head in heads.items():
            if len(head.sources) > 1:
                skill.locals[key] = head
        for state in exits["break"]:
            self.merge(skill.locals, state)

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
            key = self.key(self.i, self.end[self.i - 1])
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

    def closure(self, skill, params):
        skill.closures += 1
        name = f"{skill.name}@{skill.closures}"
        nested = Skill(name, params, skill)
        self.skills[name] = nested
        return nested

    def comprehension(self, skill, start):
        # Mirror pic.parse_compr. A predicate runs in a filter closure,
        # each element runs inside map and nested lists are concatenated.
        self.take()  # for
        name = self.take()
        self.take()  # in
        items = self.expr(skill)
        if self.accept("if"):
            predicate = self.closure(skill, [name])
            predicate.result.add(self.expr(predicate))
            items = skill.call("filter", [items, Slot(predicate.name)])
        body = self.closure(skill, [name])
        if self.peek() == "for":
            body.result.add(self.comprehension(body, start))
            groups = skill.call("map", [items, Slot(body.name)])
            join = self.closure(skill, ["left", "right"])
            join.result.add(Slot().concat(*join.params))
            return skill.call("reduce", [groups, Slot(join.name), Slot(kind="data", size=0)])
        end = self.i
        self.i = start
        body.result.add(self.expr(body))
        self.i = end
        return skill.call("map", [items, Slot(body.name)])

    def args(self, skill, close, name=None, receiver=()):
        items = []
        field = ANY
        stop = None
        while self.peek() and not self.accept(close):
            start = self.i
            if start in self.comprehensions:
                self.i = self.comprehensions[start]
                items.append(self.comprehension(skill, start))
            else:
                items.append(self.expr(skill))
            if name in ("get", "put", "slice") and len(receiver) + len(items) == 2:
                field = self.key(start, self.i)
            if name == "slice" and len(receiver) + len(items) == 3:
                stop = self.key(start, self.i)
            self.accept(",")
        if name is not None:
            return skill.call(name, [*receiver, *items], field, stop)
        return items

    def expr(self, skill):
        value = self.atom(skill)
        while True:
            if self.peek() == "as" and self.peek(1).isidentifier():
                self.i += 2
                value = None
                continue
            mod = self.peek() == "mod" and self.peek(1) not in ("=", "[") and self.peek(2) != "="
            if not mod and self.peek() not in BINARY:
                break
            op = self.take()
            other = self.atom(skill)
            if op == "++":
                value = Slot().concat(value, other)
            elif op == "*" and (value or other):
                # Either operand may be a repeated list. Only a field
                # selection can carry a callable through multiplication.
                value = Slot().project(value, "repeat").add(other, ("repeat",))
            else:
                value = None
        return value

    def key(self, start, end):
        k = self.tokens[start]
        if end == start + 1:
            if k.isdigit():
                return int(k)
            if k.startswith(("'", '"')):
                return k[1:-1]
        if end == start + 2 and k == "-" and self.tokens[start + 1].isdigit():
            return -int(self.tokens[start + 1])
        return ANY

    def atom(self, skill):
        t = self.peek()
        if t in ("-", "not"):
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
            nested = self.closure(skill, params)
            if self.accept("=>"):
                nested.result.add(self.expr(nested))
            else:
                self.block(nested)
            return Slot(nested.name)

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
            comprehension = self.i in self.comprehensions
            items = self.args(skill, CLOSE[t])
            if (t == "(" or comprehension) and len(items) == 1:
                value = items[0]
            else:
                value = Slot(kind="data", size=len(items))
                for i, item in enumerate(items):
                    value.add(item, i)
        elif t == "{":
            value = Slot(kind="data")
            fields = []
            while self.peek() and not self.accept("}"):
                k = self.take()
                item = self.expr(skill) if self.accept(":") else skill.variable(k)
                fields.append(k[1:-1] if k.startswith(("'", '"')) else k)
                value.add(item, fields[-1])
                self.accept(",")
            value.fields = tuple(fields)
        elif t == "null":
            value = Slot(kind="null")
        elif not t.isidentifier() or t in ("true", "false"):
            value = None
        elif self.accept("("):
            value = self.args(skill, ")", t)
        else:
            value = skill.variable(t)
        while self.peek() in ("[", "."):
            if self.accept("["):
                key = self.key(self.i, self.end[self.i - 1])
                self.args(skill, "]")
                value = index(value, key)
            else:
                self.take()
                name = self.take()
                name = METHODS.get(name, name)
                value = self.args(skill, ")", name, (value,)) if self.accept("(") else None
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

    wild = [(ANY,) * i for i in range(MAX_RECURSIVE_FIELDS + 1)]
    while pending or todo:
        while pending:
            owner = pending.popleft()
            if owner in calls or owner not in skills:
                continue
            calls[owner] = set()
            bindings = defaultdict(list)
            # pic.gen_expr dispatches a native builtin before a named
            # skill, and a named skill before a local closure. Raw rt_
            # skills bypass the builtin table. Leaf file operations and
            # process launches matter even if their return is discarded.
            raw = owner.startswith("rt_") and "@" not in owner
            for name, local, args, result in skills[owner].calls:
                if not raw and name in builtins:
                    if name in ("write_file", "read_file", "read_at", "spawn"):
                        calls[owner].add("rt_" + name)
                    continue
                if name in skills:
                    link(owner, name, args, result)
                elif not raw and local.name is None:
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
        if keys and isinstance(keys[-1], int) and slot.size is not None:
            pos = keys[-1]
            if not -slot.size <= pos < slot.size:
                continue
            if pos < 0:
                keys = (*keys[:-1], slot.size + pos)
        state = (site, len(keys))
        prior = demands[slot].get(state)
        if prior is not None:
            if prior == keys or (len(keys) <= MAX_RECURSIVE_FIELDS and prior == wild[len(keys)]):
                continue
            # Keep shared fields of two explicit selectors. Once a path
            # contains a computed key, widen on the next disagreement
            # instead of revisiting every parent of a recursive record.
            if ANY in prior or ANY in keys:
                keys = (ANY,) * len(keys)
            else:
                keys = tuple(a if a == b else ANY for a, b in zip(prior, keys))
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
            elif keys and isinstance(key, tuple):
                k = source_index(src, key, keys[-1])
                if k is not None:
                    todo.append((src, site, (*keys[:-1], k)))
            elif keys and (key is ANY or keys[-1] in (key, ANY)):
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
