#!/usr/bin/env python3
"""W1 translator: Pi's Mind program expressions -> pic-compilable source.

A tool, not Pi source, for the same reason tools/w1_own_programs.py is a
tool: the corpus and the vocabulary it reads are text records
(out/pi_own_programs.txt, examples/native/golden/mind.out) produced for
langgrow to perceive, and this operates on that record format. The
translation itself is deterministic and meaning-preserving; no program
is hand-fixed and no corpus program is hardcoded.

What it does, per program in out/pi_own_programs.txt (the existing
corpus, reused unchanged so the before/after compile rates compare
exactly; the corpus is not regenerated):

  * Learned words w0..w6 are expanded from their definitions, read from
    the "night: new word" lines of golden/mind.out. A word whose
    definition is not there is left as-is and reported, never invented.
    Expansion is substitution of the word's parameter(s); free input
    names in a definition stay free, because that is what they mean in
    Mind: w0(a) = (n * a) multiplies by the current input n, and
    w1(a) = map(a, x) maps over the current input x. The corpus wrapper
    binds n/x/g/e, so the expanded form means the same there.
  * Mind's element-function notation becomes pic closures:
    map(e -> body, xs) -> mind_map(xs, fn(e) => body), and likewise
    filter/gmap; fold((acc, e) -> body, z, xs) and rec2 similarly.
    (pic's own map/filter take (list, fn), the opposite order to Mind,
    and do not propagate Mind's null; the mind_* helpers do.)
  * Mind primitives with a pic builtin of the same meaning map to it
    (len, sum, sort, min, max; rev -> reverse). The rest (head, last,
    take, drop, maxl, minl, tail, grid ops, upto, binom, sigma, ndig,
    nobj, gscale, fold, time ops, ...) become mind_* helper skills
    emitted into the generated source, only the ones used, with the
    semantics of opv/numk/objects_of in src/pi/mindcore.pi (including
    null on empty head/last/maxl/minl/tail, take/drop clamping, and
    the gscale/upto/binom guards).
  * if(c, a, b) (Mind ite) -> pic if-expression; recolour/colourmap
    -> an if-chain, first matching pair wins, as in sev. The mapped
    expression is repeated in the chain; Mind expressions are pure, so
    that changes cost, not meaning.
  * Anything else unknown is left untouched and reported.

Output: out/pi_own_programs_translated.txt in the same record format
langgrow reads, plus a summary: compile rate before (from the corpus
records) vs after, remaining failure signatures, unknown names, and
two meaning checks -- (1) programs that compiled before translation
are compiled and run both ways and their outputs compared; (2) every
translated program that compiles is run and its output compared with
an independent Python evaluation of the Mind expression under the
wrapper bindings, mirroring opv/sev semantics.
"""
import ast as py_ast
import re
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
PIC = ROOT / "seed" / "pic"
CORPUS = OUT / "pi_own_programs.txt"
DEST = OUT / "pi_own_programs_translated.txt"
MIND_OUT = ROOT / "examples/native/golden/mind.out"


class TranslateError(Exception):
    pass


# ---------------------------------------------------------------- parsing
TOKEN_RE = re.compile(
    r"\s*(//|\+\+|->|==|<=|>=|!=|[()<>+\-*%,^]|\d+|[A-Za-z_][A-Za-z0-9_]*)")


def tokenize(text):
    toks, i = [], 0
    while i < len(text):
        if text[i].isspace():
            i += 1
            continue
        m = TOKEN_RE.match(text, i)
        if not m:
            raise TranslateError(f"cannot tokenize at {text[i:i + 20]!r}")
        toks.append(m.group(1))
        i = m.end()
    return toks


# AST nodes are tuples: ("num", v) ("var", name) ("bin", op, a, b)
# ("call", name, [args]) ("lam", [params], body)
# ("colourmap", expr, [(from, to), ...])
class Parser:
    def __init__(self, text):
        self.toks = tokenize(text)
        self.i = 0

    def peek(self, k=0):
        j = self.i + k
        return self.toks[j] if j < len(self.toks) else None

    def next(self):
        t = self.peek()
        self.i += 1
        return t

    def expect(self, t):
        if self.next() != t:
            raise TranslateError(f"expected {t!r} in {self.toks!r}")

    def parse(self):
        node = self.expr()
        if self.i != len(self.toks):
            raise TranslateError(f"trailing tokens {self.toks[self.i:]!r}")
        return node

    def expr(self):
        # lambda:  e -> body   |   (acc, e) -> body
        t = self.peek()
        if t and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", t) \
                and self.peek(1) == "->":
            self.i += 2
            return ("lam", [t], self.expr())
        if t == "(" and self.peek(1) and self.peek(2) == "," \
                and self.peek(4) == ")" and self.peek(5) == "->":
            params = [self.peek(1), self.peek(3)]
            self.i += 6
            return ("lam", params, self.expr())
        return self.comparison()

    def comparison(self):
        node = self.additive()
        while self.peek() in ("<", "==", "<=", ">=", "!="):
            op = self.next()
            node = ("bin", op, node, self.additive())
        return node

    def additive(self):
        node = self.multiplicative()
        while self.peek() in ("+", "-", "++"):
            op = self.next()
            node = ("bin", op, node, self.multiplicative())
        return node

    def multiplicative(self):
        node = self.power()
        while self.peek() in ("*", "//", "%"):
            op = self.next()
            node = ("bin", op, node, self.power())
        return node

    def power(self):
        node = self.unary()
        if self.peek() == "^":
            self.next()
            node = ("bin", "^", node, self.power())
        return node

    def unary(self):
        if self.peek() == "-":
            self.next()
            node = self.unary()
            if node[0] == "num":
                return ("num", -node[1])
            return ("bin", "-", ("num", 0), node)
        return self.primary()

    def signed_int(self):
        sign = 1
        if self.peek() == "-":
            self.next()
            sign = -1
        t = self.next()
        if t is None or not t.isdigit():
            raise TranslateError(f"expected integer, got {t!r}")
        return sign * int(t)

    def primary(self):
        t = self.next()
        if t is None:
            raise TranslateError("unexpected end of expression")
        if t.isdigit():
            return ("num", int(t))
        if t == "(":
            node = self.expr()
            self.expect(")")
            return node
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", t):
            if self.peek() != "(":
                return ("var", t)
            self.next()
            if t in ("recolour", "colourmap"):
                base = self.expr()
                self.expect(",")
                pairs = []
                while self.peek() != ")":
                    a = self.signed_int()
                    self.expect("->")
                    b = self.signed_int()
                    pairs.append((a, b))
                self.expect(")")
                return ("colourmap", base, pairs)
            if t == "localrule":
                # show() prints only the case count; the table is not in
                # the text, so there is nothing faithful to translate to.
                raise TranslateError(
                    "localrule: rule table not present in printed form")
            args = []
            if self.peek() != ")":
                args.append(self.expr())
                while self.peek() == ",":
                    self.next()
                    args.append(self.expr())
            self.expect(")")
            return ("call", t, args)
        raise TranslateError(f"unexpected token {t!r}")


def parse_expr(text):
    return Parser(text).parse()


# ------------------------------------------------------------- vocabulary
def read_vocab(path=MIND_OUT):
    """wK -> ([param names], body AST), from 'night: new word' lines."""
    vocab = {}
    for line in path.read_text().splitlines():
        m = re.match(r"\s*night: new word (w\d+)\(([^)]*)\) -> \S+ = "
                     r"(.+?)\s+\(saves \d+\)\s*$", line)
        if m:
            params = [p.split(":")[0].strip()
                      for p in m.group(2).split(",") if p.strip()]
            vocab[m.group(1)] = (params, parse_expr(m.group(3)))
    return vocab


def subst(node, env):
    kind = node[0]
    if kind == "var":
        return env.get(node[1], node)
    if kind == "num":
        return node
    if kind == "bin":
        return ("bin", node[1], subst(node[2], env), subst(node[3], env))
    if kind == "call":
        return ("call", node[1], [subst(a, env) for a in node[2]])
    if kind == "lam":
        inner = {k: v for k, v in env.items() if k not in node[1]}
        return ("lam", node[1], subst(node[2], inner))
    if kind == "colourmap":
        return ("colourmap", subst(node[1], env), node[2])
    raise TranslateError(f"bad node {node!r}")


def expand_words(node, vocab, unknown, depth=0):
    if depth > 100:
        raise TranslateError("word expansion too deep (recursive word?)")
    kind = node[0]
    if kind in ("num", "var"):
        return node
    if kind == "bin":
        return ("bin", node[1],
                expand_words(node[2], vocab, unknown, depth),
                expand_words(node[3], vocab, unknown, depth))
    if kind == "lam":
        return ("lam", node[1],
                expand_words(node[2], vocab, unknown, depth))
    if kind == "colourmap":
        return ("colourmap",
                expand_words(node[1], vocab, unknown, depth), node[2])
    if kind == "call":
        name, args = node[1], node[2]
        args = [expand_words(a, vocab, unknown, depth) for a in args]
        if re.fullmatch(r"w\d+", name):
            if name not in vocab:
                unknown.add(name)
                return ("call", name, args)
            params, body = vocab[name]
            if len(args) != len(params):
                raise TranslateError(
                    f"{name} takes {len(params)} argument(s), "
                    f"got {len(args)}")
            return expand_words(subst(body, dict(zip(params, args))),
                                vocab, unknown, depth + 1)
        return ("call", name, args)
    raise TranslateError(f"bad node {node!r}")


# ---------------------------------------------------------------- helpers
# mind_* skills emitted into generated source when used. Semantics mirror
# opv/numk/objects_of in src/pi/mindcore.pi. Only used helpers (and their
# dependencies) are emitted.
HELPERS = {
    "mind_head": """skill mind_head(xs) -> Any {
  if len(xs) == 0 { return null }
  return xs[0]
}
""",
    "mind_last": """skill mind_last(xs) -> Any {
  if len(xs) == 0 { return null }
  return xs[len(xs) - 1]
}
""",
    "mind_tail": """skill mind_tail(xs) -> Any {
  if len(xs) == 0 { return null }
  return slice(xs, 1, len(xs))
}
""",
    "mind_maxl": """skill mind_maxl(xs) -> Any {
  if len(xs) == 0 { return null }
  let m = xs[0]
  for v in xs { if v > m { let m = v } }
  return m
}
""",
    "mind_minl": """skill mind_minl(xs) -> Any {
  if len(xs) == 0 { return null }
  let m = xs[0]
  for v in xs { if v < m { let m = v } }
  return m
}
""",
    "mind_take": """skill mind_take(k, xs) -> Any {
  if k <= 0 { return [] }
  return slice(xs, 0, min(k, len(xs)))
}
""",
    "mind_drop": """skill mind_drop(k, xs) -> Any {
  if k <= 0 { return xs }
  return slice(xs, min(k, len(xs)), len(xs))
}
""",
    "mind_map": """skill mind_map(xs, f) -> Any {
  let out = []
  for el in xs {
    let v = f(el)
    if v == null { return null }
    let out = append(out, v)
  }
  return out
}
""",
    "mind_filter": """skill mind_filter(xs, f) -> Any {
  let out = []
  for el in xs {
    let v = f(el)
    if v == null { return null }
    if v != 0 { let out = append(out, el) }
  }
  return out
}
""",
    "mind_fold": """skill mind_fold(xs, z, f) -> Any {
  let acc = z
  for el in xs {
    let acc = f(acc, el)
    if acc == null { return null }
  }
  return acc
}
""",
    "mind_rec2": """skill mind_rec2(f, z0, z1, k) -> Any {
  if k < 0 or k > 400 { return null }
  if k == 0 { return z0 }
  let a = z0
  let b = z1
  for i in range(1, k) {
    let c = f(b, a)
    if c == null { return null }
    let a = b
    let b = c
  }
  return b
}
""",
    "mind_gflipv": """skill mind_gflipv(g) -> Any { return reverse(g) }
""",
    "mind_gfliph": """skill mind_gfliph(g) -> Any {
  let out = []
  for r in g { let out = append(out, reverse(r)) }
  return out
}
""",
    "mind_gtrans": """skill mind_gtrans(g) -> Any {
  if len(g) == 0 { return null }
  let w = len(g[0])
  for r in g { if len(r) != w { return null } }
  let out = []
  for j in range(0, w) {
    let col = []
    for r in g { let col = append(col, r[j]) }
    let out = append(out, col)
  }
  return out
}
""",
    "mind_gmap": """skill mind_gmap(g, f) -> Any {
  let out = []
  for r in g {
    let row = []
    for el in r {
      let v = f(el)
      if v == null { return null }
      let row = append(row, v)
    }
    let out = append(out, row)
  }
  return out
}
""",
    "mind_gh": """skill mind_gh(g) -> Any { return len(g) }
""",
    "mind_gw": """skill mind_gw(g) -> Any {
  if len(g) == 0 { return null }
  return len(g[0])
}
""",
    "mind_gvcat": """skill mind_gvcat(a, b) -> Any {
  if len(a) == 0 or len(b) == 0 { return null }
  if len(a[0]) != len(b[0]) { return null }
  return a ++ b
}
""",
    "mind_ghcat": """skill mind_ghcat(a, b) -> Any {
  if len(a) != len(b) { return null }
  let out = []
  for i in range(0, len(a)) { let out = append(out, a[i] ++ b[i]) }
  return out
}
""",
    "mind_gscale": """skill mind_gscale(k, g) -> Any {
  if k < 2 or k > 5 { return null }
  if len(g) * k > 30 { return null }
  let out = []
  for r in g {
    let row = []
    for v in r {
      for i in range(0, k) { let row = append(row, v) }
    }
    for i in range(0, k) { let out = append(out, row) }
  }
  return out
}
""",
    "mind_upto": """skill mind_upto(k) -> Any {
  if typeof(k) != "int" { return null }
  if k < 0 or k > 400 { return null }
  let out = []
  for i in range(1, k + 1) { let out = append(out, i) }
  return out
}
""",
    "mind_binom": """skill mind_binom(n, k) -> Any {
  if typeof(n) != "int" or typeof(k) != "int" { return null }
  if n < 0 or k < 0 or k > n or n > 60 { return 0 }
  let r = 1
  for i in range(0, k) { let r = r * (n - i) // (i + 1) }
  return r
}
""",
    "mind_isprime": """skill mind_isprime(n) -> Any {
  if typeof(n) != "int" { return null }
  if n < 2 { return false }
  let d = 2
  while d * d <= n {
    if n % d == 0 { return false }
    let d = d + 1
  }
  return true
}
""",
    "mind_primen": """skill mind_primen(n) -> Any {
  if typeof(n) != "int" { return null }
  if n < 1 or n > 2000 { return null }
  let c = 1
  let k = 0
  while k < n {
    let c = c + 1
    if mind_isprime(c) { let k = k + 1 }
  }
  return c
}
""",
    "mind_digsum": """skill mind_digsum(n) -> Any {
  if typeof(n) != "int" or n < 0 { return null }
  let t = 0
  let m = n
  while m > 0 {
    let t = t + m % 10
    let m = m // 10
  }
  return t
}
""",
    "mind_ndig": """skill mind_ndig(n) -> Any {
  if typeof(n) != "int" or n < 0 { return null }
  let t = 1
  let m = n
  while m >= 10 {
    let t = t + 1
    let m = m // 10
  }
  return t
}
""",
    "mind_ndiv": """skill mind_ndiv(n) -> Any {
  if typeof(n) != "int" or n < 1 or n > 10000000 { return null }
  let c = 0
  let d = 1
  while d * d <= n {
    if n % d == 0 {
      let c = c + 1
      if d * d != n { let c = c + 1 }
    }
    let d = d + 1
  }
  return c
}
""",
    "mind_sigma": """skill mind_sigma(n) -> Any {
  if typeof(n) != "int" or n < 1 or n > 10000000 { return null }
  let sg = 0
  let d = 1
  while d * d <= n {
    if n % d == 0 {
      let sg = sg + d
      if d * d != n { let sg = sg + n // d }
    }
    let d = d + 1
  }
  return sg
}
""",
    "mind_background": """skill mind_background(g) -> Any {
  let cnt = arr(16)
  for r in g {
    for v in r {
      if v >= 0 and v < 16 { do aset(cnt, v, aget(cnt, v) + 1) }
    }
  }
  let bg = 0
  for c in range(0, 16) {
    if aget(cnt, c) > aget(cnt, bg) { let bg = c }
  }
  return bg
}
""",
    "mind_objects": """skill mind_objects(g) -> Any {
  let h = len(g)
  if h == 0 { return [] }
  let w = len(g[0])
  if h * w > 4096 { return [] }
  let bg = mind_background(g)
  let seen = arr(h * w)
  let queue = arr(h * w)
  let out = []
  for start in range(0, h * w) {
    let sr = start // w
    let sc = start % w
    if aget(seen, start) == 0 and g[sr][sc] != bg {
      let c = g[sr][sc]
      do aset(seen, start, 1)
      do aset(queue, 0, start)
      let qh = 0
      let qt = 1
      let r0 = sr
      let r1 = sr
      let c0 = sc
      let c1 = sc
      while qh < qt {
        let p = aget(queue, qh)
        let qh = qh + 1
        let pr = p // w
        let pc = p % w
        let r0 = min(r0, pr)
        let r1 = max(r1, pr)
        let c0 = min(c0, pc)
        let c1 = max(c1, pc)
        for d in [[0 - 1, 0], [1, 0], [0, 0 - 1], [0, 1]] {
          let nr = pr + d[0]
          let nc = pc + d[1]
          if nr >= 0 and nr < h and nc >= 0 and nc < w {
            let q = nr * w + nc
            if aget(seen, q) == 0 and g[nr][nc] == c {
              do aset(seen, q, 1)
              do aset(queue, qt, q)
              let qt = qt + 1
            }
          }
        }
      }
      let out = append(out, [c, qt, r0, c0, r1, c1])
    }
  }
  return out
}
""",
    "mind_nobj": """skill mind_nobj(g) -> Any { return len(mind_objects(g)) }
""",
    "mind_subgrid": """skill mind_subgrid(g, r0, c0, r1, c1) -> Any {
  let out = []
  for r in range(r0, r1 + 1) { let out = append(out, slice(g[r], c0, c1 + 1)) }
  return out
}
""",
    "mind_crop": """skill mind_crop(g) -> Any {
  let obs = mind_objects(g)
  if len(obs) == 0 { return null }
  let r0 = obs[0][2]
  let c0 = obs[0][3]
  let r1 = obs[0][4]
  let c1 = obs[0][5]
  for o in obs {
    let r0 = min(r0, o[2])
    let c0 = min(c0, o[3])
    let r1 = max(r1, o[4])
    let c1 = max(c1, o[5])
  }
  return mind_subgrid(g, r0, c0, r1, c1)
}
""",
    "mind_crop_obj": """skill mind_crop_obj(g, big) -> Any {
  let obs = mind_objects(g)
  if len(obs) == 0 { return null }
  let best = obs[0]
  let tie = false
  for o in slice(obs, 1, len(obs)) {
    let better = o[1] < best[1]
    if big { let better = o[1] > best[1] }
    if better {
      let best = o
      let tie = false
    } else {
      if o[1] == best[1] { let tie = true }
    }
  }
  if tie { return null }
  return mind_subgrid(g, best[2], best[3], best[4], best[5])
}
""",
    "mind_objbig": """skill mind_objbig(g) -> Any { return mind_crop_obj(g, true) }
""",
    "mind_objsmall": """skill mind_objsmall(g) -> Any { return mind_crop_obj(g, false) }
""",
    "mind_fill": """skill mind_fill(c, g) -> Any {
  let h = len(g)
  if h == 0 { return null }
  let w = len(g[0])
  if h * w > 4096 or c < 0 or c > 9 { return null }
  let bg = mind_background(g)
  let out_ = arr(h * w)
  let queue = arr(h * w)
  let qt = 0
  for r in range(0, h) {
    for k in range(0, w) {
      if (r == 0 or r == h - 1 or k == 0 or k == w - 1) and g[r][k] == bg {
        do aset(out_, r * w + k, 1)
        do aset(queue, qt, r * w + k)
        let qt = qt + 1
      }
    }
  }
  let qh = 0
  while qh < qt {
    let p = aget(queue, qh)
    let qh = qh + 1
    let pr = p // w
    let pc = p % w
    for d in [[0 - 1, 0], [1, 0], [0, 0 - 1], [0, 1]] {
      let nr = pr + d[0]
      let nc = pc + d[1]
      if nr >= 0 and nr < h and nc >= 0 and nc < w {
        let q = nr * w + nc
        if aget(out_, q) == 0 and g[nr][nc] == bg {
          do aset(out_, q, 1)
          do aset(queue, qt, q)
          let qt = qt + 1
        }
      }
    }
  }
  let res = []
  let changed = false
  for r in range(0, h) {
    let row = []
    for k in range(0, w) {
      if g[r][k] == bg and aget(out_, r * w + k) == 0 {
        let row = append(row, c)
        let changed = true
      } else {
        let row = append(row, g[r][k])
      }
    }
    let res = append(res, row)
  }
  if changed == false { return null }
  return res
}
""",
    "mind_gravity": """skill mind_gravity(g) -> Any {
  let h = len(g)
  if h == 0 { return null }
  let w = len(g[0])
  let bg = mind_background(g)
  let cols = []
  for k in range(0, w) {
    let stack = []
    for r in range(0, h) {
      if g[r][k] != bg { let stack = append(stack, g[r][k]) }
    }
    let col = []
    for i in range(0, h - len(stack)) { let col = append(col, bg) }
    let cols = append(cols, col ++ stack)
  }
  return mind_gtrans(cols)
}
""",
    "mind_moment_ok": """skill mind_moment_ok(v) -> Any {
  if typeof(v) != "list" or len(v) != 3 { return false }
  if typeof(v[0]) != "int" or typeof(v[1]) != "int" or typeof(v[2]) != "int" { return false }
  return v[0] >= 0 and v[1] >= 0 and v[1] < 24 and v[2] >= 0 and v[2] < 60
}
""",
    "mind_tmins": """skill mind_tmins(v) -> Any {
  if mind_moment_ok(v) == false { return null }
  return ((v[0] * 24) + v[1]) * 60 + v[2]
}
""",
    "mind_twday": """skill mind_twday(v) -> Any {
  if mind_moment_ok(v) == false { return null }
  return v[0] % 7
}
""",
    "mind_tmoment": """skill mind_tmoment(k) -> Any {
  if typeof(k) != "int" or k < 0 or k > 100000000 { return null }
  return [k // 1440, (k % 1440) // 60, k % 60]
}
""",
}

HELPER_DEPS = {
    "mind_primen": ["mind_isprime"],
    "mind_objects": ["mind_background"],
    "mind_nobj": ["mind_objects"],
    "mind_crop": ["mind_objects", "mind_subgrid"],
    "mind_crop_obj": ["mind_objects", "mind_subgrid"],
    "mind_objbig": ["mind_crop_obj"],
    "mind_objsmall": ["mind_crop_obj"],
    "mind_fill": ["mind_background"],
    "mind_gravity": ["mind_background", "mind_gtrans"],
    "mind_tmins": ["mind_moment_ok"],
    "mind_twday": ["mind_moment_ok"],
}

# Mind primitive -> (pic name, helper needed or None). Argument order is
# Mind's, except map/filter/gmap/fold handled specially in emit().
PRIMITIVES = {
    "len": "len", "sum": "sum", "sort": "sort",
    "min": "min", "max": "max", "rev": "reverse",
    "head": "mind_head", "last": "mind_last", "tail": "mind_tail",
    "maxl": "mind_maxl", "minl": "mind_minl",
    "take": "mind_take", "drop": "mind_drop",
    "gflipv": "mind_gflipv", "gfliph": "mind_gfliph",
    "gtrans": "mind_gtrans", "gh": "mind_gh", "gw": "mind_gw",
    "gvcat": "mind_gvcat", "ghcat": "mind_ghcat",
    "gscale": "mind_gscale", "upto": "mind_upto",
    "binom": "mind_binom", "isprime": "mind_isprime",
    "primen": "mind_primen", "digsum": "mind_digsum",
    "ndig": "mind_ndig", "ndiv": "mind_ndiv", "sigma": "mind_sigma",
    "nobj": "mind_nobj", "crop": "mind_crop",
    "objbig": "mind_objbig", "objsmall": "mind_objsmall",
    "fill": "mind_fill", "gravity": "mind_gravity",
    "tmins": "mind_tmins", "tmoment": "mind_tmoment",
    "twday": "mind_twday",
}


def emit(node, used_helpers, unknown):
    kind = node[0]
    if kind == "num":
        v = node[1]
        return str(v) if v >= 0 else f"(0 - {-v})"
    if kind == "var":
        return node[1]
    if kind == "bin":
        return (f"({emit(node[2], used_helpers, unknown)} {node[1]} "
                f"{emit(node[3], used_helpers, unknown)})")
    if kind == "lam":
        params = ", ".join(node[1])
        return f"fn({params}) => {emit(node[2], used_helpers, unknown)}"
    if kind == "colourmap":
        base = emit(node[1], used_helpers, unknown)
        out = base
        for a, b in reversed(node[2]):
            bv = str(b) if b >= 0 else f"(0 - {-b})"
            out = f"(if ({base} == {a if a >= 0 else f'(0 - {-a})'}) " \
                  f"{{ {bv} }} else {{ {out} }})"
        return out
    if kind == "call":
        name, args = node[1], node[2]

        def fn_arg(arg, default_params):
            if arg[0] == "lam":
                return emit(arg, used_helpers, unknown)
            params = ", ".join(default_params)
            return (f"fn({params}) => "
                    f"{emit(arg, used_helpers, unknown)}")

        if name in ("map", "filter") and len(args) == 2:
            helper = "mind_" + name
            used_helpers.add(helper)
            return (f"{helper}({emit(args[1], used_helpers, unknown)}, "
                    f"{fn_arg(args[0], ['e'])})")
        if name == "gmap" and len(args) == 2:
            used_helpers.add("mind_gmap")
            return (f"mind_gmap({emit(args[1], used_helpers, unknown)}, "
                    f"{fn_arg(args[0], ['e'])})")
        if name == "fold" and len(args) == 3:
            used_helpers.add("mind_fold")
            return (f"mind_fold({emit(args[2], used_helpers, unknown)}, "
                    f"{emit(args[1], used_helpers, unknown)}, "
                    f"{fn_arg(args[0], ['acc', 'e'])})")
        if name == "rec2" and len(args) == 3:
            # Mind evaluates rec2 at k = the input n (see sev/rec2_run).
            used_helpers.add("mind_rec2")
            return (f"mind_rec2({fn_arg(args[0], ['prev', 'prev2'])}, "
                    f"{emit(args[1], used_helpers, unknown)}, "
                    f"{emit(args[2], used_helpers, unknown)}, n)")
        if name in ("if", "ite", "iteL", "iteG") and len(args) == 3:
            return (f"(if {emit(args[0], used_helpers, unknown)} "
                    f"{{ {emit(args[1], used_helpers, unknown)} }} "
                    f"else {{ {emit(args[2], used_helpers, unknown)} }})")
        if name in PRIMITIVES:
            pic_name = PRIMITIVES[name]
            if pic_name in HELPERS:
                used_helpers.add(pic_name)
            inner = ", ".join(emit(a, used_helpers, unknown) for a in args)
            return f"{pic_name}({inner})"
        unknown.add(name)
        inner = ", ".join(emit(a, used_helpers, unknown) for a in args)
        return f"{name}({inner})"
    raise TranslateError(f"bad node {node!r}")


def helper_source(used):
    ordered, seen = [], set()

    def visit(name):
        if name in seen:
            return
        seen.add(name)
        for dep in HELPER_DEPS.get(name, []):
            visit(dep)
        ordered.append(name)

    for name in sorted(used):
        visit(name)
    return "".join(HELPERS[n] for n in ordered)


def translate_program(code, vocab):
    """Corpus wrapper program -> (translated code, unknown names)."""
    m = re.search(r"(?m)^(\s*return )(.*)$", code)
    if not m:
        raise TranslateError("no return line in corpus program")
    expr_text = m.group(2).strip()
    unknown = set()
    node = expand_words(parse_expr(expr_text), vocab, unknown)
    used = set()
    emitted = emit(node, used, unknown)
    head = "# translated from Pi's Mind language by tools/w1_translate.py\n"
    return (head + helper_source(used) + code[:m.start(2)] + emitted
            + code[m.end(2):], unknown)


# ------------------------------------------------- Mind evaluator (check)
# Independent evaluation of a Mind expression under the wrapper bindings,
# mirroring opv/sev in src/pi/mindcore.pi. Used only to check that the
# translated program computes the same value. None is Mind's null.
def _background(g):
    cnt = [0] * 16
    for r in g:
        for v in r:
            if 0 <= v < 16:
                cnt[v] += 1
    bg = 0
    for c in range(16):
        if cnt[c] > cnt[bg]:
            bg = c
    return bg


def _objects(g):
    if not g or len(g) * len(g[0]) > 4096:
        return []
    h, w, bg = len(g), len(g[0]), _background(g)
    seen, out = set(), []
    for sr in range(h):
        for sc in range(w):
            if (sr, sc) in seen or g[sr][sc] == bg:
                continue
            c, queue = g[sr][sc], [(sr, sc)]
            seen.add((sr, sc))
            cells = []
            while queue:
                pr, pc = queue.pop()
                cells.append((pr, pc))
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = pr + dr, pc + dc
                    if 0 <= nr < h and 0 <= nc < w \
                            and (nr, nc) not in seen and g[nr][nc] == c:
                        seen.add((nr, nc))
                        queue.append((nr, nc))
            rs = [p[0] for p in cells]
            cs = [p[1] for p in cells]
            out.append([c, len(cells), min(rs), min(cs), max(rs), max(cs)])
    return out


def _isprime(n):
    if not isinstance(n, int) or isinstance(n, bool):
        return None
    if n < 2:
        return 0
    d = 2
    while d * d <= n:
        if n % d == 0:
            return 0
        d += 1
    return 1


def evaluate(node, env):
    kind = node[0]
    if kind == "num":
        return node[1]
    if kind == "var":
        return env[node[1]]
    if kind == "bin":
        a = evaluate(node[2], env)
        b = evaluate(node[3], env)
        if a is None or b is None:
            return None
        op = node[1]
        if op in ("//", "%") and b == 0:
            return None
        if op == "+":
            r = a + b
        elif op == "-":
            r = a - b
        elif op == "*":
            r = a * b
        elif op == "//":
            r = a // b
        elif op == "%":
            r = a % b
        elif op == "^":
            r = a ** b
        elif op == "++":
            return a + b
        elif op == "<":
            return 1 if a < b else 0
        elif op == "==":
            return 1 if a == b else 0
        elif op == "<=":
            return 1 if a <= b else 0
        elif op == ">=":
            return 1 if a >= b else 0
        elif op == "!=":
            return 1 if a != b else 0
        else:
            raise TranslateError(f"bad operator {op}")
        # opv: values beyond +-10^15 are "no value"
        if abs(r) > 10 ** 15:
            return None
        return r
    if kind == "colourmap":
        v = evaluate(node[1], env)
        if v is None:
            return None
        for a, b in node[2]:
            if v == a:
                return b
        return v
    if kind == "lam":
        return ("closure", node[1], node[2], dict(env))
    if kind == "call":
        name, args = node[1], node[2]

        def fn_of(arg, params):
            if arg[0] == "lam":
                return evaluate(arg, env)
            return ("closure", params, arg, dict(env))

        def call_fn(fn, values):
            _, params, body, cap = fn
            inner = dict(cap)
            inner.update(zip(params, values))
            return evaluate(body, inner)

        if name in ("map", "filter", "gmap"):
            f = fn_of(args[0], ["e"])
            xs = evaluate(args[1], env)
            if xs is None:
                return None
            if name == "gmap":
                out = []
                for row in xs:
                    new_row = []
                    for el in row:
                        v = call_fn(f, [el])
                        if v is None:
                            return None
                        new_row.append(v)
                    out.append(new_row)
                return out
            out = []
            for el in xs:
                v = call_fn(f, [el])
                if v is None:
                    return None
                if name == "map":
                    out.append(v)
                elif v != 0:
                    out.append(el)
            return out
        if name == "fold":
            f = fn_of(args[0], ["acc", "e"])
            acc = evaluate(args[1], env)
            xs = evaluate(args[2], env)
            if acc is None or xs is None:
                return None
            for el in xs:
                acc = call_fn(f, [acc, el])
                if acc is None:
                    return None
            return acc
        if name == "rec2":
            f = fn_of(args[0], ["prev", "prev2"])
            z0 = evaluate(args[1], env)
            z1 = evaluate(args[2], env)
            k = env["n"]
            if z0 is None or z1 is None or k < 0 or k > 400:
                return None
            if k == 0:
                return z0
            a, b = z0, z1
            for _ in range(1, k):
                c = call_fn(f, [b, a])
                if c is None:
                    return None
                a, b = b, c
            return b
        if name in ("if", "ite", "iteL", "iteG"):
            c = evaluate(args[0], env)
            if c is None:
                return None
            return evaluate(args[1] if c != 0 else args[2], env)
        vals = [evaluate(a, env) for a in args]
        if any(v is None for v in vals):
            return None
        return apply_primitive(name, vals)
    raise TranslateError(f"bad node {node!r}")


def apply_primitive(name, v):
    if name == "len":
        return len(v[0])
    if name == "sum":
        return sum(v[0])
    if name == "sort":
        return sorted(v[0])
    if name == "min":
        return min(v)
    if name == "max":
        return max(v)
    if name == "rev":
        return list(reversed(v[0]))
    if name in ("head", "last", "tail", "maxl", "minl"):
        if len(v[0]) == 0:
            return None
        return {"head": v[0][0], "last": v[0][-1], "tail": v[0][1:],
                "maxl": max(v[0]), "minl": min(v[0])}[name]
    if name == "take":
        return [] if v[0] <= 0 else v[1][:min(v[0], len(v[1]))]
    if name == "drop":
        return v[1] if v[0] <= 0 else v[1][min(v[0], len(v[1])):]
    if name == "gflipv":
        return list(reversed(v[0]))
    if name == "gfliph":
        return [list(reversed(r)) for r in v[0]]
    if name == "gtrans":
        if not v[0] or any(len(r) != len(v[0][0]) for r in v[0]):
            return None
        return [list(col) for col in zip(*v[0])]
    if name == "gh":
        return len(v[0])
    if name == "gw":
        return None if not v[0] else len(v[0][0])
    if name == "gvcat":
        if not v[0] or not v[1] or len(v[0][0]) != len(v[1][0]):
            return None
        return v[0] + v[1]
    if name == "ghcat":
        if len(v[0]) != len(v[1]):
            return None
        return [a + b for a, b in zip(v[0], v[1])]
    if name == "gscale":
        k, g = v
        if k < 2 or k > 5 or len(g) * k > 30:
            return None
        out = []
        for r in g:
            row = [x for x in r for _ in range(k)]
            out.extend([list(row) for _ in range(k)])
        return out
    if name == "upto":
        if v[0] < 0 or v[0] > 400:
            return None
        return list(range(1, v[0] + 1))
    if name == "binom":
        n, k = v
        if n < 0 or k < 0 or k > n or n > 60:
            return 0
        r = 1
        for i in range(k):
            r = r * (n - i) // (i + 1)
        return r
    if name == "isprime":
        return _isprime(v[0])
    if name == "primen":
        if v[0] < 1 or v[0] > 2000:
            return None
        c, k = 1, 0
        while k < v[0]:
            c += 1
            if _isprime(c):
                k += 1
        return c
    if name in ("digsum", "ndig", "ndiv", "sigma"):
        n = v[0]
        if name == "digsum":
            if n < 0:
                return None
            t, m = 0, n
            while m > 0:
                t += m % 10
                m //= 10
            return t
        if name == "ndig":
            if n < 0:
                return None
            t, m = 1, n
            while m >= 10:
                t += 1
                m //= 10
            return t
        if n < 1 or n > 10 ** 7:
            return None
        divs = [d for d in range(1, n + 1) if n % d == 0]
        return len(divs) if name == "ndiv" else sum(divs)
    if name == "nobj":
        return len(_objects(v[0]))
    if name in ("crop", "objbig", "objsmall"):
        obs = _objects(v[0])
        if not obs:
            return None
        if name == "crop":
            r0 = min(o[2] for o in obs)
            c0 = min(o[3] for o in obs)
            r1 = max(o[4] for o in obs)
            c1 = max(o[5] for o in obs)
        else:
            sizes = [o[1] for o in obs]
            best_size = max(sizes) if name == "objbig" else min(sizes)
            best = [o for o in obs if o[1] == best_size]
            if len(best) != 1:
                return None
            _, _, r0, c0, r1, c1 = best[0]
        return [row[c0:c1 + 1] for row in v[0][r0:r1 + 1]]
    if name == "fill":
        c, g = v
        if not g or len(g) * len(g[0]) > 4096 or c < 0 or c > 9:
            return None
        h, w, bg = len(g), len(g[0]), _background(g)
        reach, queue = set(), []
        for r in range(h):
            for k in range(w):
                if (r in (0, h - 1) or k in (0, w - 1)) and g[r][k] == bg:
                    reach.add((r, k))
                    queue.append((r, k))
        while queue:
            pr, pc = queue.pop()
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = pr + dr, pc + dc
                if 0 <= nr < h and 0 <= nc < w \
                        and (nr, nc) not in reach and g[nr][nc] == bg:
                    reach.add((nr, nc))
                    queue.append((nr, nc))
        res = [[c if g[r][k] == bg and (r, k) not in reach else g[r][k]
                for k in range(w)] for r in range(h)]
        return res if res != g else None
    if name == "gravity":
        g = v[0]
        bg = _background(g)
        cols = []
        for k in range(len(g[0])):
            stack = [g[r][k] for r in range(len(g)) if g[r][k] != bg]
            cols.append([bg] * (len(g) - len(stack)) + stack)
        return [list(row) for row in zip(*cols)]
    if name in ("tmins", "twday"):
        m = v[0]
        if len(m) != 3 or m[0] < 0 or not (0 <= m[1] < 24) \
                or not (0 <= m[2] < 60):
            return None
        return m[0] % 7 if name == "twday" else ((m[0] * 24) + m[1]) * 60 + m[2]
    if name == "tmoment":
        k = v[0]
        if k < 0 or k > 100000000:
            return None
        return [k // 1440, (k % 1440) // 60, k % 60]
    raise TranslateError(f"unknown primitive {name}")


# ------------------------------------------------------------------- main
def signature(msg):
    """Mirror langgrow.pi gr_sig()."""
    m = msg
    k = m.find("pic: ")
    if k >= 0:
        m = m[k + 5:]
    m = m.splitlines()[0].split(" -- ")[0] if m else m
    g = m.find(" got ")
    if g >= 0:
        m = m[:g + 5] + "X"
    u = m.find("unknown function ")
    if u >= 0:
        m = m[:u + 17] + "X()"
    a = m.find(" (after")
    if a >= 0:
        m = m[:a]
    return m.strip()


def read_corpus(path=CORPUS):
    records = []
    for rec in path.read_text().split("=== end\n"):
        if "\n---\n" not in rec:
            continue
        head, code = rec.split("\n---\n", 1)
        records.append((head.strip() == "=== ok", code))
    return records


def wrapper_env(code):
    env = {}
    for name, value in re.findall(r"let (\w+) = (.+)", code):
        env[name] = py_ast.literal_eval(value.strip())
    return env


def compile_and_run(code, td, tag):
    src = Path(td) / f"{tag}.pi"
    dst = Path(td) / tag
    src.write_text(code)
    r = subprocess.run([str(PIC), str(src), str(dst)], cwd=ROOT,
                       capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        return (r.stdout + r.stderr).strip(), None
    r = subprocess.run([str(dst)], cwd=ROOT, capture_output=True,
                       text=True, timeout=30)
    return "", (r.stdout + r.stderr).strip()


def main():
    vocab = read_vocab()
    print(f"vocabulary: {len(vocab)} word definitions from "
          f"{MIND_OUT.relative_to(ROOT)}: "
          + ", ".join(sorted(vocab)))
    records = read_corpus()
    before_ok = sum(1 for ok, _ in records if ok)
    translated, unknowns, errors = [], Counter(), []
    for i, (ok, code) in enumerate(records):
        try:
            new_code, unknown = translate_program(code, vocab)
        except TranslateError as e:
            new_code, unknown = code, set()
            errors.append((i, str(e)))
        translated.append(new_code)
        unknowns.update(unknown)
    if errors:
        print(f"translation errors: {len(errors)} {errors[:5]}")
    if unknowns:
        print(f"unknown names left as-is: {dict(unknowns)}")

    with tempfile.TemporaryDirectory() as td:
        jobs = [(i, translated[i], f"t{i}") for i in range(len(records))]
        jobs += [(len(records) + i, records[i][1], f"o{i}")
                 for i in range(len(records)) if records[i][0]]
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = dict(zip(
                [j[0] for j in jobs],
                pool.map(lambda j: compile_and_run(j[1], td, j[2]), jobs)))

    out_records, sigs, after_ok = [], Counter(), 0
    meaning_match = meaning_mismatch = meaning_skip = 0
    mismatch_examples = []
    orig_match = orig_mismatch = 0
    for i, (ok, code) in enumerate(records):
        msg, output = results[i]
        if msg == "":
            after_ok += 1
            out_records.append(f"=== ok\n---\n{translated[i]}=== end\n")
            # meaning check 2: translated output vs Mind evaluation
            try:
                expr = re.search(r"(?m)^\s*return (.*)$", code).group(1)
                node = expand_words(parse_expr(expr.strip()), vocab, set())
                want = evaluate(node, wrapper_env(code))
                got = py_ast.literal_eval(output.replace("null", "None"))
                if want == got:
                    meaning_match += 1
                else:
                    meaning_mismatch += 1
                    mismatch_examples.append((i, expr.strip(), want, got))
            except Exception as e:  # evaluator could not judge this one
                meaning_skip += 1
                mismatch_examples.append((i, "evaluator", repr(e), output))
        else:
            sigs[signature(msg)] += 1
            out_records.append(
                f"=== fail\n{msg}\n---\n{translated[i]}=== end\n")
        if ok:
            # meaning check 1: original vs translated, both run
            _, orig_output = results[len(records) + i]
            if msg == "" and orig_output == output:
                orig_match += 1
            else:
                orig_mismatch += 1
                mismatch_examples.append(
                    (i, "original-vs-translated", orig_output, output))
    DEST.write_text("".join(out_records))
    total = len(records)
    print(f"corpus: {total} programs (existing {CORPUS.relative_to(ROOT)}, "
          f"reused unchanged)")
    print(f"compiled before: {before_ok}/{total} "
          f"({before_ok / total:.1%})")
    print(f"compiled after:  {after_ok}/{total} "
          f"({after_ok / total:.1%})")
    print("remaining failure signatures (langgrow gr_sig):")
    for sig, n in sigs.most_common():
        print(f"  {n:4d}  {sig}")
    print(f"meaning check, originally-compiling programs run both ways: "
          f"{orig_match} match, {orig_mismatch} mismatch")
    print(f"meaning check, translated output vs Mind evaluation: "
          f"{meaning_match} match, {meaning_mismatch} mismatch, "
          f"{meaning_skip} not judged")
    for ex in mismatch_examples[:10]:
        print(f"  mismatch {ex}")
    print(f"wrote {DEST} ({DEST.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
