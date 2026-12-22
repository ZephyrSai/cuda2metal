"""Tokens with offsets, and a text editor that applies many small edits to one file."""
import bisect
import re
from collections import Counter

_TOKEN = re.compile(r'''
    (?P<comment>//[^\n]*|/\*.*?\*/)
  | (?P<raw>R"(?P<d>[^(\s]*)\(.*?\)(?P=d)")
  | (?P<string>(?:L|u8|u|U)?"(?:\\.|[^"\\\n])*")
  | (?P<char>(?:L|u8|u|U)?'(?:\\.|[^'\\\n])+')
  | (?P<number>\.?\d(?:[eEpP][+-]|[\w.]|'(?=\w))*)
  | (?P<ident>[A-Za-z_]\w*)
  | (?P<punct><<<|>>>|->|\+\+|--|&&|\|\||::|[^\s\w])
''', re.X | re.S)


class Token:
    __slots__ = ("kind", "text", "start", "end")

    def __init__(self, kind, text, start):
        self.kind, self.text, self.start, self.end = kind, text, start, start + len(text)

    def __repr__(self):
        return "%s:%r" % (self.kind, self.text)


def lex(text):
    out = []
    for m in _TOKEN.finditer(text):
        kind = m.lastgroup if m.lastgroup != "d" else "raw"
        out.append(Token(kind, m.group(), m.start()))
    return out


class Source:
    """One file. Offsets are byte offsets in clang; files are decoded as latin-1 so characters and bytes agree."""

    def __init__(self, path, text=None):
        self.path = path
        if text is None:
            with open(path, "rb") as f:
                text = f.read().decode("latin-1")
        self.text = text
        self._tokens = self._starts = self._cond = None

    @property
    def tokens(self):
        if self._tokens is None:
            self._tokens = [t for t in lex(self.text)]
            self._starts = [t.start for t in self._tokens]
        return self._tokens

    def index_at(self, offset):
        self.tokens
        return bisect.bisect_left(self._starts, offset)

    def between(self, start, end):
        """tokens fully inside [start, end), without comments"""
        toks = self.tokens
        i = self.index_at(start)
        out = []
        while i < len(toks) and toks[i].end <= end:
            if toks[i].kind != "comment":
                out.append(toks[i])
            i += 1
        return out

    def next(self, offset, text=None):
        """first non-comment token at or after offset (optionally the first one spelled `text`)"""
        toks = self.tokens
        i = self.index_at(offset)
        while i < len(toks):
            if toks[i].kind != "comment" and (text is None or toks[i].text == text):
                return toks[i]
            i += 1
        return None

    def match(self, offset):
        """offset just past the bracket that closes the one opening at `offset`"""
        toks = self.tokens
        i = self.index_at(offset)
        pairs = {"(": ")", "[": "]", "{": "}"}
        opener, closer, depth = toks[i].text, pairs[toks[i].text], 0
        while i < len(toks):
            if toks[i].text == opener:
                depth += 1
            elif toks[i].text == closer:
                depth -= 1
                if not depth:
                    return toks[i].end
            i += 1
        return len(self.text)

    def arguments(self, offset):
        """the texts between the commas of the brackets that open at `offset`"""
        end = self.match(offset) - 1
        out, depth, at = [], 0, offset + 1
        for t in self.between(offset + 1, end):
            depth += (t.text in "([{") - (t.text in ")]}")
            if t.text == "," and not depth:
                out.append(self.text[at:t.start])
                at = t.end
        return out + [self.text[at:end]]

    @property
    def conditionals(self):
        """#if, #else, #endif lines"""
        if self._cond is None:
            self._cond = [(m.start(), m.end()) for m in re.finditer(r"^[ \t]*#[ \t]*(?:if|ifdef|ifndef|else|elif|endif)\b(?:[^\n\\]|\\.|\\\n)*\n?", self.text, re.M)]
        return self._cond

    def line(self, offset):
        return self.text.count("\n", 0, offset) + 1


class Macro:
    """a #define as text"""

    def __init__(self, text):
        text = text.replace("\\\n", "\n")
        m = re.match(r"\s*#\s*define\s+(\w+)(\(([^)]*)\))?", text)
        self.name = m.group(1)
        self.params = [p.strip() for p in m.group(3).split(",")] if m.group(2) and m.group(3).strip() else [] if m.group(2) else None
        self.body = re.sub(r"//[^\n]*", "", text[m.end():]).strip()

    def expand(self, args):
        if self.params is None:
            return self.body
        named = dict(zip(self.params, args))
        if self.params and self.params[-1] == "...":
            named["__VA_ARGS__"] = ", ".join(args[len(self.params) - 1:])
        out, pos = [], 0
        toks = lex(self.body)
        for i, t in enumerate(toks):
            glue = self.body[pos:t.start]
            if t.text == "#" and i + 1 < len(toks) and toks[i + 1].text in named and (i + 2 > len(toks) or toks[i + 1].text != "#") and not (i and toks[i - 1].text == "#"):
                out += [glue, '"%s"' % named[toks[i + 1].text].strip().replace('"', '\\"')]
                pos = toks[i + 1].end
                continue
            if t.start < pos:
                continue
            out += [glue, named[t.text].strip() if t.kind == "ident" and t.text in named else t.text]
            pos = t.end
        return re.sub(r"\s*##\s*", "", "".join(out))


def expand_macros(text, macros, names, depth=0):
    """replace uses of the macros in `names`, leaving every other macro as it is"""
    toks = [t for t in lex(text) if t.kind != "comment"]
    out, pos, i = [], 0, 0
    while i < len(toks):
        t = toks[i]
        m = macros.get(t.text) if t.kind == "ident" and t.text in names else None
        end, args = t.end, []
        if m is not None and m.params is not None:
            if i + 1 < len(toks) and toks[i + 1].text == "(":
                d, j, start = 0, i + 1, toks[i + 1].end
                while j < len(toks):
                    x = toks[j].text
                    d += (x in ("(", "[", "{")) - (x in (")", "]", "}"))
                    if d == 0 or (d == 1 and x == ","):
                        args.append(text[start:toks[j].start])
                        start = toks[j].end
                        if d == 0:
                            break
                    j += 1
                end, i = toks[min(j, len(toks) - 1)].end, j
            else:
                m = None
        if m is not None:
            args = [expand_macros(a, macros, names, depth + 1) for a in args]
            body = m.expand(args)
            if depth < 12:
                body = expand_macros(body, macros, names - {m.name}, depth + 1)
            out += [text[pos:t.start], body]
            pos = end
        i += 1
    out.append(text[pos:])
    return "".join(out)


class Edits:
    """replacements of [start, end); insertions are empty ranges and keep the order they were added in"""

    def __init__(self):
        self.items = []

    def replace(self, start, end, text):
        self.items.append((start, end, len(self.items), text))

    def insert(self, at, text, first=False):
        self.items.append((at, at, -len(self.items) - 1 if first else len(self.items), text))

    def merged(self, other):
        """both sets; an edit that is already there is not repeated (two instantiations of one template agree on most)"""
        e = Edits()
        e.items = list(self.items)
        have = Counter((s, t, x) for s, t, _, x in self.items)
        for s, t, n, x in other.items:
            if have[(s, t, x)]:
                have[(s, t, x)] -= 1
                continue
            e.items.append((s, t, n - 10000 if n < 0 else len(e.items), x))
        return e

    def key(self):
        return tuple(sorted((s, e, t) for s, e, _, t in self.items))

    def apply(self, text, start, end):
        out, pos = [], start
        last = None
        # at one offset: insertions first, then the replacement that begins there
        for s, e, _, t in sorted(self.items, key=lambda i: (i[0], i[1] > i[0], i[2])):
            if s < start or e > end or s < pos:
                continue
            if (s, e, t) == last and e > s:
                continue
            out.append(text[pos:s])
            out.append(t)
            pos = e
            last = (s, e, t)
        out.append(text[pos:end])
        return "".join(out)
