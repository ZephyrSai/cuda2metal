"""Structs that hold pointers.

Metal puts the memory space in the pointer's type, so one struct cannot point to device memory here and to threadgroup
memory there. Most programs never do that, and their structs are printed as they were. When a struct is used both ways,
each value of that type gets a Shape: the memory each of its pointers refers to. Values that are assigned to each other
must have the same one. Later the struct is printed once for each combination, the way functions are."""


class Key(tuple):
    """a Shape that no longer changes, for comparing; `decl` is the struct"""
    decl = None


class Shape:
    def __init__(self, decl, fields=None, wide=False):
        self.decl = decl
        self.fields = {} if fields is None else fields      # where the field is declared -> its spaces, then the Shape of the struct it leads to
        self.wide = wide                                    # belongs to a file-scope or shared variable: every function sees changes
        self.loose = False                                  # a copy nobody else looks at

    def key(self, settled, path=()):
        if any(self is p for p in path):
            return "itself"                                 # struct Node { Node* next; }
        k = Key(tuple(x.key(settled, path + (self,)) if isinstance(x, Shape) else x or ("device" if settled else None) for x in lv) for lv in self.fields.values())
        k.decl = self.decl
        return k

    def fill(self, key, path=()):
        for lv, given in zip(self.fields.values(), key):
            for i, x in enumerate(given):
                if isinstance(lv[i], Shape):
                    if x != "itself" and not any(lv[i] is p for p in path):
                        lv[i].fill(x, path + (self,))
                elif x:
                    lv[i] = x
        return self

    def everywhere(self, space, path=()):
        for lv in self.fields.values():
            for i, x in enumerate(lv):
                if not isinstance(x, Shape):
                    lv[i] = space
                elif x is not self and not any(x is p for p in path):
                    x.everywhere(space, path + (self,))
        return self

    def nested(self, path=()):
        """this one and those inside it"""
        yield self
        for lv in self.fields.values():
            if lv and isinstance(lv[-1], Shape) and lv[-1] is not self and not any(lv[-1] is p for p in path):
                yield from lv[-1].nested(path + (self,))


def shape_in(levels):
    return levels[-1] if levels and isinstance(levels[-1], Shape) else None


def key_in(levels):
    return levels[-1] if levels and isinstance(levels[-1], Key) else None


def spaces_in(levels):
    """without the struct at the end"""
    return [x for x in levels if x is None or isinstance(x, str)]


def leaves(key):
    for lv in key:
        for x in lv:
            if isinstance(x, Key):
                yield from leaves(x)
            elif x != "itself":
                yield x or "device"


def suffix(key):
    """what to add to the struct's name; nothing if it points to device memory only"""
    s = list(leaves(key))
    if set(s) <= {"device"}:
        return ""
    if len(set(s)) == 1:
        return "_" + s[0]
    return "_" + ("_".join(s) if len(s) <= 3 else "".join({"device": "d", "threadgroup": "g", "thread": "t", "constant": "c"}[x] for x in s))
