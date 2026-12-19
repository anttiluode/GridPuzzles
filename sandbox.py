"""Runs the creature's own code in a separate, timed worker process.

This is a guard, not a real security sandbox: generated code is screened for obvious escapes (dunders, files,
os/sys/subprocess), gets a small set of builtins and may import only numpy, math, itertools, collections,
functools and copy. A call that runs longer than the timeout kills the worker, which is then restarted.
"""
import multiprocessing as mp
import re

ALLOWED_IMPORTS = {"numpy", "math", "itertools", "collections", "functools", "copy"}
BANNED = re.compile(r"__|\bopen\s*\(|\beval\b|\bexec\b|\bcompile\b|\bglobals\b|\blocals\b|\bgetattr\b|\bsetattr\b|"
                    r"\bimport\s+(os|sys|subprocess|shutil|socket|pathlib|pickle|ctypes)|\bfrom\s+(os|sys|subprocess|"
                    r"shutil|socket|pathlib|pickle|ctypes)\b|np\.(load|save|fromfile|tofile|memmap|genfromtxt|loadtxt|savetxt)")


def screen(code):
    m = BANNED.search(code)
    return None if m is None else f"refused: uses {m.group(0)!r}"


# ------------------------------------------------------------------ worker side

def _safe_import(name, *args, **kw):
    if name.split(".")[0] not in ALLOWED_IMPORTS:
        raise ImportError(f"import of {name} not allowed")
    return __import__(name, *args, **kw)


def _builtins():
    import builtins as b
    names = ["abs", "all", "any", "bool", "dict", "enumerate", "filter", "float", "int", "isinstance", "len",
             "list", "map", "max", "min", "range", "reversed", "round", "set", "sorted", "str", "sum", "tuple",
             "zip", "frozenset", "divmod", "pow", "slice", "iter", "next", "print", "Exception", "ValueError",
             "IndexError", "KeyError", "TypeError", "ZeroDivisionError", "StopIteration", "AssertionError", "True",
             "False", "None"]
    d = {n: getattr(b, n) for n in names if hasattr(b, n)}
    d["__import__"] = _safe_import
    d["print"] = lambda *a, **k: None
    return d


def _norm(x):
    import numpy as np
    a = np.asarray(x)
    if a.ndim != 2 or a.size == 0 or a.shape[0] > 30 or a.shape[1] > 30:
        raise ValueError(f"not a grid (shape {a.shape})")
    a = a.astype(int)
    if a.min() < 0 or a.max() > 9:
        raise ValueError("values outside 0-9")
    return a.tolist()


def _worker(conn):
    import inspect
    import numpy as np
    lib = {}                 # name -> function
    base = {"__builtins__": _builtins(), "np": np, "numpy": np}

    def namespace():
        ns = dict(base)
        ns.update(lib)
        return ns

    def call(f, g):
        return _norm(f([row[:] for row in g]))

    while True:
        msg = conn.recv()
        op = msg[0]
        try:
            if op == "library":
                lib.clear()
                ns = dict(base)
                bad = {}
                for name, src in msg[1]:
                    try:
                        exec(src, ns)
                    except Exception as e:                  # noqa: BLE001
                        bad[name] = repr(e)
                for name, _ in msg[1]:
                    if name in ns and callable(ns[name]):
                        lib[name] = ns[name]
                # every tool shares one namespace, so tools can call each other
                for f in lib.values():
                    if hasattr(f, "__globals__"):
                        f.__globals__.update(lib)
                ar = {}
                for n, f in lib.items():
                    try:
                        ps = [p for p in inspect.signature(f).parameters.values() if p.default is p.empty]
                        ar[n] = len(ps)
                    except (TypeError, ValueError):
                        ar[n] = -1
                conn.send(("ok", dict(arity=ar, bad=bad)))
            elif op == "run":                                 # define code, call solve on each input
                code, inputs, fname = msg[1], msg[2], msg[3]
                ns = namespace()
                exec(code, ns)
                f = ns[fname]
                outs = []
                for g in inputs:
                    try:
                        outs.append(call(f, g))
                    except Exception as e:                  # noqa: BLE001
                        outs.append("error: " + repr(e)[:200])
                conn.send(("ok", outs))
            elif op == "tool":                                # run library tools on inputs
                names, inputs = msg[1], msg[2]
                res = {}
                for n in names:
                    row = []
                    for g in inputs:
                        try:
                            row.append(call(lib[n], g))
                        except Exception as e:              # noqa: BLE001
                            row.append("error: " + repr(e)[:80])
                    res[n] = row
                conn.send(("ok", res))
            elif op == "reflex":                              # chains of one-argument tools, depth 1..max
                pairs, names, depth = msg[1], msg[2], msg[3]
                ins = [p[0] for p in pairs]
                want = [p[1] for p in pairs]
                checks = 0
                frontier = [((), ins)]
                found = None
                for _ in range(depth):
                    nxt = []
                    for chain, cur in frontier:
                        for n in names:
                            checks += 1
                            try:
                                out = [call(lib[n], g) for g in cur]
                            except Exception:               # noqa: BLE001
                                continue
                            if out == want:
                                found = list(chain + (n,))
                                break
                            if out != cur:
                                nxt.append((chain + (n,), out))
                        if found:
                            break
                    if found:
                        break
                    frontier = nxt
                conn.send(("ok", dict(chain=found, checks=checks)))
            else:
                conn.send(("err", f"unknown op {op}"))
        except Exception as e:                              # noqa: BLE001
            conn.send(("err", repr(e)[:300]))


# ------------------------------------------------------------------ parent side

class Sandbox:
    def __init__(self, timeout=3.0):
        self.timeout = timeout
        self.ctx = mp.get_context("spawn")
        self.lib_msg = ("library", [])
        self.arity = {}
        self._start()

    def _start(self):
        self.parent, child = self.ctx.Pipe()
        self.proc = self.ctx.Process(target=_worker, args=(child,), daemon=True)
        self.proc.start()
        self._ask(self.lib_msg, restart=False)

    def _ask(self, msg, timeout=None, restart=True):
        self.parent.send(msg)
        if self.parent.poll(timeout or self.timeout * 10 if msg[0] in ("library", "reflex") else timeout or self.timeout):
            status, val = self.parent.recv()
            return status, val
        self.proc.kill()
        self.proc.join()
        if restart:
            self._start()
        return "err", "timeout"

    def set_library(self, tools):
        """tools: list of (name, source). Returns {name: arity} and sources that failed to define."""
        self.lib_msg = ("library", list(tools))
        st, val = self._ask(self.lib_msg)
        if st != "ok":
            raise RuntimeError(val)
        self.arity = val["arity"]
        return val

    def run(self, code, inputs, fname="solve"):
        why = screen(code)
        if why:
            return [why] * len(inputs)
        st, val = self._ask(("run", code, inputs, fname))
        return val if st == "ok" else ["error: " + str(val)] * len(inputs)

    def tools(self, names, inputs):
        st, val = self._ask(("tool", names, inputs), timeout=self.timeout * 10)
        return val if st == "ok" else {}

    def reflex(self, pairs, depth=2):
        names = [n for n, a in self.arity.items() if a == 1]
        if not names:
            return None, 0
        st, val = self._ask(("reflex", pairs, names, depth))
        if st != "ok":
            return None, 0
        return val["chain"], val["checks"]

    def close(self):
        try:
            self.proc.kill()
        except Exception:                                   # noqa: BLE001
            pass
