"""The creature's tool library: functions it wrote itself, kept only if they earned it.

Night rules (all checkable in the report):
- Keep: a helper or a whole solve() from a solution that was right on the held-back test inputs
  (generalise before retaining).
- Merge: a tool that behaves exactly like one already kept (same outputs on fixed probe grids) is not added.
- Chunk: a two-tool chain that the reflex found at least twice today becomes one new tool.
- Prune: a tool unused for 3 days is dropped, unless another kept tool calls it; size is capped.
"""
import ast
import re

from grids import probe_grids


def names_used(src):
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return set()
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}


def top_functions(src):
    """[(name, source, docstring)] for each top-level def."""
    tree = ast.parse(src)
    out = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            out.append((node.name, ast.unparse(node), ast.get_docstring(node) or ""))
    return out


def extract_code(text):
    m = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    if m:
        return max(m, key=len)
    m = re.search(r"(def solve\(.*)", text, re.S)          # unterminated block
    return m.group(1) if m else ""


class _Rename(ast.NodeTransformer):
    def __init__(self, mapping):
        self.m = mapping

    def visit_Name(self, node):
        if node.id in self.m:
            node.id = self.m[node.id]
        return node

    def visit_FunctionDef(self, node):
        if node.name in self.m:
            node.name = self.m[node.name]
        self.generic_visit(node)
        return node


def _body(src):
    return "\n".join(ast.dump(n) for n in ast.parse(src).body[0].body)


def rename(src, mapping):
    return ast.unparse(_Rename(mapping).visit(ast.parse(src)))


class Library:
    def __init__(self, cap=40, idle_days=3):
        self.tools = {}          # name -> dict(src, doc, born, last_used, uses, origin, fp)
        self.cap = cap
        self.idle_days = idle_days
        self.probes = probe_grids()

    # -------------------------------------------------- views
    def sources(self):
        return [(n, t["src"]) for n, t in self.tools.items()]

    def listing(self, arity, limit=30):
        rows = sorted(self.tools.items(), key=lambda kv: -kv[1]["uses"])[:limit]
        out = []
        for n, t in rows:
            try:
                args = ast.parse(t["src"]).body[0].args.args
                sig = ", ".join(a.arg for a in args)
            except Exception:                                   # noqa: BLE001
                sig = "g"
            doc = t["doc"].strip().split("\n")[0][:90] or "(no description)"
            out.append(f"- {n}({sig}): {doc}")
        return "\n".join(out)

    def snapshot(self):
        return [dict(name=n, **{k: v for k, v in t.items() if k != "fp"}) for n, t in self.tools.items()]

    def mark_used(self, names, day):
        for n in names:
            if n in self.tools:
                self.tools[n]["uses"] += 1
                self.tools[n]["last_used"] = day

    def used_by(self, src):
        """Library tools a piece of code depends on, following calls between tools."""
        todo = list(names_used(src) & set(self.tools))
        seen = set()
        while todo:
            n = todo.pop()
            if n in seen:
                continue
            seen.add(n)
            todo += list(names_used(self.tools[n]["src"]) & set(self.tools) - seen)
        return seen

    # -------------------------------------------------- night
    def _fingerprint(self, sandbox, name):
        res = sandbox.tools([name], self.probes).get(name)
        return None if res is None else str(res)

    def consolidate(self, sandbox, day, solved, reflex_chains, namer=None):
        """solved: list of dict(code, task_id) right on test. reflex_chains: list of chains found today.
        Returns a log of what happened, for the report."""
        log = dict(kept=[], merged=[], refused=[], chunked=[], pruned=[])
        fps = {t["fp"]: n for n, t in self.tools.items() if t.get("fp")}

        def add(name, src, doc, origin):
            base, k = name, 2
            while name in self.tools:
                name = f"{base}_{k}"
                k += 1
            if name != base:
                src = rename(src, {base: name})
            trial = self.sources() + [(name, src)]
            info = sandbox.set_library(trial)
            if name in info["bad"] or name not in info["arity"]:
                log["refused"].append(dict(name=name, why=info["bad"].get(name, "not defined")))
                sandbox.set_library(self.sources())
                return None
            fp = None
            if info["arity"][name] == 1:
                fp = self._fingerprint(sandbox, name)
                if fp is None or fp.count("error") > len(self.probes) // 4 or fp in fps:
                    why = "same behaviour as a kept tool" if fp in fps else "errors on more than a quarter of the probe grids"
                    (log["merged"] if fp in fps else log["refused"]).append(dict(name=name, why=why))
                    sandbox.set_library(self.sources())
                    return fps.get(fp)          # a merged helper is replaced by the tool that does the same
                fps[fp] = name
            else:
                same = [n for n, t in self.tools.items() if _body(t["src"]) == _body(src)]
                if same:
                    log["merged"].append(dict(name=name, why=f"same code as {same[0]}"))
                    sandbox.set_library(self.sources())
                    return same[0]
            self.tools[name] = dict(src=src, doc=doc, born=day, last_used=day, uses=0, origin=origin, fp=fp)
            log["kept"].append(dict(name=name, origin=origin, doc=doc, src=src))
            return name

        for s in solved:
            try:
                funcs = top_functions(s["code"])
            except SyntaxError:
                continue
            mapping = {}
            for name, src, doc in funcs:                       # helpers first
                if name == "solve":
                    continue
                src = rename(src, mapping) if mapping else src
                kept = add(name, src, doc, f"helper from task {s['task_id']}")
                if kept and kept != name:
                    mapping[name] = kept
            for name, src, doc in funcs:                       # then the whole solve, named by the creature
                if name != "solve":
                    continue
                src = rename(src, mapping) if mapping else src
                new, doc2 = ("solved_" + s["task_id"].replace("-", "_"), doc)
                if namer is not None:
                    new, doc2 = namer(src, fallback=new)
                add(new, rename(src, {"solve": new}), doc2 or doc, f"whole solution of task {s['task_id']}")

        counts = {}
        for ch in reflex_chains:
            if ch and len(ch) == 2:
                counts[tuple(ch)] = counts.get(tuple(ch), 0) + 1
        for (a, b), n in counts.items():
            if n >= 2:
                name = f"{a}_then_{b}"
                before = set(self.tools)
                kept = add(name, f"def {name}(g):\n    return {b}({a}(g))",
                           f"{a}, then {b} (chunked: the reflex used this pair {n} times on day {day})", "chunk")
                if kept and kept not in before:
                    log["chunked"].append(kept)

        # prune
        needed = set()
        for n, t in self.tools.items():
            needed |= names_used(t["src"]) & set(self.tools) - {n}
        for n in list(self.tools):
            t = self.tools[n]
            if n not in needed and day - t["last_used"] >= self.idle_days:
                del self.tools[n]
                log["pruned"].append(dict(name=n, why=f"unused since day {t['last_used']}"))
        while len(self.tools) > self.cap:
            n = min((n for n in self.tools if n not in needed), key=lambda n: (self.tools[n]["uses"], self.tools[n]["last_used"]))
            del self.tools[n]
            log["pruned"].append(dict(name=n, why="library full"))
        sandbox.set_library(self.sources())
        return log
