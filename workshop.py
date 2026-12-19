"""GridPuzzles: a frozen Qwen3-1.7B that builds its own tool library by solving grid puzzles.

Day:   each puzzle is shown as 3 example pairs. The creature first tries its reflex: chains of up to two of its own
       one-argument tools, checked on the examples, no Qwen at all. If that fails, Qwen writes code (k samples) that
       may call any tool in the library. The first sample that reproduces all examples is committed and judged on
       2 held-back inputs. Cost = tokens Qwen generated.
Night: tools are kept from solutions that were right on the held-back inputs, merged when they behave like a kept
       tool, chunked when the reflex used the same pair twice, pruned when idle (see library.py).
Twin:  the same Qwen on the same puzzles with the same samples, but it never keeps anything (no library, no reflex).
Exam:  after the last night, puzzles whose combination of steps never appeared during the days. Creature with its
       final library against the twin, plus which tools winning code references.

    python3.13 workshop.py            # Qwen3-1.7B, 6 days x 20 puzzles, exam of 30
    python3.13 workshop.py --mock     # plumbing check with a mock thinker, no model download
"""
import argparse
import json
import os
import random
import time

from grids import day_tasks, exam_tasks
from library import Library, extract_code
from sandbox import Sandbox


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def prompt_for(task, lib, arity):
    parts = []
    if lib is not None and lib.tools:
        parts.append("These functions already exist and you can call them directly (do not redefine them):\n"
                     + lib.listing(arity))
    for i, (a, b) in enumerate(task["train"], 1):
        parts.append(f"Example {i}\ng = {a!r}\nsolve(g) == {b!r}")
    parts.append("Infer one rule that works for all three examples and new grids of different sizes. "
                 "Write a Python function def solve(g): taking a list of lists of integers. "
                 "Return a rectangular list of rows of integers, never text or a flat list. "
                 "For NumPy arrays use return result.tolist(). You may "
                 "define helper functions with clear snake_case names and a one-line docstring; helpers that work "
                 "are kept for future puzzles. Do not use input(), files or __name__. Reply with one ```python "
                 "code block and nothing else.")
    return "\n\n".join(parts)


class Creature:
    def __init__(self, name, llm, keeps, k, max_new):
        self.name = name
        self.llm = llm
        self.lib = Library() if keeps else None
        self.box = Sandbox()
        self.k = k
        self.max_new = max_new

    def attempt(self, task, tid, day, seed):
        ins = [a for a, _ in task["train"]]
        want = [b for _, b in task["train"]]
        tins = [a for a, _ in task["test"]]
        twant = [b for _, b in task["test"]]
        rec = dict(id=tid, family=task["family"], prog=task["prog"], train=task["train"], test=task["test"])
        t0 = time.time()
        if self.lib is not None and self.lib.tools:
            chain, checks = self.box.reflex(task["train"], depth=2)
            rec["reflex_checks"] = checks
            if chain:
                code = "def solve(g):\n    return " + "(".join(reversed(chain)) + "(g" + ")" * len(chain) + "\n"
                out = self.box.run(code, tins)
                rec.update(route="reflex", chain=chain, code=code, tokens=0, right=out == twant,
                           uses=sorted(self.lib.used_by(code)), outputs=out, secs=round(time.time() - t0, 2))
                self.lib.mark_used(rec["uses"], day)
                return rec
        arity = self.box.arity
        samples = self.llm.generate(prompt_for(task, self.lib, arity), k=self.k, max_new=self.max_new, seed=seed,
                                    task=task)
        rec["tokens"] = sum(n for _, n in samples)
        rec["samples"] = []
        for text, n in samples:
            code = extract_code(text)
            out = self.box.run(code, ins) if "def solve" in code else ["no solve()"] * len(ins)
            ok = out == want
            rec["samples"].append(dict(code=code[:3000], fits=ok, first_error=next(
                (o for o in out if isinstance(o, str)), None)))
            if ok and "route" not in rec:
                tout = self.box.run(code, tins)
                uses = sorted(self.lib.used_by(code)) if self.lib is not None else []
                rec.update(route="qwen", code=code, right=tout == twant, uses=uses, outputs=tout)
                if self.lib is not None:
                    self.lib.mark_used(uses, day)
        if "route" not in rec:
            rec.update(route="failed", right=False, uses=[])
        rec["secs"] = round(time.time() - t0, 2)
        return rec

    def night(self, day, recs, namer):
        if self.lib is None:
            return None
        solved = [dict(code=r["code"], task_id=r["id"]) for r in recs if r["route"] == "qwen" and r["right"]]
        chains = [r["chain"] for r in recs if r["route"] == "reflex" and r["right"]]
        return self.lib.consolidate(self.box, day, solved, chains, namer=namer)


def reflexable(rec):
    """Generator stratum only. A learned tool can already combine steps or use colours."""
    return len(rec["prog"]) <= 2 and all(not p for _, p in rec["prog"])


def summary(recs):
    n = max(1, len(recs))
    hard = [r for r in recs if not reflexable(r)]
    return dict(hard_n=len(hard), hard_right=round(sum(r["right"] for r in hard) / max(1, len(hard)), 3),
                n=n, right=round(sum(r["right"] for r in recs) / n, 3),
                tokens=round(sum(r["tokens"] for r in recs) / n, 1),
                reflex=sum(r["route"] == "reflex" for r in recs),
                reflex_right=sum(r["route"] == "reflex" and r["right"] for r in recs),
                qwen_right=sum(r["route"] == "qwen" and r["right"] for r in recs),
                failed=sum(r["route"] == "failed" for r in recs),
                fit_but_wrong=sum(r["route"] != "failed" and not r["right"] for r in recs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=6)
    ap.add_argument("--per-day", type=int, default=20)
    ap.add_argument("--exam", type=int, default=30)
    ap.add_argument("--k", type=int, default=4, help="code samples per puzzle")
    ap.add_argument("--max-new", type=int, default=384)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--mock", action="store_true", help="plumbing check: mock thinker, no model")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()

    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = os.path.join(args.out, stamp + ("_mock" if args.mock else ""))
    os.makedirs(out, exist_ok=True)
    t_start = time.time()

    if args.mock:
        from llm import Mock
        llm = Mock()
    else:
        from llm import Qwen
        say(f"loading {args.model} ...")
        llm = Qwen(args.model)
    say("thinker:", llm.describe)

    creature = Creature("creature", llm, keeps=True, k=args.k, max_new=args.max_new)
    twin = Creature("twin", llm, keeps=False, k=args.k, max_new=args.max_new)
    rng = random.Random(args.seed)
    seen_families = []
    days = []
    for day in range(1, args.days + 1):
        tasks = day_tasks(rng, day, args.per_day)
        seen_families += [t["family"] for t in tasks]
        rc, rt = [], []
        for i, t in enumerate(tasks):
            tid = f"d{day}-{i:02d}"
            seed = args.seed * 100000 + day * 1000 + i
            a = creature.attempt(t, tid, day, seed)
            b = twin.attempt(t, tid, day, seed)
            rc.append(a)
            rt.append(b)
            say(f"day {day} {tid} {'+'.join(t['family']):28s} creature {a['route']:6s} {'right' if a['right'] else '-':5s}"
                f" {a['tokens']:5d} tok | twin {b['route']:6s} {'right' if b['right'] else '-':5s} {b['tokens']:5d} tok")
        sc, st = summary(rc), summary(rt)
        say(f"DAY {day}: creature right {sc['right']} ({sc['tokens']} tok/puzzle, reflex {sc['reflex']}) | "
            f"twin right {st['right']} ({st['tokens']} tok/puzzle) | library {len(creature.lib.tools)}")
        t0 = time.time()
        log = creature.night(day, rc, namer=llm.name)
        say(f"NIGHT {day}: kept {len(log['kept'])}, merged {len(log['merged'])}, chunked {len(log['chunked'])}, "
            f"pruned {len(log['pruned'])}, refused {len(log['refused'])} -> library {len(creature.lib.tools)} "
            f"({time.time() - t0:.0f}s)")
        days.append(dict(day=day, creature=rc, twin=rt, sum_creature=sc, sum_twin=st, night=log,
                         library=creature.lib.snapshot()))
        save(out, args, llm, days, None, t_start)

    say("EXAM: unfamiliar combinations")
    exam = exam_tasks(rng, args.exam, seen_families)
    ec, et = [], []
    for i, t in enumerate(exam):
        tid = f"exam-{i:02d}"
        seed = args.seed * 100000 + 99000 + i
        a = creature.attempt(t, tid, args.days + 1, seed)
        b = twin.attempt(t, tid, args.days + 1, seed)
        ec.append(a)
        et.append(b)
        say(f"exam {tid} {'+'.join(t['family']):28s} creature {a['route']:6s} {'right' if a['right'] else '-':5s} "
            f"{a['tokens']:5d} tok | twin {b['route']:6s} {'right' if b['right'] else '-':5s} {b['tokens']:5d} tok")
    deps = {}
    for r in ec:
        if r["right"]:
            for u in r["uses"]:
                deps.setdefault(u, []).append(r["id"])
    exam_res = dict(creature=ec, twin=et, sum_creature=summary(ec), sum_twin=summary(et), depends=deps)
    say(f"EXAM: creature right {exam_res['sum_creature']['right']} ({exam_res['sum_creature']['tokens']} tok) | "
        f"twin right {exam_res['sum_twin']['right']} ({exam_res['sum_twin']['tokens']} tok)")
    save(out, args, llm, days, exam_res, t_start)
    with open(os.path.join(out, "library.py"), "w", encoding="utf-8") as f:
        f.write("# The creature's tool library after the last night. Written by Qwen, kept by the night rules.\n"
                "import numpy as np\n\n")
        for n, t in creature.lib.tools.items():
            f.write(f"# uses {t['uses']}, born day {t['born']}, {t['origin']}\n{t['src']}\n\n")
    creature.box.close()
    twin.box.close()
    say(f"done in {(time.time() - t_start) / 60:.1f} min -> {out}")


def save(out, args, llm, days, exam, t_start):
    from report import write_report
    res = dict(settings=vars(args), thinker=llm.describe, minutes=round((time.time() - t_start) / 60, 1),
               days=days, exam=exam)
    with open(os.path.join(out, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f)
    write_report(res, out)


if __name__ == "__main__":
    main()
