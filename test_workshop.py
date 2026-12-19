"""Plumbing tests: python3.13 test_workshop.py"""
import random

from grids import PRIMS, day_tasks, exam_tasks, make_task, run_program
from library import Library, extract_code, rename
from sandbox import Sandbox

FLIP = "def flip_rows(g):\n    \"\"\"Reverse row order.\"\"\"\n    return g[::-1]"
MIRROR = "def mirror(g):\n    return [r[::-1] for r in g]"


def test_tasks():
    rng = random.Random(0)
    for t in day_tasks(rng, 3, 30):
        for a, b in t["train"] + t["test"]:
            assert run_program([(n, tuple(p)) for n, p in t["prog"]], a) == b and a != b
    fams = [t["family"] for t in day_tasks(rng, 3, 30)]
    for t in exam_tasks(rng, 10, fams):
        assert t["family"] not in fams and len(t["family"]) >= 2
    assert len(PRIMS) == 14


def test_sandbox(box):
    g = [[1, 2], [3, 4]]
    assert box.run("def solve(g):\n    return g[::-1]", [g]) == [[[3, 4], [1, 2]]]
    assert box.run("import os\ndef solve(g):\n    return g", [g])[0].startswith("refused")
    assert box.run("def solve(g):\n    return open('x').read()", [g])[0].startswith("refused")
    assert box.run("def solve(g):\n    return 5", [g])[0].startswith("error")
    out = box.run("def solve(g):\n    while True:\n        pass", [g])
    assert out[0].startswith("error") and "timeout" in out[0]
    assert box.run("def solve(g):\n    return g", [g]) == [g]        # restarted after the timeout


def test_reflex_and_library(box):
    lib = Library(idle_days=2)
    t = make_task(random.Random(3), 1)
    while t["family"] != ["flip_ud"]:
        t = make_task(random.Random(random.random()), 1)
    log = lib.consolidate(box, 1, [dict(code=FLIP + "\n\ndef solve(g):\n    return flip_rows(g)", task_id="d1-00")],
                          [], namer=None)
    assert [k["name"] for k in log["kept"]] == ["flip_rows"]                    # the whole solve merges into it
    assert log["merged"] and box.arity["flip_rows"] == 1
    chain, _ = box.reflex(t["train"], depth=2)
    assert chain == ["flip_rows"]
    # same behaviour, different code -> merged; then chunking a pair used twice
    lib.consolidate(box, 2, [dict(code=MIRROR + "\n\ndef solve(g):\n    return mirror(g)", task_id="d2-00"),
                             dict(code="def flip2(g):\n    return list(reversed(g))\n\ndef solve(g):\n    return flip2(g)",
                                  task_id="d2-01")], [], namer=None)
    assert "mirror" in lib.tools and "flip2" not in lib.tools
    lib.mark_used(["mirror", "flip_rows"], 3)
    log = lib.consolidate(box, 3, [], [["flip_rows", "mirror"], ["flip_rows", "mirror"]], namer=None)
    assert log["chunked"] == ["flip_rows_then_mirror"]
    assert box.tools(["flip_rows_then_mirror"], [[[1, 2], [3, 4]]])["flip_rows_then_mirror"] == [[[4, 3], [2, 1]]]
    # prune: idle tools go, but not ones another tool calls
    log = lib.consolidate(box, 6, [], [], namer=None)
    assert "flip_rows_then_mirror" not in lib.tools
    lib.tools["keepme"] = dict(src="def keepme(g):\n    return mirror(g)", doc="", born=6, last_used=6, uses=1,
                               origin="t", fp=None)
    lib.tools["mirror"]["last_used"] = 0
    lib.consolidate(box, 7, [], [], namer=None)
    assert "mirror" in lib.tools


def test_text():
    assert extract_code("x\n```python\ndef solve(g):\n    return g\n```\n") .startswith("def solve")
    assert "def b(" in rename("def a(g):\n    return a(g)", {"a": "b"}) and "return b(g)" in rename("def a(g):\n    return a(g)", {"a": "b"})


if __name__ == "__main__":
    test_tasks()
    test_text()
    b = Sandbox(timeout=1.0)
    try:
        test_sandbox(b)
        test_reflex_and_library(b)
    finally:
        b.close()
    print("all tests pass")
