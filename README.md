# GridPuzzles

A frozen Qwen3-1.7B that builds its own tool library by solving grid puzzles, and a twin that keeps nothing.

The question: **can a small frozen model become measurably more capable through its own accumulated experience?**
Here "capable" means it solves puzzles it hasn't seen, with fewer expensive thoughts, because of tools it wrote
and kept itself. Nothing is trained, and no bigger model tells it what to keep.

It's the same idea as a person at a computer. A human doesn't rewire their neurons to get a skill. They write a
small program, check that it works, keep it, and later call it and build on it.

## How it lives

- **World:** small colour grids. Each puzzle is a hidden chain of 1–3 steps (flip, rotate, transpose, gravity,
  crop, scale, tile, mirror, recolour, swap colours, keep one colour, draw a border), shown as 3 example pairs.
  Two more inputs are held back. The checker is exact.
- **Day:** for each puzzle, the creature tries two routes in order.
  1. **Reflex (cheap):** chains of up to two of its own one-argument tools, checked on the examples. No Qwen.
  2. **Thinking (expensive):** Qwen writes `solve(g)` as Python, 4 samples, and may call any tool in the library.
     The first sample that reproduces every example is committed.

  Either way, the answer is judged on the held-back inputs. Cost is the number of tokens Qwen generated.
- **Night** (`library.py`):
  - **Keep:** helpers and whole solutions from answers that were right on the held-back inputs. The creature names
    its own whole solutions.
  - **Merge:** a tool that behaves exactly like one already kept, on 12 fixed probe grids, is not added again.
  - **Chunk:** a two-tool chain the reflex used twice in one day becomes one new tool.
  - **Prune:** a tool unused for 3 days is dropped, unless another tool calls it. The library holds at most 40.
- **Twin:** the same Qwen, the same puzzles and the same sampling seeds, but it never keeps anything.
- **Exam:** after the last night, 30 puzzles whose combination of steps never appeared during the days. The
  creature uses its final library and the twin starts with nothing. The report lists which tools each exam win
  depended on.

## Run

```
python3.13 -m pip install -r requirements.txt
python3.13 workshop.py            # 6 days x 20 puzzles + exam of 30; roughly 1.5-2 h on a 3060 (estimate)
python3.13 workshop.py --mock     # plumbing check, no model: a mock thinker that knows the answers
python3.13 test_workshop.py       # tests
```

The first line printed names the device. Each run writes to `runs/<time>/`:
- `workshop.html`: one page to open in a browser, with charts, every puzzle (click a card for the code and the
  hidden program), the night logs, and the final library
- `report.txt`
- `results.json`: everything, including every sample's code
- `library.py`: the creature's tool library after the last night, as code you can read

## What would count as it working

1. **Tokens per puzzle fall for the creature and not for the twin**, and more puzzles are solved by reflex over the
   days.
2. **The creature beats the twin on the exam**, which is made of combinations it never practised.
3. **Exam wins depend on tools from earlier days.** If a win relies on a kept tool, then removing that tool removes
   the ability.

If tokens fall but exam accuracy stays the same, the library makes the creature cheaper but not smarter. That
is still worth knowing.

## Honest limits, before any result

- **The generated code runs on your machine.** It runs in a separate worker process with a timeout, a small set of
  builtins and a short allowed-import list, and code that uses dunders, files, os, sys or subprocess is refused. That
  is a guard, not a real sandbox.
- **The world's steps are simple.** Qwen already knows what "rotate" means. The experiment tests whether it keeps
  and reuses what it writes, not whether it discovers new physics.
- **Whole solutions to colour-specific puzzles rarely transfer.** "Recolour 3 to 7" is too specific to reuse, so
  those tools should be pruned. The reusable ones should be the helpers.
- **The reflex commits as soon as a chain fits the examples.** It can fit the examples and still be wrong on the
  held-back inputs. The report counts this as "fit-but-wrong".
- **The exam has no random-library control yet.** If the creature wins, the next control is a library of the same
  size taken from another run's puzzles.

## Results

No Qwen run yet. So far it has only run with the mock thinker, which checks the plumbing and says nothing about
Qwen: solutions run, tools are kept, merged and pruned, the reflex starts solving puzzles from day 2, and the page
renders. The Qwen code path could not be exercised here either, because model downloads are blocked in my
workspace.
