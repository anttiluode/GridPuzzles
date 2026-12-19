# GridPuzzles

A frozen Qwen3-1.7B that builds its own tool library by solving grid puzzles, and a twin that keeps nothing.

The question: **can a small frozen model become measurably more capable through its own accumulated experience?**
Here "capable" means it solves puzzles it hasn't seen, with fewer expensive thoughts, because of tools it wrote
and kept itself. Nothing is trained, and no bigger model tells it what to keep.

It's the same idea as a person at a computer. A human doesn't rewire their neurons to get a skill. They write a
small program, check that it works, keep it, and later call it and build on it.

## Creature C · navigation experiment

Can we predict which tool to try next from how it changed other grids? Run this independently of workshop.py.
It leaves the day/night experiment and twin unchanged.

```
python3.13 navigator.py                  # fixed tools, pixel features, CPU, NumPy only
python3.13 navigator.py --qwen          # same puzzles, Qwen3-1.7B after block 8
python3.13 benchmark.py                  # reproduce the five-seed CPU table below
python3.13 test_navigator.py
```

Open the printed runs/..._nav/navigation.html locally. Choose a puzzle, switch among its three examples,
and play the actual attempts. Try puzzle 10 on the default pixel run. The first pair it checks is gravity
then clockwise rotation. The dial points toward the predicted move relative to the goal, and its radius
shows the fraction in the plane. The adjacent JSON keeps scores, paths, checks, seconds and model batch counts.

### Replay the RTX 3060 puzzles without executing saved code

```
python3.13 navigator.py --puzzles runs/20261219-063351/results.json --colours --budget 80
python3.13 navigator.py --colours --budget 80 --tasks 100 --seed 731
```

The first command reads the visible grid pairs from both days and the exam. Only judging uses the two
held-out pairs. The fixed toolbox includes the generator's primitives. With --colours, bind arguments
from nonzero colours in the visible inputs and outputs, then calibrate anew per puzzle. This deliberately
gives the search domain knowledge the original code-writing model lacked. No learned tools are loaded.
The second command uses fresh two-operation tasks including colour changes.

| Pixel experiment, 80 checks | Blind | Random | Cosine | Shuffled directions | Navigator |
|---|---:|---:|---:|---:|---:|
| Original puzzles (15) | 5 | 6 | 15 | 8 | 15 |
| Fresh puzzles (100) | 33 | 24 | 91 | 16 | 90 |

The original set motivated the colour extension, so treat it as development data. On exam-02 the navigator
found a vertical flip and border in place of horizontal flip, border and half-turn. Both transformations
agree because a uniform border survives rotation. On the fresh set the plane lost one puzzle to cosine.
Add --qwen to either command for the neural comparison. The pixel baseline is the one to beat.

### First measurement · fixed toolbox, no model

Five seeds (42–46), 60 puzzles each, 24 independent calibration grids per seed. The generator composes
two different operations from the same ten unparameterized tools available to every search. Some pairs
simplify. All methods solve 62 at ten checks. Each check executes one candidate extension across the three
examples, reusing prefixes. The first exact match commits, then both unseen grids must pass.

| Order | Solved by 20 | Solved by 30 | Total checks at budget 30 |
|---|---:|---:|---:|
| Blind, library order | 125 | 152 | 6,005 |
| Random library order per puzzle | 114 | 143 | 6,289 |
| Cosine only | 259 | 271 | 3,220 |
| Shuffled tool directions | 108 | 135 | 6,177 |
| Navigator | 259 | 271 | 3,220 |

Allowing all 110 checks gives blind search **283/300** in 10,059 checks. All five budgeted methods
committed 17 false fits. The direction estimates help prioritize limited checks. Adding the plane penalty
gave two unique wins and two losses against cosine. No net gain. Even with fewer checks, CPU navigation
took about 0.74 s of search versus 0.15 s for budgeted blind on this host. Calibration, loading and
judging are separate. Fixed tools run in process. Worker overhead makes saved-run timing different.

### What the navigator sees

Each tool acts on probes, never on a hidden test target. For each visible grid we predict its displacement
with a weighted mean of observed changes, using softmax of 5 times centered cosine similarity to probe
inputs. Stack the three displacements. Compare against the stacked direction from current grids to goals.
Pixel mode encodes 6×6 relative colour samples and log dimensions. Qwen mode reads the shared final marker
of a spaced grid from hidden_states[block+1], with no generated words. The Qwen path awaits a weights run.

The [LooseQualia3 plane](https://github.com/anttiluode/LooseQualia3/blob/main/space.py) is adapted here.
After a step the plane spans the actual incoming displacement and remaining goal. At the start we use the
best aligned prediction as the second axis. The goal stays straight ahead, with no persistent ring.
Score = cosine − 0.25 × (1 − projected fraction). Each prefix gets its own plane. We rank all single
moves before any pairs. A second move can come from any valid first move. This is bounded reordering,
not free exploration. With at least 30 tools use a larger --budget to reach the second step, e.g. 80.

### Replaying Qwen's own workshop

Only run saved code you inspected in an isolated environment. The worker is a guard, not a security
boundary. Use a completed real workshop run with an exam and at least one unary tool. Mock runs are refused.

```
python3.13 navigator.py --run latest --trust-code --budget 80
python3.13 navigator.py --run latest --trust-code --budget 80 --qwen
```

You can replace latest with the path to a particular results.json. Both commands use the same final
library and exam, without generating solutions or changing the library. Compare the pixel and Qwen
reports on the same puzzles. The blind arm follows the workshop reflex order up to the budget. The
navigator has no Qwen code-writing fallback. Search assumes deterministic tools without side effects.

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
  creature uses its final library and the twin starts with nothing. The report lists which tools the winning code references.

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
3. **Ablation would establish dependence.** The current report tracks references. Removing tools and solving
   again would test whether the same wins are possible without them.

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

## Workshop results

[RTX 3060 smoke test](runs/20261219-063351/report.txt), 8.2 minutes. Qwen3-1.7B and its twin
each achieved 0/10 during the days and 0/5 on the exam. No tools survived. Of the creature's 60
samples, 50 logged errors including 33 scalar-shaped returns. Several generated programs formatted
the grid as a string. The revised prompt shows Python nested lists and explicitly requests a nested
integer result. Its effect on real Qwen is untested. Repeat with the original seed and sizes:

```
python3.13 workshop.py --days 2 --per-day 5 --exam 5 --seed 0
```
