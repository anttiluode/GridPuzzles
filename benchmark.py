"""Reproduce the CPU experiment with a fixed, known toolbox. No model or generated code."""
from argparse import Namespace
from navigator import MODES, Pixels, compare, fixed, search, judge


def main():
    rows = []
    exhaustive = []
    for seed in range(42, 47):
        args = Namespace(seed=seed, probes=24, budget=30, run=None)
        names, tasks, apply = fixed(seed, 60)
        rows.extend(compare(args, names, tasks, apply, Pixels())['rows'])
        for task in tasks:
            r = search(task['train'], names, apply, None, 'blind', len(names)**2 + len(names), seed)
            exhaustive.append((judge(r, task['test'], apply), r['checks']))
    print('full blind right / checks', sum(r for r, _ in exhaustive), sum(c for _, c in exhaustive))
    for mode in MODES:
        results = [r[mode] for r in rows]
        print(mode, 'right at 10/20/30:', *[sum(r['right'] and r['checks'] <= k for r in results)
                                              for k in (10, 20, 30)],
              'checks', sum(r['checks'] for r in results),
              'seconds', round(sum(r['seconds'] for r in results), 3),
              'false fits', sum(bool(r['chain']) and not r['right'] for r in results))
    for other in MODES[:-1]:
        print('navigator only /', other, 'only',
              sum(r['navigator']['right'] and not r[other]['right'] for r in rows),
              sum(r[other]['right'] and not r['navigator']['right'] for r in rows))


if __name__ == '__main__':
    main()
