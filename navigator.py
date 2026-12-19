"""Compare search orders on one frozen library. Only the judge sees the test pairs."""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from grids import PRIMS, make_task, random_grid, run_program
from sandbox import Sandbox, screen


def unit(x):
    return x / max(float(np.linalg.norm(x)), 1e-8)


class Pixels:
    """A CPU control. Compare occupancy and colour at relative positions."""
    def encode(self, grids):
        rows = []
        for grid in grids:
            a = np.asarray(grid)
            h, w = a.shape
            y, x = (np.arange(6) + .5) / 6, (np.arange(6) + .5) / 6
            sample = a[np.ix_((y*h).astype(int), (x*w).astype(int))]
            rows.append(np.r_[np.eye(10)[sample].ravel(), 4*np.log([h, w])])
        return np.asarray(rows, dtype=np.float32)


class Residual:
    """Read Qwen after a zero-based block, on the same final marker in every row."""
    def __init__(self, model, block):
        from llm import Qwen
        self.lm = Qwen(model)
        print(self.lm.describe, flush=True)
        if self.lm.tok.pad_token_id is None:
            self.lm.tok.pad_token = self.lm.tok.eos_token
        self.block = block
        self.cache = {}
        self.batches = 0
        if not 0 <= block < self.lm.model.config.num_hidden_layers - 1:
            raise ValueError('Choose a block before the final normalization')

    def encode(self, grids):
        texts = ['Grid\n' + '\n'.join(' '.join(map(str, r)) for r in g) + '\nEnd' for g in grids]
        missing = list(dict.fromkeys(t for t in texts if t not in self.cache))
        if missing:
            self.cache.update(zip(missing, self._batch(missing)))
        return np.stack([self.cache[t] for t in texts])

    def _batch(self, texts):
        lm = self.lm
        rows = []
        with lm.torch.inference_mode():
            for i in range(0, len(texts), 4):
                self.batches += 1
                batch = lm.tok(texts[i:i+4], padding=True, return_tensors='pt').to(lm.device)
                # Works with left or right padding. Avoid vocab logits.
                idx = batch.attention_mask.size(1) - 1 - batch.attention_mask.flip(1).long().argmax(1)
                states = lm.model.model(**batch, use_cache=False, output_hidden_states=True).hidden_states
                rows.append(states[self.block+1][lm.torch.arange(len(idx), device=lm.device), idx].float().cpu().numpy())
                del states
        return np.concatenate(rows)


class Atlas:
    """Estimate a tool's local displacement from its effects on independent probes."""
    def __init__(self, encoder, names, apply, seed, count):
        self.encoder = encoder
        rng = random.Random(seed)
        probes = [random_grid(rng, rng.sample(range(1, 10), 3)) for _ in range(count)]
        self.base = encoder.encode(probes)
        self.origin = self.base.mean(0)
        self.keys = self.normalize(self.base - self.origin)
        self.effects = {}
        self.valid = {}
        for name in names:
            outputs = apply(name, probes)
            valid = np.array([isinstance(g, list) for g in outputs])
            self.valid[name] = valid
            delta = np.zeros_like(self.base)
            if valid.any():
                delta[valid] = encoder.encode([g for g in outputs if isinstance(g, list)]) - self.base[valid]
            self.effects[name] = delta

    @staticmethod
    def normalize(x):
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)

    def predict(self, current):
        sim = self.normalize(current - self.origin) @ self.keys.T
        weights = np.exp(5 * sim)
        predictions = {}
        for name, effect in self.effects.items():
            w = weights * self.valid[name]
            w /= np.maximum(w.sum(1, keepdims=True), 1e-8)
            predictions[name] = unit((w @ effect).ravel())
        return predictions


def bearings(goal, incoming, predictions):
    """LooseQualia3 recut, in coordinates rotated so the goal is straight ahead."""
    forward = unit(goal.ravel())
    if incoming is None:
        incoming = max(predictions.values(), key=lambda d: d @ forward)
    u = unit(incoming.ravel())
    side = unit(u - (u @ forward) * forward)
    if abs(side @ forward) > 1e-3:  # collinear within float32 precision
        side = np.zeros_like(forward)
    out = {}
    for name, d in predictions.items():
        a, b = float(d @ forward), float(d @ side)
        plane = min(1., float(np.hypot(a, b)))
        out[name] = dict(cosine=a, plane=plane, degrees=float(np.degrees(np.arctan2(b, a))),
                         score=a - .25*(1-plane))
    return out


def search(train, names, apply, atlas, mode, budget, seed):
    """Same breadth-first frontier for every method, with different within-depth order."""
    current, target = map(list, zip(*train))
    paths = [((), current)]
    checks, trace = 0, []
    rng = random.Random(seed)
    mapping = dict(zip(names, names))
    if mode == 'random':
        names = names.copy()
        rng.shuffle(names)
    if mode == 'shuffled':
        shifted = list(names)
        rng.shuffle(shifted)
        mapping = dict(zip(names, shifted))
    ranked = mode not in ('blind', 'random')
    if ranked:
        start, end = np.split(atlas.encoder.encode(current + target), 2)
    for depth in (1, 2):
        choices = []
        if ranked:
            positions = ([start] if depth == 1 else
                         np.split(atlas.encoder.encode([g for _, gs in paths for g in gs]), len(paths)))
        for i, (prefix, grids) in enumerate(paths):
            if ranked:
                pos = positions[i]
                pred = atlas.predict(pos)
                metrics = bearings(end-pos, None if depth == 1 else pos-start,
                                   {n: pred[mapping[n]] for n in names})
            for name in names:
                info = metrics[name] if ranked else {}
                key = 'cosine' if mode == 'cosine' else 'score'
                choices.append((info.get(key, 0), prefix + (name,), grids, info))
        paths = []
        for _, chain, grids, info in sorted(choices, key=lambda x: -x[0]):
            if checks >= budget:
                break
            outputs = apply(chain[-1], grids)
            checks += 1
            ok = outputs == target
            valid = all(isinstance(g, list) for g in outputs)
            if mode == 'navigator':
                trace.append(dict(chain=chain, **info, fit=ok, grids=outputs if valid else None))
            if ok:
                return dict(chain=chain, checks=checks, trace=trace)
            if valid and outputs != grids and depth == 1:
                paths.append((chain, outputs))
        if not paths or checks >= budget:
            break
    return dict(chain=(), checks=checks, trace=trace)


def judge(result, test, apply):
    if not result['chain']:
        return False
    grids, target = map(list, zip(*test))
    for name in result['chain']:
        grids = apply(name, grids)
        if any(isinstance(g, str) for g in grids):
            return False
    return grids == target


def fixed(seed, count, colours=False):
    names = [name for name, (arity, _) in PRIMS.items() if not arity]
    rng = random.Random(seed)
    tasks = [make_task(rng, 2, lambda f: colours or set(f) <= set(names)) for _ in range(count)]

    def apply(name, grids):
        return [run_program([(name, ())], g) for g in grids]
    return names, tasks, apply


def bind_colours(train):
    # Enumerate arguments from visible palettes only. Never inspect a hidden program.
    before, after = ({c for pair in train for row in pair[i] for c in row if c} for i in (0, 1))
    steps = {}
    for name, (arity, _) in PRIMS.items():
        if not arity:
            params = [()]
        elif arity == 1:
            params = [(x,) for x in sorted(after if name == 'border' else before)]
        else:
            params = [(x, y) for x in sorted(before) for y in sorted(after if name == 'recolor' else before)
                      if x != y and (name != 'swap' or x < y)]
        for p in params:
            steps[name + (str(p) if p else '')] = (name, p)

    def apply(name, grids):
        return [run_program([steps[name]], g) for g in grids]
    return list(steps), apply


def replay(path, box):
    data = json.loads(path.read_text(encoding='utf8'))
    if data['settings']['mock']:
        raise ValueError('Mock libraries excluded. Use a real workshop run.')
    tools = [(t['name'], t['src']) for t in data['days'][-1]['library']]
    if any(screen(src) for _, src in tools):
        raise ValueError('Source refused by worker guard')
    info = box.set_library(tools)
    if info['bad']:
        raise ValueError(info['bad'])
    names = [n for n, a in info['arity'].items() if a == 1]
    if not names or not (data.get('exam') or {}).get('creature'):
        raise ValueError('Need at least one unary tool and one exam puzzle')

    def apply(name, grids):
        result = box.tools([name], grids)
        if name not in result:
            raise RuntimeError(f'Worker failed on {name}')
        return result[name]
    return names, data['exam']['creature'], apply


MODES = ('blind', 'random', 'cosine', 'shuffled', 'navigator')


def compare(args, names, tasks, apply, encoder):
    start = time.perf_counter()
    colours = getattr(args, 'colours', False)
    atlas = None if colours else Atlas(encoder, names, apply, args.seed + 100000, args.probes)
    calibration_batches = getattr(encoder, 'batches', 0)
    settings = vars(args).copy()
    settings['puzzles'] = str(args.puzzles) if getattr(args, 'puzzles', None) else None
    settings['run'] = str(args.run) if args.run else None
    data = dict(settings=settings, names=names, calibration_batches=calibration_batches, calibration=time.perf_counter()-start, rows=[])
    if not colours:
        print('Tools:', len(names), ' | calibration seconds:', round(data['calibration'], 2), flush=True)
    for i, task in enumerate(tasks):
        row = dict(train=task['train'], id=task.get('id', str(i+1)))
        if colours:
            names, apply = bind_colours(task['train'])
            row['names'] = names
            tic = time.perf_counter()
            if isinstance(encoder, Residual):
                encoder.cache.clear()
                encoder.batches = 0
            atlas = Atlas(encoder, names, apply, args.seed + 100000, args.probes)
            data['calibration'] += time.perf_counter() - tic
            data['calibration_batches'] += getattr(encoder, 'batches', 0)
        if isinstance(encoder, Residual):
            # All ranked arms see the same states. Charge each for its own forward passes.
            encoder.cache.clear()
        for mode in MODES:
            if isinstance(encoder, Residual):
                encoder.cache.clear()
                encoder.batches = 0
            start = time.perf_counter()
            result = search(task['train'], names, apply, atlas, mode, args.budget, args.seed+i)
            result['seconds'] = time.perf_counter()-start
            result['batches'] = getattr(encoder, 'batches', 0)
            result['right'] = judge(result, task['test'], apply)
            row[mode] = result
        data['rows'].append(row)
        if (i+1) % 10 == 0:
            print(i+1, '/', len(tasks), flush=True)
    if colours:
        print('Palette-specific calibration seconds:', round(data['calibration'], 2))
    data['summary'] = {}
    for mode in MODES:
        runs = [r[mode] for r in data['rows']]
        s = dict(right=sum(r['right'] for r in runs), checks=sum(r['checks'] for r in runs),
                 seconds=sum(r['seconds'] for r in runs),
                 wrong_fit=sum(bool(r['chain']) and not r['right'] for r in runs))
        data['summary'][mode] = s
        print(mode, s)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--puzzles', type=Path, help='Use fixed tools on all puzzles in a workshop results.json')
    source.add_argument('--run', type=Path, help='Trusted workshop results.json or latest')
    parser.add_argument('--trust-code', action='store_true', help='Execute saved Python in the guarded worker')
    parser.add_argument('--colours', action='store_true', help='Add colour tools using visible palettes (fixed toolbox only)')
    parser.add_argument('--qwen', action='store_true')
    parser.add_argument('--model', default='Qwen/Qwen3-1.7B')
    parser.add_argument('--block', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--tasks', type=int, default=60, help='Fixed toolbox only')
    parser.add_argument('--budget', type=int, default=30)
    parser.add_argument('--probes', type=int, default=24)
    args = parser.parse_args()
    if min(args.tasks, args.budget, args.probes) < 1:
        parser.error('Counts must be positive')
    if args.run and args.colours:
        parser.error('Colour primitives are excluded from learned-library trials')
    if args.run and not args.trust_code:
        parser.error('Only use --trust-code on your own inspected runs in isolation')
    if args.run == Path('latest'):
        runs = sorted(Path('runs').glob('????????-??????/results.json'))
        if not runs:
            parser.error('No workshop results in runs/')
        args.run = runs[-1]
    box = Sandbox() if args.run else None
    try:
        inputs = replay(args.run, box) if args.run else fixed(args.seed, args.tasks, args.colours)
        if args.puzzles:
            saved = json.loads(args.puzzles.read_text(encoding='utf8'))
            rows = [r for day in saved['days'] for r in day['creature']]
            rows.extend((saved.get('exam') or {}).get('creature', []))
            if not rows:
                parser.error('No saved puzzles')
            inputs = inputs[0], rows, inputs[2]
        enc = Residual(args.model, args.block) if args.qwen else Pixels()
        data = compare(args, *inputs, enc)
    finally:
        if box:
            box.close()
    out = Path('runs') / time.strftime('%Y%m%d-%H%M%S_nav')
    if out.exists():
        out = out.with_name(out.name + '_' + str(time.time_ns()))
    out.mkdir(parents=True)
    raw = json.dumps(data, ensure_ascii=True)
    (out/'navigation.json').write_text(raw, encoding='utf8')
    template = Path(__file__).with_name('navigation.html').read_text(encoding='utf8')
    (out/'navigation.html').write_text(template.replace('/*RESULT*/null', raw.replace('<', r'\u003c')), encoding='utf8')
    print(out/'navigation.html')


if __name__ == '__main__':
    main()
