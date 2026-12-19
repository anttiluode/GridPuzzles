import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from navigator import Atlas, MODES, Pixels, bearings, bind_colours, fixed, judge, replay, search
from sandbox import Sandbox


class NavigationTests(unittest.TestCase):
    def test_palette_and_prompt(self):
        from workshop import prompt_for
        grid = [[0, 4], [4, 0]]
        target = [[0, 7], [7, 0]]
        train = [(grid, target)]
        names, apply = bind_colours(train)
        self.assertIn('recolor(4, 7)', names)
        self.assertEqual(apply('recolor(4, 7)', [grid]), [target])
        prompt = prompt_for(dict(train=train, prog='SECRET'), None, {})
        self.assertIn(repr(grid), prompt)
        self.assertNotIn('SECRET', prompt)

    def test_plane(self):
        basis = np.eye(3)
        info = bearings(basis[0], basis[1], dict(enumerate(basis)))
        self.assertEqual(info[0]['degrees'], 0)
        self.assertEqual(info[1]['degrees'], 90)
        self.assertEqual(info[2]['plane'], 0)
        self.assertGreater(info[1]['score'], info[2]['score'])

    def test_common_budget_and_complete_search(self):
        names, tasks, apply = fixed(42, 12)
        atlas = Atlas(Pixels(), names, apply, 99, 12)
        for t in tasks:
            for mode in MODES:
                short = search(t['train'], names, apply, atlas, mode, 3, 5)
                self.assertLessEqual(short['checks'], 3)
                full = search(t['train'], names, apply, atlas, mode, 110, 5)
                self.assertTrue(full['chain'])
                if short['chain']:
                    self.assertEqual(short['chain'], full['chain'])
                self.assertFalse(judge(full, [(t['test'][0][0], [])], apply))

    def test_replay_and_blind_parity(self):
        tools = [dict(name='reverse', src='def reverse(g): return g[::-1]'),
                 dict(name='flip', src='def flip(g): return [r[::-1] for r in g]')]
        grid = [[1, 2], [3, 4]]
        pairs = [(grid, [[4, 3], [2, 1]])]
        data = dict(settings=dict(mock=True), days=[dict(library=tools)],
                    exam=dict(creature=[dict(train=pairs, test=pairs)]))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'results.json'
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                replay(path, None)
            data['settings']['mock'] = False
            path.write_text(json.dumps(data))
            box = Sandbox()
            try:
                names, tasks, apply = replay(path, box)
                atlas = Atlas(Pixels(), names, apply, 12, 8)
                for mode in MODES:
                    result = search(tasks[0]['train'], names, apply, atlas, mode, 6, 1)
                    self.assertTrue(judge(result, pairs, apply))
                    if mode == 'blind':
                        self.assertEqual((list(result['chain']), result['checks']), box.reflex(pairs))
            finally:
                box.close()


if __name__ == '__main__':
    unittest.main()
