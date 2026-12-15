import json, unittest, numpy as np
from pathlib import Path
from jersey import decode
from recover import propagate
from possession import infer
from audit import load

class Regression(unittest.TestCase):

    def test_cli(self):
        import run, sys, tempfile
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as td:
            for source in ('sources.json', 'validation/results.json'):
                out = Path(td) / Path(source).stem

                def record(task, *args):
                    if task == 'detect':
                        out.mkdir()
                        (out / 'raw.json').write_text('{}')
                argv = ['run.py', '--video', source, '--book', 'starters.txt', '--out', str(out), '--llm']
                with patch.object(sys, 'argv', argv), patch.object(run, 'verify'), patch.object(run, 'call', side_effect=record) as invoke:
                    run.main()
                    self.assertEqual([t.args[0] for t in invoke.call_args_list], 'detect readnum ball observe mirror jersey recover possession analyst audit'.split())

    def test_ctc_repeat(self):
        a = np.zeros((1, 3, 2))
        a[0, range(3), [1, 0, 1]] = 1
        self.assertEqual(decode(a, ['1', '11'], ['', '1']).tolist(), [[0.0, 1.0]])

    def test_cut(self):
        self.assertIsNone(propagate(np.eye(3), [None, None], 0, 1))

    def test_no_ball(self):
        f = [dict(i=0, ball=None, rim=None, owner=None, players=[], evidence='unknown')]
        self.assertEqual(infer(f, [None]), [])
        self.assertEqual(f[0]['state'], 'unknown')

    def test_archived_evidence(self):
        sources = load('sources.json')
        for k, meta in sources.items():
            p = load('validation/' + k + '/p1.json')
            self.assertEqual(p['sha256'], meta['pred_sha'])
            review = load('validation/' + k + '/review.json')
            self.assertFalse(review['publish'])
            frames = {q['id']: q['frames'] for q in p['points']}
            self.assertEqual(len(review['analysis']), 3)
            for claim in review['analysis']:
                self.assertTrue(claim['refs'])
                self.assertEqual(claim['source_frames'], [frames[i] for i in claim['refs']])
                self.assertEqual(claim['decision'], 'hold' if claim['warnings'] else 'review')

    def test_timeline(self):
        for k in ('e', 'e_auto'):
            path = 'validation/' + k + '/'
            checks = load(path + 'check.json')
            timeline = load(path + 'timeline.json')
            self.assertEqual(len(timeline), checks['count'])
            self.assertEqual(len(timeline), sum((ch['n'] for ch in load(path + 'edit.json'))))
            for example in checks['checked']:
                self.assertEqual(timeline[example['frame']], example['source'])

    @unittest.skipUnless(Path('a/pred.json').exists(), 'requires external replay cache')
    def test_references(self):
        for k in 'abcde':
            d = load(k + '/pred.json')
            p = load(k + '/p1.json')
            f = d['frames']
            self.assertEqual(len(f), len(load(k + '/motion.json')))
            self.assertEqual([t['i'] for t in f], list(range(0, d['n'], d['step'])))
            for t in f:
                names = [u['name'] for u in t['players'] if u['name']]
                self.assertEqual(len(names), len(set(names)))
                self.assertTrue(t['owner'] is None or t['owner'] in [u['id'] for u in t['players']])
                self.assertTrue(t['court'] is None or np.isfinite(t['court']['H']).all())
            self.assertTrue(all((set(q['证据']) <= {y['id'] for y in p['points']} for q in p['analysis'].values())))

    def test_unsupported(self):
        self.assertTrue(any(('最近防守距离' in x for t in load('validation/d/review.json')['analysis'] for x in t['warnings'])))

    @unittest.skipUnless(Path('c/pred.json').exists(), 'requires external replay cache')
    def test_reid_unknown(self):
        f = load('c/pred.json')['frames']
        self.assertTrue(f[19]['owner'] == f[50]['owner'] != None)
        self.assertIsNone(f[50]['carrier'])
if __name__ == '__main__':
    unittest.main()
