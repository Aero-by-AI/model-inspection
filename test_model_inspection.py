"""End to end tests on tiny models created on the spot (no download). Usage: python test_model_inspection.py"""
import json
import os
import shutil
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request

import gguf
import numpy as np

STORE = tempfile.mkdtemp()
os.environ['MODEL_INSPECTION_STORE'] = STORE
import model_inspection as mi        # noqa: E402  (the folder has to be set first)
import server                        # noqa: E402

Q8 = gguf.GGMLQuantizationType.Q8_0
TOKENS = ['a', 'b', '\u0120a', '\u0120b', '\u010a', '<think>', '</think>', '<|end|>', '7', '<img src=x>'] + ['t%d' % i for i in range(54)]


def tiny(path, seed=0, change=None, drop=(), name='Tiny'):
    rng, w = np.random.default_rng(seed), gguf.GGUFWriter(path, 'tiny')
    w.add_name(name)
    w.add_block_count(2)
    w.add_embedding_length(64)
    w.add_tokenizer_model('gpt2')
    w.add_token_list([t.encode() for t in TOKENS])
    w.add_token_types([4 if t.startswith('<') else 1 for t in TOKENS])
    w.add_token_merges(['a b', '\u0120 a'])
    w.add_eos_token_id(7)
    w.add_chat_template('{{ messages }} for ' + name)
    embd = rng.standard_normal((64, 64)).astype(np.float32)
    embd[3] = embd[2] * 2                                               # ' b' points exactly where ' a' does
    ts = {'token_embd.weight': embd, 'blk.0.w.weight': rng.standard_normal((8, 64)).astype(np.float32), 'blk.1.w.weight': rng.standard_normal((8, 64)).astype(np.float32)}
    for k, v in ts.items():
        if k in drop:
            continue
        if k == change:
            v = v * 1.5
        if k.startswith('blk.'):
            w.add_tensor(k, gguf.quants.quantize(v, Q8), raw_dtype=Q8)
        else:
            w.add_tensor(k, v)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp()
        cls.a, cls.b = (mi.extract(tiny(os.path.join(cls.dir, n + '.gguf'), **k)) for n, k in (('one', {}), ('two', {'change': 'blk.1.w.weight', 'drop': ('blk.0.w.weight',), 'name': 'Other'})))
        cls.http = server.ThreadingHTTPServer(('127.0.0.1', 0), server.Request)
        threading.Thread(target=cls.http.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.http.shutdown()
        cls.http.server_close()
        shutil.rmtree(cls.dir, ignore_errors=True)
        shutil.rmtree(STORE, ignore_errors=True)

    def ask(self, route, headers=None, **c):
        r = urllib.request.Request('http://127.0.0.1:%d/api/%s' % (self.http.server_port, route), json.dumps(c).encode(), {'Content-Type': 'application/json', **(headers or {})})
        try:
            return 200, json.load(urllib.request.urlopen(r, timeout=20))
        except urllib.error.HTTPError as e:
            return e.code, json.load(e)

    def part(self, model, part):
        return mi._load(mi._path(model, part))

    def test_card_and_tensors(self):
        card = self.part(self.a, 'card')
        self.assertIn(['Name', 'Tiny'], card['summary'])
        self.assertIn(['Layers', 2], card['summary'])
        self.assertEqual(next(x for x in card['keys'] if x['key'] == 'tokenizer.chat_template')['letters'], len('{{ messages }} for Tiny'))
        t = {x[0]: x[1:] for x in self.part(self.a, 'tensors')['tensors']}
        self.assertEqual(t['blk.0.w.weight'], [[64, 8], 'Q8_0', 8 * 2 * 34])

    def test_vocabulary(self):
        v = self.part(self.a, 'vocabulary')
        self.assertEqual([v[2][2], v[4][2], v[5][3]], [' a', '\n', 'added'])
        with open(mi._path(self.a, 'vocabulary', '.tsv'), encoding='utf-8') as f:
            lines = f.read().split('\n')
        self.assertEqual([lines[2], lines[4]], ['2\t\u2423a\tnormal', '4\t\\n\tnormal'])

    def test_search_puts_the_number_first(self):
        r = mi.search(self.a, 'vocabulary', '7')
        self.assertEqual([x[0] for x in r['items'][:2]], [7, 8])                      # token number 7, then the token whose text is 7
        self.assertEqual(mi.search(self.a, 'vocabulary', '\u2423a')['items'][0][0], 2)

    def test_special_tokens_and_merges(self):
        s = {x[0]: x[4] for x in self.part(self.a, 'special_tokens')}
        self.assertEqual([s[5], s[6], s[7]], [['thinking: opens'], ['thinking: closes'], ['end of answer']])
        self.assertEqual([m[1:4] for m in self.part(self.a, 'merges')], [['a', 'b', 'ab'], [' ', 'a', ' a']])

    def test_neighbors(self):
        r = mi.neighbors(self.a, ' a')
        self.assertEqual((r['items'][0][0], r['items'][0][4]), (3, 1.0))
        self.assertNotIn(2, [x[0] for x in r['items']])
        self.assertRaises(mi.Problem, mi.neighbors, self.a, 'no such token')

    def test_compare(self):
        self.assertIsNone(mi.comparison(self.b, self.a))
        mi.compare(self.a, self.b)
        r = mi.comparison(self.a, self.b)
        t = {x[0]: x[1:3] for x in r['items']}
        self.assertEqual(t['token_embd.weight'], ['equal', 0.0])
        self.assertEqual(t['blk.0.w.weight'], ['only in the first', None])
        self.assertEqual(t['blk.1.w.weight'][0], 'different')
        self.assertAlmostEqual(t['blk.1.w.weight'][1], 50, delta=1)                   # 1.5 times the weight = 50% away
        self.assertEqual([k[0] for k in r['card']], ['general.name', 'tokenizer.chat_template'])
        self.assertEqual((r['tokens']['total'], r['merges'], '+{{ messages }} for Other' in r['chat']), (0, 0, True))

    def test_unknown_weight_type(self):
        p = tiny(os.path.join(self.dir, 'new-type.gguf'))
        with open(p, 'r+b') as f:                                                     # the type of blk.1 becomes one nobody knows
            head = f.read()
            i = head.index(b'blk.1.w.weight') + len('blk.1.w.weight') + 4 + 16
            f.seek(i)
            f.write((250).to_bytes(4, 'little'))
        m = mi.extract(p)
        self.assertEqual({x[0]: x[2] for x in self.part(m, 'tensors')['tensors']}['blk.1.w.weight'], 'type 250')
        mi.compare(self.a, m)
        self.assertEqual({x[0]: x[1] for x in mi.comparison(self.a, m)['items']}['blk.1.w.weight'], 'type not readable')

    def test_bad_files(self):
        p = tiny(os.path.join(self.dir, 'cut.gguf'))
        with open(p, 'r+b') as f:
            f.truncate(os.path.getsize(p) - 600)
        self.assertRaisesRegex(mi.Problem, 'incomplete', mi.extract, p)
        with open(os.path.join(self.dir, 'text.gguf'), 'w') as f:
            f.write('hello, not a model')
        self.assertRaisesRegex(mi.Problem, 'Not a GGUF', mi.extract, f.name)
        shutil.copy(os.path.join(self.dir, 'one.gguf'), os.path.join(self.dir, 'x-00001-of-00002.gguf'))
        self.assertRaisesRegex(mi.Problem, '2 parts', mi.extract, os.path.join(self.dir, 'x-00001-of-00002.gguf'))

    def test_same_name_in_another_folder(self):
        os.makedirs(os.path.join(self.dir, 'other'), exist_ok=True)
        m = mi.extract(tiny(os.path.join(self.dir, 'other', 'one.gguf'), seed=5))
        self.assertRegex(m, r'^one-[0-9a-f]{6}$')
        self.assertEqual(mi.models()[self.a]['state'], 'ok')

    def test_server(self):
        self.assertIn(self.a, [m['id'] for m in self.ask('state')[1]['models']])
        self.assertEqual(self.ask('part', model=self.a, part='card')[1]['data']['summary'][0], ['Name', 'Tiny'])
        self.assertEqual(self.ask('list', model=self.a, part='vocabulary', search='<img')[1]['items'][0][2], '<img src=x>')
        for route, c in (('part', {'model': '../..', 'part': 'card'}), ('part', {'model': self.a, 'part': 'index'}), ('add', {'path': '/no/such/file.gguf'}), ('compare', {'model': self.a, 'other': self.a})):
            self.assertEqual(self.ask(route, **c)[0], 400, route)
        self.assertEqual(self.ask('add', {'Host': 'evil.example:80'}, path='x')[0], 403)   # another site pointing its name here
        self.assertEqual(self.ask('add', {'Content-Type': 'text/plain'}, path='x')[0], 415)
        self.assertEqual(self.ask('add', path=tiny(os.path.join(self.dir, 'three.gguf'), seed=3))[0], 200)
        for _ in range(100):
            j = self.ask('state')[1]['job']
            if not j['running']:
                break
            time.sleep(.05)
        self.assertEqual((j['error'], j['model']), ('', 'three'))


if __name__ == '__main__':
    unittest.main()
