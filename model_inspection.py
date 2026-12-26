#!/usr/bin/env python3
"""model-inspection: everything a GGUF file says about a model, read straight from disk. The model is never loaded and the file is never written.

  python model_inspection.py extract MODEL.gguf                  writes the parts to models/<name>/ and prints the profile
  python model_inspection.py find MODEL.gguf " download"         tokens with this text, or the token with this number
  python model_inspection.py neighbors MODEL.gguf " Paris"       tokens whose input vector is most like this one (reads the token table)
  python model_inspection.py compare A.gguf B.gguf               what differs, tensor by tensor (reads both files)
  python server.py                                               the same, in a page

For a split model give any one part; the others are found by name.
"""
import argparse
import difflib
import glob
import hashlib
import json
import math
import os
import re
import sys
import threading
import time
import unicodedata

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STORE = os.environ.get('MODEL_INSPECTION_STORE') or os.path.join(HERE, 'models')
PARTS = ('card', 'chat_template', 'special_tokens', 'tensors')       # small parts: the page gets them whole
LISTS = ('vocabulary', 'merges')                                     # long parts: one page at a time
PER_PAGE = 200
NEIGHBORS = 30
SHORT_LIST = 64                                      # a longer list shows only its length in the card
CHUNK = 16 << 20                                     # numbers decoded at a time (64 MB as float32)
TOKEN_TYPES = {1: 'normal', 2: 'unknown', 3: 'control', 4: 'added', 5: 'unused', 6: 'byte'}
NEW_TYPES = {34: 'TQ1_0', 35: 'TQ2_0', 39: 'MXFP4', 40: 'NVFP4', 41: 'Q1_0', 42: 'Q2_0'}    # from ggml.h, for an older `gguf` package

# the role the file gives a token: tokenizer.ggml.<name>_token_id
ROLES = {'bos': 'start of text', 'eos': 'end of answer', 'eot': 'end of turn', 'eom': 'end of message', 'padding': 'padding', 'unknown': 'unknown token',
         'seperator': 'separator', 'cls': 'classification', 'mask': 'mask', 'image': 'image', 'fim_pre': 'code before', 'fim_suf': 'code after',
         'fim_mid': 'code in the middle'}
TAGS = [(r'<(/?)\|?(?:think|thinking|thought|reasoning)\|?>', 'thinking'), (r'<(/?)\|?(?:tool_response|tool_result|function_response)s?\|?>', 'tool response'),
        (r'<(/?)\|?(?:tool|tool_call|function|function_call)s?\|?>', 'tool call')]
# the summary of the card: label -> keys, the first one that exists ({a} = architecture)
SUMMARY = [('Name', ['general.name']), ('Architecture', ['general.architecture']), ('Size', ['general.size_label']), ('Description', ['general.description']),
           ('Layers', ['{a}.block_count']), ('Experts per layer', ['{a}.expert_count']), ('Experts used per token', ['{a}.expert_used_count']),
           ('Maximum context', ['{a}.context_length']), ('Inner width', ['{a}.embedding_length']), ('Attention heads', ['{a}.attention.head_count']),
           ('Made by', ['general.author', 'general.organization']), ('Quantized by', ['general.quantized_by', 'mradermacher.quantized_by']),
           ('Altered by', ['general.abliterated_by', 'general.finetuned_by']), ('License', ['general.license']),
           ('Address', ['general.source.url', 'general.repo_url', 'general.url'])]


class Problem(Exception):
    """Something the person can fix. The page and the command line show the message as it is."""


class Stopped(Exception):
    pass


# ---------------------------------------------------------------- the file

def parts_of(path):
    """One part of a split model brings the others along, in order. Refuses when a part is missing."""
    path = os.path.realpath(os.path.expanduser(path.strip().strip('"')))
    if not os.path.isfile(path):
        raise Problem(f'File not found: {path}')
    m = re.search(r'-(\d{5})-of-(\d{5})\.gguf$', path)
    if not m:
        return [path]
    found = sorted(glob.glob(glob.escape(path[:m.start()]) + '-' + '[0-9]' * 5 + '-of-' + m.group(2) + '.gguf'))
    if len(found) != int(m.group(2)):
        raise Problem(f'This model has {int(m.group(2))} parts and {len(found)} are in the folder.')
    return found


def type_name(n):
    from gguf import GGMLQuantizationType
    try:
        return GGMLQuantizationType(n).name
    except ValueError:
        return NEW_TYPES.get(n, f'type {n}')


KINDS = ('UINT8', 'INT8', 'UINT16', 'INT16', 'UINT32', 'INT32', 'FLOAT32', 'BOOL', 'STRING', 'ARRAY', 'UINT64', 'INT64', 'FLOAT64')     # value types of a GGUF key
SCALAR = {0: 'u1', 1: 'i1', 2: '<u2', 3: '<i2', 4: '<u4', 5: '<i4', 6: '<f4', 7: '?', 10: '<u8', 11: '<i8', 12: '<f8'}


def read_header(path):
    """(keys, tensors) of one file. keys: {key: (type, value)}, where the value of a list is a list. A weight type nobody knows does not get in the way."""
    f = open(path, 'rb')
    end = os.path.getsize(path)

    def take(n):
        if n > end - f.tell():
            raise ValueError('the header is cut')
        return f.read(n)

    def one(kind='<u8'):
        return np.frombuffer(take(np.dtype(kind).itemsize), kind)[0].item()

    def value(k):
        if k == 8:
            return take(one()).decode('utf-8', 'replace')
        if k != 9:
            return one(SCALAR[k])
        inner, n = one('<u4'), one()
        if inner in SCALAR:
            return KINDS[inner], np.frombuffer(take(n * np.dtype(SCALAR[inner]).itemsize), SCALAR[inner]).tolist()
        return KINDS[inner], [value(inner) for _ in range(n)]
    with f:
        if f.read(4) != b'GGUF':
            raise Problem(f'Not a GGUF file: {path}')
        try:
            version = one('<u4')
            if version not in (2, 3):
                raise Problem(f'This GGUF is of version {version}; versions 2 and 3 can be read (little endian).')
            n_tensors, n_keys, keys, tensors = one(), one(), {}, []
            for _ in range(n_keys):
                k, kind = value(8), one('<u4')
                v = value(kind)
                keys[k] = ('list of ' + v[0], v[1]) if kind == 9 else (KINDS[kind], v)
            for _ in range(n_tensors):
                name = value(8)
                dims = [one() for _ in range(one('<u4'))]
                tensors.append({'name': name, 'dims': dims, 'type': type_name(one('<u4')), 'file': path, 'pos': one(), 'n': math.prod(dims)})
        except (ValueError, KeyError, IndexError, MemoryError) as e:
            raise Problem(f'Could not read the header of {os.path.basename(path)}: {e}')
        align = keys.get('general.alignment', ('', 32))[1]
        start = -(-f.tell() // align) * align
    for t in tensors:
        t['pos'] += start
    for t in sorted(tensors, key=lambda t: -t['pos']):               # the size is the distance to the next tensor, or the exact one when the type is known
        t['bytes'], end = end - t['pos'], t['pos']
        try:
            width, rows, row = row_layout(t)
        except KeyError:
            continue
        if t['bytes'] < row * rows:
            raise Problem(f'{os.path.basename(path)} is incomplete: the data of {t["name"]} is cut.')
        t['bytes'] = row * rows
    return keys, tensors


def row_layout(t):
    """(numbers per row, rows, bytes per row). KeyError = a type the `gguf` package cannot open."""
    from gguf import GGML_QUANT_SIZES, GGMLQuantizationType
    e, b = GGML_QUANT_SIZES[GGMLQuantizationType[t['type']]]
    width = t['dims'][0] if t['dims'] else 1
    return width, t['n'] // width, width // e * b


def raw(t, start, n):
    with open(t['file'], 'rb') as f:
        f.seek(t['pos'] + start)
        return f.read(n)


def numbers(t, i, j):
    """Rows i..j of a tensor as float32."""
    from gguf import GGMLQuantizationType, quants
    width, _, row = row_layout(t)
    x = np.frombuffer(raw(t, i * row, (j - i) * row), 'u1').reshape(j - i, row)
    q = GGMLQuantizationType[t['type']]
    if t['type'] in ('F32', 'F16'):
        x = x.view('<f4' if t['type'] == 'F32' else '<f2')
    elif re.fullmatch(r'[IF]\d+', t['type']):
        raise NotImplementedError(t['type'])
    return np.asarray(quants.dequantize(x, q), np.float32).reshape(j - i, width)


def chunks(rows, width):
    step = max(1, CHUNK // width)
    for i in range(0, rows, step):
        yield i, min(rows, i + step)


# ---------------------------------------------------------------- text of the tokens

def _byte_table():
    """The letters the GPT-2 family of tokenizers uses to write each byte."""
    bs = list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def readable(stored, tokenizer):
    """The text each token stands for, from the way the file stores it."""
    if tokenizer == 'gpt2':
        back, out = _byte_table(), []
        for s in stored:
            try:
                out.append(bytes(back[c] for c in s).decode('utf-8', 'replace'))
            except KeyError:
                out.append(s)
        return out
    return [bytes([int(b.group(1), 16)]).decode('utf-8', 'replace') if b else s.replace('\u2581', ' ')
            for s in stored for b in [re.fullmatch(r'<0x([0-9A-F]{2})>', s)]]


def visible(t):
    """Spaces, line breaks and other characters that do not show are written out; a backslash is doubled so nothing is ambiguous."""
    swap = {' ': '\u2423', '\n': '\\n', '\r': '\\r', '\t': '\\t', '\\': '\\\\'}
    return ''.join(swap.get(c) or (f'\\u{{{ord(c):X}}}' if unicodedata.category(c)[0] in 'CZ' else c) for c in t)


# ---------------------------------------------------------------- the parts

def make_card(keys):
    """Every key, in the order of the file. Long lists and the chat template show only their length: they have a part of their own."""
    from gguf import LlamaFileType
    out, value = [], {}
    for k, (kind, v) in keys.items():
        x = {'key': k, 'type': kind}
        if isinstance(v, list):
            x['items'] = len(v)
            if len(v) <= SHORT_LIST:
                x['value'] = v
        elif k.startswith('tokenizer.chat_template'):
            x['letters'] = len(v)
        else:
            x['value'] = value[k] = v if not isinstance(v, float) or math.isfinite(v) else str(v)
        out.append(x)
    a, summary = value.get('general.architecture', ''), []
    for label, ks in SUMMARY:
        v = next((value[k] for k in (k.format(a=a) for k in ks) if k in value), None)
        if v not in (None, ''):
            summary.append([label, v])
    if 'general.file_type' in value:
        try:
            q = LlamaFileType(value['general.file_type']).name.replace('MOSTLY_', '')
        except ValueError:
            q = str(value['general.file_type'])
        summary.append(['Quantization', q])
    return {'summary': summary, 'keys': out}


def make_special(keys, tokens):
    """Control and added tokens, the ones a key of the file points at, and the thinking and tool tags."""
    role = {}
    for k, (_, v) in keys.items():
        m = re.fullmatch(r'(.+\.)(\w+)_token_id', k)
        if m:
            name = ROLES.get(m.group(2)) if m.group(1) == 'tokenizer.ggml.' else None
            role.setdefault(v, []).append(name or k)
    out = []
    for n, stored, text, kind in tokens:
        rs = list(role.get(n, []))
        for pattern, name in TAGS:
            m = re.fullmatch(pattern, text)
            if m:
                rs.append(name + (': closes' if m.group(1) else ': opens'))
                break
        if rs or kind in ('control', 'added', 'unknown'):
            out.append([n, stored, text, kind, rs])
    return out


def make_tensors(tensors):
    types = {}
    for t in tensors:
        x = types.setdefault(t['type'], [0, 0, 0])
        for i, v in enumerate((1, t['n'], t['bytes'])):
            x[i] += v
    return {'tensors': [[t['name'], t['dims'], t['type'], t['bytes']] for t in tensors], 'types': sorted(([k, *v] for k, v in types.items()), key=lambda x: -x[3])}


def _path(model, part, end='.json'):
    return os.path.join(STORE, model, part + end)


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + '.part', 'w', encoding='utf-8', newline='\n') as f:
        f.write(text)
    os.replace(path + '.part', path)


def _load(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def _stamp(files):
    return [[f, os.path.getsize(f), os.stat(f).st_mtime_ns] for f in files]


def model_id(files):
    """The file name without the part number; a second model of the same name in another folder gets a short code."""
    name = re.sub(r'(-\d{5}-of-\d{5})?\.gguf$', '', os.path.basename(files[0]))
    name = re.sub(r'[^\w.() -]', '-', name).strip('. ') or 'model'
    try:
        if _load(_path(name, 'index'))['files'][0][0] != files[0]:
            name += '-' + hashlib.sha1(files[0].encode()).hexdigest()[:6]
    except (OSError, ValueError, KeyError, IndexError):
        pass
    return name


def extract(path):
    """Reads the header of a model and writes its parts to models/<name>/. Returns the name. The number of a token is its place in the model."""
    t0, files = time.time(), parts_of(path)
    keys, tensors = read_header(files[0])
    for f in files[1:]:
        tensors += read_header(f)[1]
    model, dump = model_id(files), lambda x: json.dumps(x, ensure_ascii=False)
    lines = lambda xs: '[\n' + ',\n'.join(map(dump, xs)) + '\n]\n'
    get = lambda k, none: keys[k][1] if k in keys else none
    tokenizer = get('tokenizer.ggml.model', '')

    stored, kinds = get('tokenizer.ggml.tokens', []), get('tokenizer.ggml.token_type', [])
    kinds = [TOKEN_TYPES.get(x, str(x)) for x in kinds] if len(kinds) == len(stored) else [''] * len(stored)
    tokens = [list(x) for x in zip(range(len(stored)), stored, readable(stored, tokenizer), kinds)]
    pairs = [(m.split(' ', 1) + [''])[:2] for m in get('tokenizer.ggml.merges', [])]
    a, b = (readable([p[i] for p in pairs], tokenizer) for i in (0, 1))
    merges = [[i, *x] for i, x in enumerate(zip(a, b, readable([''.join(p) for p in pairs], tokenizer), (' '.join(p) for p in pairs)))]

    _write(_path(model, 'vocabulary'), lines(tokens))
    _write(_path(model, 'vocabulary', '.tsv'), ''.join(f'{n}\t{visible(t)}\t{k}\n' for n, _, t, k in tokens))
    _write(_path(model, 'merges'), lines(merges))
    _write(_path(model, 'merges', '.tsv'), ''.join(f'{i}\t{visible(x)}\t{visible(y)}\t{visible(z)}\n' for i, x, y, z, _ in merges))
    _write(_path(model, 'special_tokens'), lines(make_special(keys, tokens)))
    _write(_path(model, 'chat_template'), dump({k: v for k, (_, v) in keys.items() if k.startswith('tokenizer.chat_template') and isinstance(v, str)}) + '\n')
    _write(_path(model, 'card'), dump(make_card(keys)) + '\n')
    _write(_path(model, 'tensors'), dump(make_tensors(tensors)) + '\n')
    _write(_path(model, 'places'), lines(tensors))
    _write(_path(model, 'index'), dump({'files': _stamp(files), 'tokens': len(tokens), 'merges': len(merges), 'tensors': len(tensors),
                                        'seconds': round(time.time() - t0, 1), 'when': time.strftime('%Y-%m-%d %H:%M:%S')}) + '\n')
    return model


def models():
    """What was extracted: {name: index}. 'state' says whether the file is still the one that was read."""
    out = {}
    for p in sorted(glob.glob(os.path.join(glob.escape(STORE), '*', 'index.json')), key=str.lower):
        try:
            x = _load(p)
            x['state'] = 'ok' if _stamp([f[0] for f in x['files']]) == x['files'] else 'changed'
        except OSError:
            x['state'] = 'moved'
        except (ValueError, KeyError, TypeError):
            continue
        out[os.path.basename(os.path.dirname(p))] = x
    return out


def ready(model, weights=False):
    ms = models()
    if model not in ms:
        raise Problem('This model is not in the list.')
    if weights and ms[model]['state'] != 'ok':
        raise Problem(f'The file of {model} was moved or changed. Extract it again.')
    return ms[model]


_LAST, _LOCK = {'key': None, 'items': []}, threading.Lock()


def items(model, part):
    """A long list, kept in memory while it is the one on screen."""
    p = _path(model, part)
    key = (p, os.stat(p).st_mtime_ns)
    with _LOCK:
        if _LAST['key'] != key:
            _LAST.update(items=_load(p), key=key)
        return _LAST['items']


def search(model, part, text, page=1):
    """One page of the vocabulary or of the merges. Only digits: the item with that number comes first, then the ones with those digits in the text."""
    ready(model)
    if part not in LISTS:
        raise Problem('This part does not exist.')
    i = 2 if part == 'vocabulary' else 3
    every = found = items(model, part)
    if text:
        x, n = text.casefold(), int(text) if re.fullmatch(r'\s*[0-9]{1,9}\s*', text) else -1
        found = ([every[n]] if 0 <= n < len(every) else []) + [p for p in every if p[0] != n and (x in p[i].casefold() or x in visible(p[i]).casefold())]
    pages = max(1, math.ceil(len(found) / PER_PAGE))
    page = min(max(1, page), pages)
    return {'total': len(every), 'found': len(found), 'page': page, 'pages': pages, 'items': found[(page - 1) * PER_PAGE:page * PER_PAGE]}


def token(model, text):
    """A token by its number or by its exact text, with the space written as on screen or not."""
    v = items(model, 'vocabulary')
    if re.fullmatch(r'\s*[0-9]{1,9}\s*', text) and int(text) < len(v):
        return v[int(text)]
    hit = next((p for p in v if text and text in (p[2], visible(p[2]))), None)
    if not hit:
        raise Problem('No token is exactly that. Look for it in the vocabulary and use its number.')
    return hit


# ---------------------------------------------------------------- what reads the weights

def tensors_of(model):
    ready(model, weights=True)
    return {t['name']: t for t in _load(_path(model, 'places'))}


def neighbors(model, text, stop=lambda: False):
    """The tokens whose vector in token_embd points the same way (cosine) as the one of this token. The table is read in pieces."""
    t0, p, t = time.time(), token(model, text), tensors_of(model).get('token_embd.weight')
    if not t:
        raise Problem('This file has no input token table (token_embd).')
    try:
        width, rows, _ = row_layout(t)
        v = numbers(t, p[0], p[0] + 1)[0]
        v = v / (float(np.linalg.norm(v)) or 1.0)
        c = np.empty(rows, np.float32)
        for i, j in chunks(rows, width):
            if stop():
                raise Stopped
            x = numbers(t, i, j)
            c[i:j] = x @ v / np.maximum(np.sqrt(np.einsum('ij,ij->i', x, x)), 1e-12)
    except (KeyError, NotImplementedError):
        raise Problem(f'This weight type cannot be read as numbers: {t["type"]}.')
    c[p[0]] = -2
    order, every = np.argsort(-c, kind='stable')[:min(NEIGHBORS, rows - 1)], items(model, 'vocabulary')
    return {'token': p, 'items': [[*(every[n] if n < len(every) else [int(n), '', '', '']), round(float(c[n]), 4)] for n in map(int, order)],
            'seconds': round(time.time() - t0, 1), 'gb': round(t['bytes'] / 1e9, 2)}


def difference(a, b, stop=lambda: False):
    """[status, difference in %]: 100 * norm(a - b) / norm(a). Equal bytes do not need to become numbers."""
    if a['dims'] != b['dims']:
        return ['different shape', None]
    if a['type'] == b['type'] and a['bytes'] == b['bytes']:
        for i in range(0, a['bytes'], 64 << 20):
            if stop():
                raise Stopped
            n = min(64 << 20, a['bytes'] - i)
            if raw(a, i, n) != raw(b, i, n):
                break
        else:
            return ['equal', 0.0]
    try:
        width, rows, _ = row_layout(a)
        row_layout(b)
        gap = size = 0.0
        for i, j in chunks(rows, width):
            if stop():
                raise Stopped
            x, y = numbers(a, i, j).ravel(), numbers(b, i, j).ravel()
            size += float(np.dot(x, x))
            y = y - x
            gap += float(np.dot(y, y))
    except (KeyError, NotImplementedError):
        return ['type not readable', None]
    return ['different', 100 * math.sqrt(gap / size) if size else None] if gap else ['equal', 0.0]


def compare(a, b, step=lambda i, n: None, stop=lambda: False):
    """Tensor by tensor, in the order of the first file, then the ones only the second has. Written to models/<a>/compare/<b>.json."""
    t0, ta, tb, out = time.time(), tensors_of(a), tensors_of(b), []
    for i, (name, x) in enumerate(ta.items()):
        step(i, len(ta))
        status, gap = difference(x, tb[name], stop) if name in tb else ('only in the first', None)
        out.append([name, status, gap, x['type'], tb[name]['type'] if name in tb else ''])
    out += [[name, 'only in the second', None, '', x['type']] for name, x in tb.items() if name not in ta]
    _write(os.path.join(STORE, a, 'compare', b + '.json'), json.dumps({'items': out, 'seconds': round(time.time() - t0, 1), 'files': [ready(a)['files'], ready(b)['files']]}) + '\n')


def comparison(a, b):
    """What was compared between the two: tensors (from the weights), card, chat template and vocabulary (from what was extracted). None = not compared yet."""
    ia, ib = ready(a), ready(b)
    try:
        r = _load(os.path.join(STORE, a, 'compare', b + '.json'))
    except (OSError, ValueError):
        return None
    if r.pop('files') != [ia['files'], ib['files']]:
        return None
    da, db = ({x['key']: x for x in _load(_path(n, 'card'))['keys']} for n in (a, b))
    show = lambda x: None if x is None else x['value'] if 'value' in x else {'letters': x['letters']} if 'letters' in x else {'items': x['items']}
    r['card'] = [[k, show(da.get(k)), show(db.get(k))] for k in [*da, *(k for k in db if k not in da)] if show(da.get(k)) != show(db.get(k))]
    ca, cb = ('\n'.join(_load(_path(n, 'chat_template')).values()) for n in (a, b))
    r['chat'] = '\n'.join(difflib.unified_diff(ca.split('\n'), cb.split('\n'), a, b, n=1, lineterm='')) if ca != cb else ''
    va, vb = _load(_path(a, 'vocabulary')), _load(_path(b, 'vocabulary'))
    odd = [n for n in range(max(len(va), len(vb))) if va[n:n + 1] != vb[n:n + 1]]
    r['tokens'] = {'total': len(odd), 'items': [[n, *(v[n][1:] if n < len(v) else None for v in (va, vb))] for n in odd[:PER_PAGE]]}
    ma, mb = _load(_path(a, 'merges')), _load(_path(b, 'merges'))
    r['merges'] = sum(x[4] != y[4] for x, y in zip(ma, mb)) + abs(len(ma) - len(mb))
    order = {'different': 0, 'different shape': 1, 'type not readable': 2, 'only in the first': 3, 'only in the second': 4, 'equal': 5}
    r['summary'] = {s: sum(x[1] == s for x in r['items']) for s in order}
    r['items'].sort(key=lambda x: (order[x[1]], -(x[2] or 0)))
    return r


# ---------------------------------------------------------------- command line

def _opened(path):
    """The name of the extracted model of this file; extracts it first when needed."""
    files = parts_of(path)
    for name, x in models().items():
        if x['state'] == 'ok' and x['files'][0][0] == files[0]:
            return name
    return extract(path)


def main():
    p = argparse.ArgumentParser(description='Reads everything a GGUF file says about a model, without loading the model.')
    sub = p.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('extract', help='write all the parts and print the profile'); c.add_argument('file', nargs='+')
    c = sub.add_parser('find', help='tokens with this text, or with this number'); c.add_argument('file'); c.add_argument('text')
    c = sub.add_parser('neighbors', help='tokens with the most similar input vector'); c.add_argument('file'); c.add_argument('token')
    c = sub.add_parser('compare', help='what differs between two files'); c.add_argument('first'); c.add_argument('second'); c.add_argument('--top', type=int, default=30)
    a = p.parse_args()
    if a.cmd == 'extract':
        for f in a.file:
            m = extract(f)
            x = models()[m]
            print(f'{m}: {x["tokens"]} tokens, {x["merges"]} merge rules, {x["tensors"]} tensors, {x["seconds"]} s')
            for label, v in _load(_path(m, 'card'))['summary']:
                print(f'  {label}: {v}')
            print('  written to', os.path.join(STORE, m))
    elif a.cmd == 'find':
        r = search(_opened(a.file), 'vocabulary', a.text)
        for n, _, text, kind in r['items'][:50]:
            print(f'{n:>8}  {visible(text)}  {kind}')
        print(f'{r["found"]} of {r["total"]} tokens' + (', first 50 shown' if r['found'] > 50 else ''))
    elif a.cmd == 'neighbors':
        r = neighbors(_opened(a.file), a.token)
        print(f'closest to {visible(r["token"][2])} (number {r["token"][0]}), {r["gb"]} GB read in {r["seconds"]} s')
        for n, _, text, _, c in r['items']:
            print(f'{c:.3f} {n:>8}  {visible(text)}')
    else:
        x, y = _opened(a.first), _opened(a.second)
        if x == y:
            raise Problem('These are the same file.')
        compare(x, y, lambda i, n: print(f'\r{i + 1} of {n}', end='', file=sys.stderr, flush=True))
        print(file=sys.stderr)
        r = comparison(x, y)
        print(', '.join(f'{n} {s}' for s, n in r['summary'].items() if n))
        for name, status, gap, ta, tb in [z for z in r['items'] if z[1] != 'equal'][:a.top]:
            print(f'  {name}: {status}' + (f' {gap:.2f}%' if gap is not None else '') + (f' ({ta} and {tb})' if ta != tb else ''))
        print(f'keys that differ: {len(r["card"])}; chat template: {"different" if r["chat"] else "equal"}; tokens that differ: {r["tokens"]["total"]}; merge rules: {r["merges"]}')


if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    try:
        main()
    except Problem as e:
        raise SystemExit(str(e))
