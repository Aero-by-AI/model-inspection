#!/usr/bin/env python3
"""model-inspection server: one page and a few JSON routes.

  python server.py [MODEL.gguf ...]        -> http://127.0.0.1:8766   (models given here are extracted first)
  python server.py --port 9000 --host 0.0.0.0

Reading what was extracted works from any computer that reaches the address. What opens a file or reads weights (add, neighbors, compare)
only works on the computer where the server is running.
"""
import argparse
import ipaddress
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import model_inspection as mi

HERE = os.path.dirname(os.path.abspath(__file__))
JOB, LOCK = {'running': False, 'task': '', 'what': '', 'done': 0, 'of': 0, 'error': '', 'stop': False, 'model': ''}, threading.Lock()


def begin(task, what):
    """One reading at a time, so two of them never fight for the disk."""
    with LOCK:
        if JOB['running']:
            raise mi.Problem('A reading is already running.')
        JOB.update(running=True, task=task, what=what, done=0, of=0, error='', stop=False, model='')


def background(task, what, work):
    begin(task, what)

    def run():
        try:
            JOB['model'] = work() or ''
        except mi.Stopped:
            JOB['error'] = 'Stopped.'
        except mi.Problem as e:
            JOB['error'] = str(e)
        except Exception as e:
            JOB['error'] = f'{type(e).__name__}: {e}'
        finally:
            JOB['running'] = False
    threading.Thread(target=run, daemon=True).start()
    return {'ok': True}


stopped = lambda: JOB['stop']
text = lambda q, k: str(q.get(k) or '')


def r_state(q):
    return {'models': [{'id': m, 'state': x['state'], **{k: x[k] for k in ('tokens', 'merges', 'tensors', 'when')}} for m, x in mi.models().items()], 'job': JOB, 'store': mi.STORE}


def r_add(q):
    files = mi.parts_of(text(q, 'path'))                 # a wrong path is refused here, before the reading starts
    return background('add', os.path.basename(files[0]), lambda: mi.extract(files[0]))


def r_part(q):
    model, part = text(q, 'model'), text(q, 'part')
    mi.ready(model)
    if part not in mi.PARTS:
        raise mi.Problem('This part does not exist.')
    return {'data': mi._load(mi._path(model, part))}


def r_list(q):
    try:
        page = int(q.get('page') or 1)
    except (TypeError, ValueError):
        raise mi.Problem('The page is a number.')
    return mi.search(text(q, 'model'), text(q, 'part'), text(q, 'search'), page)


def r_neighbors(q):
    begin('neighbors', text(q, 'model'))
    try:
        return mi.neighbors(text(q, 'model'), text(q, 'token'), stopped)
    except mi.Stopped:
        raise mi.Problem('Stopped.')
    finally:
        JOB['running'] = False


def r_compare(q):
    a, b = text(q, 'model'), text(q, 'other')
    if a == b:
        raise mi.Problem('Choose two different models.')
    mi.ready(a, weights=True), mi.ready(b, weights=True)
    return background('compare', f'{a} × {b}', lambda: mi.compare(a, b, lambda i, n: JOB.update(done=i, of=n), stopped))


def r_comparison(q):
    return {'data': mi.comparison(text(q, 'model'), text(q, 'other'))}


def r_stop(q):
    JOB['stop'] = True
    return {'ok': True}


ROUTES = {'state': r_state, 'add': r_add, 'part': r_part, 'list': r_list, 'neighbors': r_neighbors, 'compare': r_compare, 'comparison': r_comparison, 'stop': r_stop}
LOCAL_ONLY = {'add', 'neighbors', 'compare', 'stop'}


class Request(BaseHTTPRequestHandler):
    def answer(self, code, body, kind='application/json; charset=utf-8'):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def from_here(self):
        """True when the request comes from a page of this server opened on this same computer (not from another one, nor from some other site
        open in the browser: that site cannot send JSON here, and carries another name in Host)."""
        host, ip = (self.headers.get('Host') or '').rsplit(':', 1)[0].strip('[]').lower(), ipaddress.ip_address(self.client_address[0])
        return (getattr(ip, 'ipv4_mapped', None) or ip).is_loopback and host in ('127.0.0.1', 'localhost', '::1')

    def do_GET(self):
        if self.path.split('?')[0] != '/':
            return self.answer(404, b'not found', 'text/plain')
        with open(os.path.join(HERE, 'page.html'), 'rb') as f:
            self.answer(200, f.read(), 'text/html; charset=utf-8')

    def do_POST(self):
        size = int(self.headers.get('Content-Length') or 0)
        if size > 1 << 20:
            self.close_connection = True
            return self.answer(413, {'error': 'request too large'})
        body = self.rfile.read(size)                     # read before any refusal: closing with unread data resets the connection
        name = self.path.split('?')[0].removeprefix('/api/')
        if name not in ROUTES:
            return self.answer(404, {'error': 'unknown route'})
        if (self.headers.get('Content-Type') or '').split(';')[0].strip() != 'application/json':
            return self.answer(415, {'error': 'send JSON'})
        if name in LOCAL_ONLY and not self.from_here():
            return self.answer(403, {'error': 'This only works on the computer where model-inspection is running (open it there as http://127.0.0.1).'})
        try:
            q = json.loads(body or b'{}')
            self.answer(200, ROUTES[name](q if isinstance(q, dict) else {}))
        except mi.Problem as e:
            self.answer(400, {'error': str(e)})
        except ValueError as e:
            self.answer(400, {'error': f'bad request: {e}'})
        except Exception as e:
            self.answer(500, {'error': f'{type(e).__name__}: {e}'})

    def log_message(self, *a):
        pass


def main():
    p = argparse.ArgumentParser(description='model-inspection: everything a GGUF file says about a model')
    p.add_argument('models', nargs='*', help='GGUF files to extract before opening')
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8766)
    a = p.parse_args()
    for f in a.models:
        try:
            print('extracted', mi._opened(f))
        except mi.Problem as e:
            raise SystemExit(str(e))
    print(f'model-inspection on http://{a.host}:{a.port}')
    ThreadingHTTPServer((a.host, a.port), Request).serve_forever()


if __name__ == '__main__':
    main()
