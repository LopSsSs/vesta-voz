# -*- coding: utf-8 -*-
"""VESTA - motor de voz (F5-TTS + voz clonada de David).

Dos registros, fijados tras la prueba a ciegas del 23/09/2026:
  base  -> clip cand09      : neutro, informativo. El dia a dia.
  aviso -> clip reg_enfasis : con caracter. Alertas y buenas noticias.

Uso CLI:
    python vesta_say.py "El termo esta a sesenta y cinco grados."
    python vesta_say.py --registro aviso "Se ha abierto el porton."

Uso servidor (para la interfaz de domotica):
    python vesta_say.py --servidor           # escucha en 127.0.0.1:7788
    GET /hablar?t=<texto>&r=base|aviso       -> audio/wav
    GET /salud                               -> {"ok":true}

Las frases se cachean por hash en E:\voz\cache: la segunda vez es instantanea.
"""
import os, sys, json, hashlib, argparse, threading
os.environ.setdefault('HF_HOME', r'E:\ai\hf-cache')
os.environ['PATH'] = r'E:\voz\venv\Lib\site-packages\torch\lib' + os.pathsep + os.environ['PATH']

RAIZ  = r'E:\voz'
CKPT  = os.path.join(RAIZ, 'modelo', 'model_1250000.safetensors')
WORK  = os.path.join(RAIZ, 'work')
CACHE = os.path.join(RAIZ, 'cache')
REGISTROS = {'base': 'cand09', 'aviso': 'reg_enfasis'}
SEED, NFE = 1234, 32

os.makedirs(CACHE, exist_ok=True)
_trans = json.load(open(os.path.join(WORK, 'transcripciones.json'), encoding='utf-8'))
_tts = None
_lock = threading.Lock()


def limpiar(texto):
    """Regla VESTA: el signo de apertura '!' degrada la primera palabra
    ('Toma ya' -> 'Fortoma ya'). Se elimina; el de cierre se conserva porque
    es el que lleva la entonacion. El '?' de apertura si es seguro."""
    return texto.replace('\u00a1', '').strip()


def _motor():
    global _tts
    if _tts is None:
        from f5_tts.api import F5TTS
        _tts = F5TTS(model='F5TTS_Base', ckpt_file=CKPT, device='cuda')
    return _tts


def hablar(texto, registro='base', forzar=False):
    """Sintetiza `texto` y devuelve la ruta del wav (cacheado por contenido)."""
    if registro not in REGISTROS:
        raise ValueError('registro debe ser uno de: %s' % ', '.join(REGISTROS))
    limpio = limpiar(texto)
    clave = hashlib.sha1(('%s|%s|%d|%d' % (registro, limpio, SEED, NFE)).encode('utf-8')).hexdigest()[:16]
    destino = os.path.join(CACHE, '%s_%s.wav' % (registro, clave))
    if os.path.exists(destino) and not forzar:
        return destino
    clip = REGISTROS[registro]
    with _lock:
        _motor().infer(ref_file=os.path.join(WORK, clip + '.wav'),
                       ref_text=_trans[clip + '.wav'], gen_text=limpio,
                       file_wave=destino, nfe_step=NFE, remove_silence=False, seed=SEED)
    return destino


def servidor(host='127.0.0.1', puerto=7788):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import urlparse, parse_qs

    class Manejador(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _cors(self):
            self.send_header('Access-Control-Allow-Origin', '*')

        def do_OPTIONS(self):
            self.send_response(204); self._cors()
            self.send_header('Access-Control-Allow-Headers', '*'); self.end_headers()

        def do_GET(self):
            u = urlparse(self.path); q = parse_qs(u.query)
            if u.path == '/salud':
                cuerpo = json.dumps({'ok': True, 'registros': list(REGISTROS)}).encode()
                self.send_response(200); self._cors()
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(cuerpo)))
                self.end_headers(); self.wfile.write(cuerpo); return
            if u.path != '/hablar':
                self.send_response(404); self._cors(); self.end_headers(); return
            texto = (q.get('t') or [''])[0]
            registro = (q.get('r') or ['base'])[0]
            if not texto:
                self.send_response(400); self._cors(); self.end_headers(); return
            try:
                ruta = hablar(texto, registro)
                datos = open(ruta, 'rb').read()
                self.send_response(200); self._cors()
                self.send_header('Content-Type', 'audio/wav')
                self.send_header('Content-Length', str(len(datos)))
                self.end_headers(); self.wfile.write(datos)
            except Exception as e:
                cuerpo = json.dumps({'error': str(e)[:300]}).encode()
                self.send_response(500); self._cors()
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(cuerpo)))
                self.end_headers(); self.wfile.write(cuerpo)

    print('cargando modelo en GPU...', flush=True)
    _motor()
    print('VESTA lista en http://%s:%d/hablar?t=Hola%%20David&r=base' % (host, puerto), flush=True)
    ThreadingHTTPServer((host, puerto), Manejador).serve_forever()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Motor de voz VESTA')
    p.add_argument('texto', nargs='*', help='frase a sintetizar')
    p.add_argument('--registro', '-r', default='base', choices=list(REGISTROS))
    p.add_argument('--salida', '-o', help='ruta wav de salida (copia del cache)')
    p.add_argument('--servidor', action='store_true', help='arrancar servidor HTTP local')
    p.add_argument('--puerto', type=int, default=7788)
    a = p.parse_args()
    if a.servidor:
        servidor(puerto=a.puerto)
    elif a.texto:
        ruta = hablar(' '.join(a.texto), a.registro)
        if a.salida:
            import shutil; shutil.copy(ruta, a.salida); ruta = a.salida
        print(ruta)
    else:
        p.print_help()
