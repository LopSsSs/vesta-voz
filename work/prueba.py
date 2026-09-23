# -*- coding: utf-8 -*-
import os, json, sys, time
os.environ['PATH'] = r'E:\voz\venv\Lib\site-packages\torch\lib' + os.pathsep + os.environ['PATH']
import torch
from f5_tts.api import F5TTS

CKPT = r'E:\voz\modelo\model_1250000.safetensors'
OUT  = r'E:\voz\out'
os.makedirs(OUT, exist_ok=True)

FRASE = ("El termo esta a sesenta y cinco grados y el porton cerrado. "
         "Enciendo la luz del salon?")
FRASE = ("El termo est\u00e1 a sesenta y cinco grados y el port\u00f3n cerrado. "
         "\u00bfEnciendo la luz del sal\u00f3n?")

trans = json.load(open('transcripciones.json', encoding='utf-8'))
CANDIDATOS = ['cand11', 'cand04', 'cand05', 'cand09']

print('cargando F5TTS_Base con checkpoint espanol...', flush=True)
t0 = time.time()
tts = F5TTS(model='F5TTS_Base', ckpt_file=CKPT, device='cuda')
print('modelo cargado en %.1f s' % (time.time()-t0), flush=True)
print('=' * 60, flush=True)

for c in CANDIDATOS:
    ref_audio = os.path.join(os.getcwd(), c + '.wav')
    ref_text  = trans[c + '.wav']
    dest      = os.path.join(OUT, 'prueba_%s.wav' % c)
    t1 = time.time()
    try:
        tts.infer(ref_file=ref_audio, ref_text=ref_text, gen_text=FRASE,
                  file_wave=dest, nfe_step=32, remove_silence=True, seed=1234)
        dt = time.time() - t1
        mb = os.path.getsize(dest)/1e6 if os.path.exists(dest) else 0
        print('OK  %s -> %s  (%.1f s, %.2f MB)' % (c, dest, dt, mb), flush=True)
    except Exception as e:
        print('FALLO %s: %s' % (c, repr(e)[:300]), flush=True)
print('=' * 60, flush=True)
print('LISTO')
