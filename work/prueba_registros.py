# -*- coding: utf-8 -*-
import os, json, time
os.environ['PATH'] = r'E:\voz\venv\Lib\site-packages\torch\lib' + os.pathsep + os.environ['PATH']
from f5_tts.api import F5TTS

CKPT = r'E:\voz\modelo\model_1250000.safetensors'
OUT  = r'E:\voz\out'
trans = json.load(open('transcripciones.json', encoding='utf-8'))

# (clip_referencia, nombre_salida, frase)
PRUEBAS = [
 ('cand09',         'R1-neutro',
  'El termo est\u00e1 a sesenta y cinco grados y el port\u00f3n cerrado. Todo en orden.'),
 ('reg_entusiasmo', 'R2-entusiasmo',
  '\u00a1Toma ya! El bot ha cerrado el d\u00eda en verde. Van tres seguidos, David.'),
 ('reg_enfasis',    'R3-caracter',
  'Oye, un poco de respeto, \u00bfno? Que llevo toda la tarde encendi\u00e9ndote las luces, joder.'),
 ('reg_serio',      'R4-honestidad',
  'No he tocado nada. Ese dispositivo no est\u00e1 conectado, as\u00ed que no te lo voy a fingir.'),
]

print('cargando modelo...', flush=True)
t0 = time.time()
tts = F5TTS(model='F5TTS_Base', ckpt_file=CKPT, device='cuda')
print('cargado en %.1f s' % (time.time()-t0), flush=True)
print('='*64, flush=True)

for clip, nombre, frase in PRUEBAS:
    ref_audio = os.path.join(os.getcwd(), clip + '.wav')
    ref_text  = trans[clip + '.wav']
    dest      = os.path.join(OUT, 'registro_%s.wav' % nombre)
    t1 = time.time()
    try:
        tts.infer(ref_file=ref_audio, ref_text=ref_text, gen_text=frase,
                  file_wave=dest, nfe_step=32, remove_silence=True, seed=1234)
        print('OK  %-16s <- %-16s (%.1f s)' % (nombre, clip, time.time()-t1), flush=True)
    except Exception as e:
        print('FALLO %s: %s' % (nombre, repr(e)[:200]), flush=True)
print('='*64); print('LISTO')
