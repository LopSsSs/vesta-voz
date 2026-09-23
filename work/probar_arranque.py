# -*- coding: utf-8 -*-
"""Aisla la degradacion de la primera palabra tras la apertura exclamativa."""
import os, json, unicodedata, re, difflib
os.environ['PATH'] = r'E:\voz\venv\Lib\site-packages\torch\lib' + os.pathsep + os.environ['PATH']
from f5_tts.api import F5TTS
from faster_whisper import WhisperModel

CKPT = r'E:\voz\modelo\model_1250000.safetensors'
OUT  = r'E:\voz\work\arranque'
os.makedirs(OUT, exist_ok=True)
trans = json.load(open(r'E:\voz\work\transcripciones.json', encoding='utf-8'))
CLIP = 'reg_enfasis'
RESTO = ' El bot ha cerrado el d\u00eda en verde. Van tres seguidos, David.'

# (nombre, texto_a_sintetizar, texto_que_deberia_oirse)
VARIANTES = [
 ('V1_excl_apertura', '\u00a1Toma ya!'   + RESTO, 'Toma ya.' + RESTO),
 ('V2_sin_apertura',  'Toma ya!'         + RESTO, 'Toma ya.' + RESTO),
 ('V3_punto',         'Toma ya.'         + RESTO, 'Toma ya.' + RESTO),
 ('V4_coma_previa',   'Eh, \u00a1toma ya!' + RESTO, 'Eh, toma ya.' + RESTO),
]

def norm(s):
    s = unicodedata.normalize('NFD', s.lower())
    s = ''.join(c for c in s if unicodedata.category(c) != 'Mn')
    s = s.replace('3', 'tres')
    return re.sub(r'[^a-z0-9 ]', ' ', s).split()

tts = F5TTS(model='F5TTS_Base', ckpt_file=CKPT, device='cuda')
gen = []
for nombre, texto, esperado in VARIANTES:
    dest = os.path.join(OUT, nombre + '.wav')
    tts.infer(ref_file=os.path.join(r'E:\voz\work', CLIP + '.wav'),
              ref_text=trans[CLIP + '.wav'], gen_text=texto, file_wave=dest,
              nfe_step=32, remove_silence=False, seed=1234)
    gen.append((nombre, dest, esperado))

del tts
w = WhisperModel('medium', device='cuda', compute_type='float16')
print('\n%-18s %6s  %s' % ('VARIANTE', 'SIMIL', 'TRANSCRIPCION'), flush=True)
print('-' * 100)
filas = []
for nombre, f, esperado in gen:
    segs, _ = w.transcribe(f, language='es', beam_size=5, vad_filter=False)
    dicho = ' '.join(s.text.strip() for s in segs).strip()
    sim = difflib.SequenceMatcher(None, norm(esperado), norm(dicho)).ratio()
    filas.append((sim, nombre)); print('%-18s %5.1f%%  %s' % (nombre, sim*100, dicho))
filas.sort(reverse=True)
print('-' * 100); print('GANADOR: %s (%.1f%%)' % (filas[0][1], filas[0][0]*100))
