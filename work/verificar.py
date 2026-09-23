# -*- coding: utf-8 -*-
"""Transcribe las variantes de E:\voz\work\aislar y las compara con el texto
objetivo, para detectar alucinaciones sin tener que escuchar uno por uno."""
import os, glob, unicodedata, re, difflib
os.environ['PATH'] = r'E:\voz\venv\Lib\site-packages\torch\lib' + os.pathsep + os.environ['PATH']
from faster_whisper import WhisperModel

DIR = r'E:\voz\work\aislar'
OBJETIVO = {
 'A_original':      '\u00a1Toma ya! El bot ha cerrado el d\u00eda en verde. Van tres seguidos, David.',
 'B_otro_seed':     '\u00a1Toma ya! El bot ha cerrado el d\u00eda en verde. Van tres seguidos, David.',
 'C_sin_removesil': '\u00a1Toma ya! El bot ha cerrado el d\u00eda en verde. Van tres seguidos, David.',
 'D_nfe64':         '\u00a1Toma ya! El bot ha cerrado el d\u00eda en verde. Van tres seguidos, David.',
 'E_sin_exclam':    'Toma ya. El bot ha cerrado el d\u00eda en verde. Van tres seguidos, David.',
 'F_sin_interj':    'El bot ha cerrado el d\u00eda en verde. Van tres seguidos, David.',
 'G_cfg3_sway':     '\u00a1Toma ya! El bot ha cerrado el d\u00eda en verde. Van tres seguidos, David.',
 'H_speed09':       '\u00a1Toma ya! El bot ha cerrado el d\u00eda en verde. Van tres seguidos, David.',
}

def norm(s):
    s = unicodedata.normalize('NFD', s.lower())
    s = ''.join(c for c in s if unicodedata.category(c) != 'Mn')
    return re.sub(r'[^a-z0-9 ]', ' ', s).split()

m = WhisperModel('medium', device='cuda', compute_type='float16')
print('%-16s %6s %6s  %s' % ('VARIANTE', 'SIMIL', 'DUR', 'TRANSCRIPCION'))
print('-' * 100)
filas = []
for f in sorted(glob.glob(os.path.join(DIR, '*.wav'))):
    nombre = os.path.splitext(os.path.basename(f))[0]
    segs, info = m.transcribe(f, language='es', beam_size=5, vad_filter=False)
    dicho = ' '.join(s.text.strip() for s in segs).strip()
    esperado = OBJETIVO.get(nombre, '')
    sim = difflib.SequenceMatcher(None, norm(esperado), norm(dicho)).ratio()
    filas.append((sim, nombre, info.duration, dicho))
    print('%-16s %5.1f%% %5.1fs  %s' % (nombre, sim * 100, info.duration, dicho))
print('-' * 100)
filas.sort(reverse=True)
print('MEJOR: %s (%.1f%%)' % (filas[0][1], filas[0][0] * 100))
