# -*- coding: utf-8 -*-
import os, unicodedata, re, difflib
os.environ['PATH'] = r'E:\voz\venv\Lib\site-packages\torch\lib' + os.pathsep + os.environ['PATH']
from faster_whisper import WhisperModel

OUT = r'E:\voz\out'
OBJETIVO = {
 'registro_R1-neutro':     'El termo est\u00e1 a sesenta y cinco grados y el port\u00f3n cerrado. Todo en orden.',
 'registro_R2-entusiasmo': '\u00a1Toma ya! El bot ha cerrado el d\u00eda en verde. Van tres seguidos, David.',
 'registro_R3-caracter':   'Oye, un poco de respeto, \u00bfno? Que llevo toda la tarde encendi\u00e9ndote las luces, joder.',
 'registro_R4-honestidad': 'No he tocado nada. Ese dispositivo no est\u00e1 conectado, as\u00ed que no te lo voy a fingir.',
}
REF = {'registro_R1-neutro':'cand09','registro_R2-entusiasmo':'reg_entusiasmo',
       'registro_R3-caracter':'reg_enfasis','registro_R4-honestidad':'reg_serio'}

def norm(s):
    s = unicodedata.normalize('NFD', s.lower())
    s = ''.join(c for c in s if unicodedata.category(c) != 'Mn')
    return re.sub(r'[^a-z0-9 ]', ' ', s).split()

m = WhisperModel('medium', device='cuda', compute_type='float16')
print('%-24s %-16s %6s %6s' % ('REGISTRO', 'CLIP REF', 'SIMIL', 'DUR'))
print('-' * 100)
for nombre, esperado in OBJETIVO.items():
    f = os.path.join(OUT, nombre + '.wav')
    if not os.path.exists(f):
        print('%-24s FALTA' % nombre); continue
    segs, info = m.transcribe(f, language='es', beam_size=5, vad_filter=False)
    dicho = ' '.join(s.text.strip() for s in segs).strip()
    sim = difflib.SequenceMatcher(None, norm(esperado), norm(dicho)).ratio()
    estado = 'OK' if sim >= 0.90 else ('REGULAR' if sim >= 0.75 else 'ROTO')
    print('%-24s %-16s %5.1f%% %5.1fs  [%s]' % (nombre, REF[nombre], sim*100, info.duration, estado))
    print('    dice: %s' % dicho)
