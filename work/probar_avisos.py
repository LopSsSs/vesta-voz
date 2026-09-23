# -*- coding: utf-8 -*-
"""Genera la frase de AVISO con varios clips de referencia y puntua cual
reproduce el texto con mas fidelidad. Ganador = registro de avisos de VESTA."""
import os, json, unicodedata, re, difflib
os.environ['PATH'] = r'E:\voz\venv\Lib\site-packages\torch\lib' + os.pathsep + os.environ['PATH']
from f5_tts.api import F5TTS
from faster_whisper import WhisperModel

CKPT = r'E:\voz\modelo\model_1250000.safetensors'
OUT  = r'E:\voz\work\avisos'
os.makedirs(OUT, exist_ok=True)
trans = json.load(open(r'E:\voz\work\transcripciones.json', encoding='utf-8'))

FRASE = '\u00a1Toma ya! El bot ha cerrado el d\u00eda en verde. Van tres seguidos, David.'
CANDIDATOS = ['reg_enfasis', 'reg_enfasis2', 'reg_entusiasmo2', 'reg_serio2', 'cand04', 'cand11']

def norm(s):
    s = unicodedata.normalize('NFD', s.lower())
    s = ''.join(c for c in s if unicodedata.category(c) != 'Mn')
    s = s.replace('65', 'sesenta y cinco').replace('3', 'tres')
    return re.sub(r'[^a-z0-9 ]', ' ', s).split()

tts = F5TTS(model='F5TTS_Base', ckpt_file=CKPT, device='cuda')
print('modelo F5 cargado', flush=True)
generados = []
for clip in CANDIDATOS:
    ref = os.path.join(r'E:\voz\work', clip + '.wav')
    dest = os.path.join(OUT, 'aviso_%s.wav' % clip)
    try:
        tts.infer(ref_file=ref, ref_text=trans[clip + '.wav'], gen_text=FRASE,
                  file_wave=dest, nfe_step=32, remove_silence=False, seed=1234)
        generados.append((clip, dest)); print('generado %s' % clip, flush=True)
    except Exception as e:
        print('FALLO %s: %s' % (clip, repr(e)[:160]), flush=True)

del tts
w = WhisperModel('medium', device='cuda', compute_type='float16')
print('\n%-18s %6s %6s  %s' % ('CLIP REF', 'SIMIL', 'DUR', 'TRANSCRIPCION'), flush=True)
print('-' * 100)
filas = []
for clip, f in generados:
    segs, info = w.transcribe(f, language='es', beam_size=5, vad_filter=False)
    dicho = ' '.join(s.text.strip() for s in segs).strip()
    sim = difflib.SequenceMatcher(None, norm(FRASE), norm(dicho)).ratio()
    filas.append((sim, clip, dicho))
    print('%-18s %5.1f%% %5.1fs  %s' % (clip, sim*100, info.duration, dicho))
filas.sort(reverse=True)
print('-' * 100)
print('GANADOR: %s (%.1f%%)' % (filas[0][1], filas[0][0]*100))
