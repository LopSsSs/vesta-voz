# -*- coding: utf-8 -*-
"""VESTA - generacion definitiva.
Voz BASE  : clip cand09      (registro neutro, elegido por David)
Voz AVISOS: clip reg_enfasis (registro con caracter, ganador 92.9% -> 100% sin apertura)
Regla: nunca escribir los signos de apertura ¡ ¿ (degradan la 1a palabra).
"""
import os, json, unicodedata, re, difflib, subprocess
os.environ['PATH'] = r'E:\voz\venv\Lib\site-packages\torch\lib' + os.pathsep + os.environ['PATH']
from f5_tts.api import F5TTS
from faster_whisper import WhisperModel

CKPT   = r'E:\voz\modelo\model_1250000.safetensors'
OUT    = r'E:\voz\out\vesta'
FFMPEG = r'C:\Users\david\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-9.0-full_build\bin\ffmpeg.exe'
os.makedirs(OUT, exist_ok=True)
trans = json.load(open(r'E:\voz\work\transcripciones.json', encoding='utf-8'))

BASE, AVISOS = 'cand09', 'reg_enfasis'

def limpiar(t):
    """Regla VESTA: fuera signos de apertura, se conservan los de cierre."""
    return t.replace('\u00a1', '').replace('\u00bf', '')

# (nombre, clip, texto_con_signos_normales)
FRASES = [
 ('base_1_estado',   BASE,   'El termo est\u00e1 a sesenta y cinco grados y el port\u00f3n cerrado. Todo en orden.'),
 ('base_2_pregunta', BASE,   '\u00bfEnciendo la luz del sal\u00f3n?'),
 ('base_3_mixta',    BASE,   'Son las ocho y diez. Hay diecinueve grados en el dormitorio. \u00bfSubo la calefacci\u00f3n?'),
 ('aviso_1_logro',   AVISOS, '\u00a1Toma ya! El bot ha cerrado el d\u00eda en verde. Van tres seguidos, David.'),
 ('aviso_2_alerta',  AVISOS, '\u00a1Atenci\u00f3n! Se ha abierto el port\u00f3n y no hay nadie en casa.'),
 ('aviso_3_honesto', AVISOS, 'No he tocado nada. Ese dispositivo no est\u00e1 conectado, as\u00ed que no te lo voy a fingir.'),
]
# control: la pregunta CON el signo de apertura, para medir el dano
FRASES.append(('control_con_apertura', BASE, '@RAW@\u00bfEnciendo la luz del sal\u00f3n?'))

def norm(s):
    s = unicodedata.normalize('NFD', s.lower())
    s = ''.join(c for c in s if unicodedata.category(c) != 'Mn')
    for a, b in [('65','sesenta y cinco'),('8','ocho'),('10','diez'),('19','diecinueve'),('3','tres')]:
        s = s.replace(a, b)
    return re.sub(r'[^a-z0-9 ]', ' ', s).split()

tts = F5TTS(model='F5TTS_Base', ckpt_file=CKPT, device='cuda')
hechos = []
for nombre, clip, texto in FRASES:
    crudo = texto.startswith('@RAW@')
    texto = texto.replace('@RAW@', '')
    enviar = texto if crudo else limpiar(texto)
    dest = os.path.join(OUT, nombre + '.wav')
    tts.infer(ref_file=os.path.join(r'E:\voz\work', clip + '.wav'),
              ref_text=trans[clip + '.wav'], gen_text=enviar, file_wave=dest,
              nfe_step=32, remove_silence=False, seed=1234)
    hechos.append((nombre, dest, texto))

del tts
w = WhisperModel('medium', device='cuda', compute_type='float16')
print('\n%-22s %6s  %s' % ('FRASE', 'SIMIL', 'LO QUE SE OYE'), flush=True)
print('-' * 105)
for nombre, f, esperado in hechos:
    segs, _ = w.transcribe(f, language='es', beam_size=5, vad_filter=False)
    dicho = ' '.join(s.text.strip() for s in segs).strip()
    sim = difflib.SequenceMatcher(None, norm(esperado), norm(dicho)).ratio()
    marca = 'OK ' if sim >= 0.90 else 'X  '
    print('%s%-22s %5.1f%%  %s' % (marca, nombre, sim*100, dicho))
    if not nombre.startswith('control'):
        subprocess.run([FFMPEG, '-y', '-loglevel', 'error', '-i', f,
                        '-codec:a', 'libmp3lame', '-b:a', '128k',
                        f.replace('.wav', '.mp3')], check=False)
print('-' * 105)
print('mp3 en', OUT)
