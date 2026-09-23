# -*- coding: utf-8 -*-
import os, json, numpy as np, subprocess
os.environ['PATH'] = r'E:\voz\venv\Lib\site-packages\torch\lib' + os.pathsep + os.environ['PATH']
from faster_whisper import WhisperModel

VIDEOS = {'LO2GAEYryZ0': 'Respondo a Todo', 'rAYU_TwNZAA': 'INCIBE'}
m = WhisperModel('medium', device='cuda', compute_type='float16')

todo = {}
for vid, nombre in VIDEOS.items():
    print('transcribiendo %s (%s)...' % (vid, nombre), flush=True)
    segs, info = m.transcribe(r'E:\voz\raw\%s.webm' % vid, language='es',
                              beam_size=5, word_timestamps=True,
                              vad_filter=True, vad_parameters=dict(min_silence_duration_ms=400))
    palabras = []
    for s in segs:
        for w in (s.words or []):
            palabras.append({'t': round(w.start, 2), 'f': round(w.end, 2), 'w': w.word.strip()})
    todo[vid] = {'nombre': nombre, 'palabras': palabras}
    print('  %d palabras' % len(palabras), flush=True)

json.dump(todo, open('palabras.json', 'w', encoding='utf-8'), ensure_ascii=False)
print('guardado -> palabras.json')
