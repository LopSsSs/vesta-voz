# -*- coding: utf-8 -*-
import numpy as np, subprocess, sys, json

def cargar(path, sr=16000):
    p = subprocess.run(['ffmpeg','-v','error','-i',path,'-ac','1','-ar',str(sr),
                        '-f','s16le','-'], capture_output=True)
    return np.frombuffer(p.stdout, dtype=np.int16).astype(np.float32)/32768.0, sr

def pitch_ventana(x, sr):
    """F0 media y desviacion por autocorrelacion sobre sub-tramos de 40ms."""
    n = int(0.04*sr); f0s=[]
    for i in range(0, len(x)-n, n//2):
        seg = x[i:i+n]
        if np.sqrt(np.mean(seg**2)) < 0.01: continue
        seg = seg - seg.mean()
        ac = np.correlate(seg, seg, 'full')[n-1:]
        if ac[0] <= 0: continue
        ac /= ac[0]
        lo, hi = int(sr/300), int(sr/70)          # 70-300 Hz, voz masculina
        if hi >= len(ac): continue
        k = np.argmax(ac[lo:hi]) + lo
        if ac[k] > 0.35: f0s.append(sr/k)
    if len(f0s) < 5: return None, None
    return float(np.mean(f0s)), float(np.std(f0s))

VIDEOS = {'LO2GAEYryZ0':'Respondo a Todo', 'rAYU_TwNZAA':'INCIBE'}
WIN, HOP = 12.0, 4.0
todo=[]

for vid, nombre in VIDEOS.items():
    x, sr = cargar(r'E:\voz\raw\%s.webm' % vid)
    dur = len(x)/sr
    print('%s (%s): %.0f s' % (vid, nombre, dur), flush=True)
    n, h = int(WIN*sr), int(HOP*sr)
    for i in range(0, len(x)-n, h):
        w = x[i:i+n]; t = i/sr
        rms = np.sqrt(np.mean(w**2))
        if rms < 0.02: continue
        db = 20*np.log10(rms+1e-9)
        # dinamica: desviacion del RMS en sub-tramos de 100ms
        sub = np.array([np.sqrt(np.mean(w[j:j+int(0.1*sr)]**2)) for j in range(0,n-int(0.1*sr),int(0.1*sr))])
        din = float(np.std(20*np.log10(sub+1e-9)))
        # silencio interno: percentil 10 (detecta musica de fondo)
        suelo = float(np.percentile(20*np.log10(sub+1e-9), 10))
        f0, f0sd = pitch_ventana(w, sr)
        if f0 is None: continue
        todo.append(dict(vid=vid, nombre=nombre, t=round(t,1), db=round(db,1),
                         din=round(din,1), suelo=round(suelo,1),
                         f0=round(f0,1), f0sd=round(f0sd,1)))

# suelo bajo = sin musica de fondo. Lo exigimos para todos.
limpios = [c for c in todo if c['suelo'] < -42]
print('\nventanas analizadas: %d | limpias (sin musica): %d\n' % (len(todo), len(limpios)))

def top(lista, clave, n=5, rev=True, etiq=''):
    print('=== %s ===' % etiq)
    for c in sorted(lista, key=lambda c: c[clave], reverse=rev)[:n]:
        m, s = divmod(int(c['t']), 60)
        print('  %-16s %2d:%02d  nivel=%6.1fdB  dinamica=%4.1f  F0=%5.1fHz (sd=%4.1f)'
              % (c['nombre'], m, s, c['db'], c['din'], c['f0'], c['f0sd']))
    print()

top(limpios, 'f0', 5, True,  'MAS AGUDO + INTENSO  -> entusiasmo / emocion')
top(limpios, 'f0sd', 5, True, 'MAS VARIACION DE TONO -> expresivo, vivo')
top(limpios, 'db', 5, True,  'MAS ALTO -> enfasis fuerte / cabreo')
top(limpios, 'f0', 5, False, 'MAS GRAVE -> serio, tajante, seco')

json.dump(limpios, open('registros.json','w'), indent=1)
print('guardado -> registros.json')
