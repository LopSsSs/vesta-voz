# -*- coding: utf-8 -*-
import os, json, time
os.environ['PATH'] = r'E:\voz\venv\Lib\site-packages\torch\lib' + os.pathsep + os.environ['PATH']
from f5_tts.api import F5TTS
import soundfile as sf

CKPT = r'E:\voz\modelo\model_1250000.safetensors'
OUT  = r'E:\voz\work\aislar'
os.makedirs(OUT, exist_ok=True)
trans = json.load(open('transcripciones.json', encoding='utf-8'))

CLIP = 'reg_entusiasmo'          # el que alucino
ref_audio = os.path.join(os.getcwd(), CLIP + '.wav')
ref_text  = trans[CLIP + '.wav']

CON_EXCL = '\u00a1Toma ya! El bot ha cerrado el d\u00eda en verde. Van tres seguidos, David.'
SIN_EXCL = 'Toma ya. El bot ha cerrado el d\u00eda en verde. Van tres seguidos, David.'
SIN_INTER = 'El bot ha cerrado el d\u00eda en verde. Van tres seguidos, David.'

# (nombre, texto, kwargs)
TESTS = [
 ('A_original',      CON_EXCL,  dict(nfe_step=32, seed=1234, remove_silence=True)),
 ('B_otro_seed',     CON_EXCL,  dict(nfe_step=32, seed=7,    remove_silence=True)),
 ('C_sin_removesil', CON_EXCL,  dict(nfe_step=32, seed=1234, remove_silence=False)),
 ('D_nfe64',         CON_EXCL,  dict(nfe_step=64, seed=1234, remove_silence=False)),
 ('E_sin_exclam',    SIN_EXCL,  dict(nfe_step=32, seed=1234, remove_silence=False)),
 ('F_sin_interj',    SIN_INTER, dict(nfe_step=32, seed=1234, remove_silence=False)),
 ('G_cfg3_sway',     CON_EXCL,  dict(nfe_step=48, seed=1234, remove_silence=False,
                                    cfg_strength=3.0, sway_sampling_coef=-1.0)),
 ('H_speed09',       CON_EXCL,  dict(nfe_step=32, seed=1234, remove_silence=False, speed=0.9)),
]

tts = F5TTS(model='F5TTS_Base', ckpt_file=CKPT, device='cuda')
print('modelo cargado', flush=True)
for nombre, texto, kw in TESTS:
    dest = os.path.join(OUT, nombre + '.wav')
    try:
        tts.infer(ref_file=ref_audio, ref_text=ref_text, gen_text=texto, file_wave=dest, **kw)
        print('OK %s (%.1fs)' % (nombre, sf.info(dest).duration), flush=True)
    except Exception as e:
        print('FALLO %s: %s' % (nombre, repr(e)[:160]), flush=True)
print('GENERADO')
