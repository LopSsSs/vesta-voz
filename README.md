<p align="center"><img src="docs/img/banner.svg" alt="VESTA · Voz" width="100%"></p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11-3776ab?logo=python&logoColor=white&style=flat-square">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-CUDA%2012.8-ee4c2c?logo=pytorch&logoColor=white&style=flat-square">
  <img alt="F5-TTS" src="https://img.shields.io/badge/F5--TTS-español-c084fc?style=flat-square">
  <img alt="GPU" src="https://img.shields.io/badge/GPU-RTX%205070-76b900?logo=nvidia&logoColor=white&style=flat-square">
  <img alt="API" src="https://img.shields.io/badge/API-HTTP%20%3A7788-f472b6?style=flat-square">
</p>

```mermaid
flowchart LR
    I[casa-ia · VESTA] -->|GET /hablar?t=...| S[vesta_say.py --servidor]
    S --> C{¿en caché?}
    C -->|sí| W[wav al instante]
    C -->|no| F[F5-TTS en GPU<br/>registro base / aviso]
    F --> W
```

# VESTA · motor de voz

La voz de VESTA es la voz real de David, clonada con [F5-TTS](https://github.com/SWivid/F5-TTS)
sobre el modelo español [`jpgallegoar/F5-Spanish`](https://huggingface.co/jpgallegoar/F5-Spanish),
a partir de dos vídeos suyos de YouTube.

Esto es solo el motor. Quien lo consume es la interfaz domótica
[`casa-ia`](https://github.com/LopSsSs/casa-ia), que le habla por HTTP.

---

## 1. Arrancar

```bash
cd E:\voz
venv\Scripts\python vesta_say.py --servidor      # escucha en 127.0.0.1:7788
```

Línea de órdenes, para una frase suelta:

```bash
venv\Scripts\python vesta_say.py "El termo está a sesenta y cinco grados."
venv\Scripts\python vesta_say.py -r aviso "Se ha abierto el portón."
```

Devuelve la ruta del wav. La primera vez tarda ~2 s (se genera en GPU); repetida
es instantánea, porque se cachea por hash en `cache/`.

### API HTTP

| Ruta | Devuelve |
|---|---|
| `GET /salud` | `{"ok": true, "registros": ["base", "aviso"]}` |
| `GET /hablar?t=<texto>&r=base\|aviso` | `audio/wav` |

CORS abierto, porque quien llama es una página servida desde otro puerto.

---

## 2. Los dos registros

Elegidos tras una prueba a ciegas: se generó la misma frase con varios clips de
referencia y se midió cuál reproducía el texto con más fidelidad.

| registro | clip de referencia | carácter | cuándo |
|---|---|---|---|
| `base` | `work/cand09.wav` | neutro, informativo | el día a día: estados, confirmaciones, preguntas |
| `aviso` | `work/reg_enfasis.wav` | con carácter | alertas y lo que la interfaz **no** ha podido hacer |

---

## 3. Lo que costó averiguar

Tres hallazgos medidos, no intuidos. Cambiarlos sin volver a medir es romperlos.

### El clip de referencia manda sobre todo lo demás

El primer registro de entusiasmo salía ininteligible: **36 % de fidelidad** al
texto. Se probaron ocho configuraciones del sampler —otra semilla, `nfe_step`
32/48/64, con y sin `remove_silence`, `cfg_strength` 3.0, `sway_sampling_coef`
−1.0, `speed` 0.9— y **ninguna lo arregló**; la mejor llegaba al 80 %.

El problema no estaba en los parámetros: el clip era el cierre de un vídeo
(«un saludo, chao»), doce segundos con poca voz. Cambiando de clip, la misma
frase subió al 93 %.

> Si un registro alucina, el sospechoso es el clip, no el sampler.

### El signo de apertura «¡» degrada la primera palabra

«¡Toma ya!» se oía como *«Fortoma ya»*. Aislado con cuatro variantes del mismo
texto sobre el mismo clip:

| texto enviado | fidelidad |
|---|---|
| `¡Toma ya! El bot ha cerrado…` | 92,9 % |
| `Toma ya! El bot ha cerrado…` | **100 %** |
| `Toma ya. El bot ha cerrado…` | **100 %** |
| `Eh, ¡toma ya! El bot ha cerrado…` | 90,3 % |

Por eso `limpiar()` en `vesta_say.py` elimina «¡» y conserva el «!» de cierre,
que es el que lleva la entonación. El «¿» de apertura se comprobó aparte y es
inofensivo: no se toca.

### Cómo se mide la fidelidad

No de oído. Cada frase generada se transcribe con `faster-whisper` y se compara
con el texto original mediante `difflib.SequenceMatcher`, normalizando acentos y
números. Por debajo de ~90 % hay alucinación.

Es lo que permitió descartar ocho configuraciones y seis clips sin escuchar
ni un archivo, y lo que detectó que el problema era el clip y no el sampler.

---

## 4. Parámetros fijos

```python
nfe_step = 32          # 64 no mejoró la fidelidad y dobla el tiempo
seed = 1234            # reproducible: la misma frase suena siempre igual
remove_silence = False # recortar silencios se comía palabras del final
```

---

## 5. Qué hay aquí

```
vesta_say.py          el motor: CLI + servidor HTTP + caché por hash
requisitos.txt        versiones verificadas (ojo con cu128, ver abajo)
elegir_voz.html       la comparativa de clips de la primera ronda
work/
  transcripciones.json  texto de cada clip de referencia (lo exige F5-TTS)
  cand09.wav            clip del registro base
  reg_enfasis.wav       clip del registro aviso
  escanear.py           transcribe los vídeos palabra a palabra
  buscar_registros.py   busca clips candidatos por registro emocional
  probar_avisos.py      genera la frase de aviso con 6 clips y los puntúa
  probar_arranque.py    aísla el daño del signo de apertura
  verificar.py          puntúa las variantes del sampler
  verificar_registros.py puntúa los cuatro registros generados
  vesta_final.py        genera las muestras definitivas y las exporta a mp3
```

### Lo que no está en el repo, y por qué

| | |
|---|---|
| `modelo/` | 8 GB. Se descarga de HuggingFace: `jpgallegoar/F5-Spanish` |
| `venv/` | se reconstruye con `requisitos.txt` |
| `raw/` | los vídeos de origen |
| `out/`, `cache/` | todo lo generado, reproducible |

Sí están los **dos clips de referencia** (1,1 MB): sin ellos el motor no
arranca en otra máquina. Son muestras de voz real, y por eso este repositorio
es privado.

---

## 6. Requisitos

Python 3.11 y una GPU NVIDIA. El entorno verificado: Windows 11, RTX 5070,
torch 2.8.0+cu128.

**La RTX 5070 es Blackwell (sm_120) y exige ruedas cu128 o superiores.** Con las
cu121 por defecto torch no ve la GPU y cae a CPU, donde F5-TTS tarda minutos por
frase en lugar de segundos.

```bash
uv venv --python 3.11 venv
uv pip install torch==2.8.0 torchaudio --index-url https://download.pytorch.org/whl/cu128
uv pip install f5-tts faster-whisper soundfile
```

El caché de modelos va a `E:\ai\hf-cache` vía `HF_HOME`, para no llenar el disco
del sistema.

---

## 7. Conectarlo a la interfaz

`casa-ia` lo busca en `http://127.0.0.1:7788`. Se puede cambiar con `?vesta=…`
en la URL o con `localStorage.vestaUrl`.

Para oírlo **desde el móvil**, apuntar a la IP del PC en la red local
(`?vesta=http://192.168.1.50:7788`) y servir la interfaz por HTTP: una página
HTTPS no puede llamar a un motor HTTP, el navegador lo bloquea. Por eso en el
despliegue de Netlify VESTA no suena y habla la voz del navegador — la interfaz
lo detecta al arrancar y lo avisa, en lugar de fallar en silencio.
