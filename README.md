# Storytelling Asistido con IA

Pipeline para **generar historias narradas por capítulos** a partir de unos metadatos en JSON, usando **CrewAI** con una cadena de modelos LLM (OpenRouter → Gemini → Ollama local como respaldo offline), **Edge TTS** para convertir el texto en audio y **Cloudflare Workers AI** para generar las imágenes del storyboard.

El flujo toma una idea de historia definida en `metadatos.json` y produce, por cada capítulo. La configuración incluida está pensada para **YouTube Shorts de máximo 1 minuto** (~140 palabras por capítulo):

- `Capitulo_N.md` — el texto redactado del capítulo.
- `Capitulo_N_storyboard.json` — 5 a 10 escenas con prompts en inglés para generación de imágenes.
- `Capitulo_N.mp3` — el capítulo narrado con voz neuronal (Edge TTS).
- `imagenes_capitulo_N/` — una imagen por escena (FLUX.1 schnell vía Cloudflare Workers AI).
- `resumen_capitulo_N.md` / `resumen_acumulado.md` — contexto acumulado para mantener la coherencia y evitar repetir situaciones entre capítulos.

> Nota: las carpetas `entregables/` y `ultimo_entregable/` no forman parte del proyecto y quedan fuera de esta documentación.

### Ejecución reproducible con Docker

El proyecto incluye `Dockerfile`, `docker-compose.yml` y `.dockerignore` para ejecutarlo en cualquier máquina con Docker sin instalar Python, dependencias ni Ollama en el host. El contenedor de la aplicación se conecta a un contenedor de Ollama y descarga el modelo automáticamente.

```bash
cp .env.example .env        # rellena las claves que quieras usar (todas son opcionales)
mkdir -p salida/pruebas
docker compose run --rm app
```

Guía completa de Docker: **[docs/DOCKER.md](docs/DOCKER.md)**.

---

## Índice

1. [Cómo funciona (arquitectura)](#cómo-funciona-arquitectura)
2. [Requisitos previos](#requisitos-previos)
3. [Instalación](#instalación)
4. [Configuración (.env)](#configuración-env)
5. [Cambiar el modelo de lenguaje](#cambiar-el-modelo-de-lenguaje)
6. [Estructura del proyecto](#estructura-del-proyecto)
7. [Uso](#uso)
8. [Archivos de salida](#archivos-de-salida)
9. [Cuota gratuita de imágenes (Cloudflare)](#cuota-gratuita-de-imágenes-cloudflare)
10. [Personalización](#personalización)
11. [Solución de problemas](#solución-de-problemas)
12. [Notas de seguridad](#notas-de-seguridad)
13. [Alcance y trabajo futuro](#alcance-y-trabajo-futuro)

---

## Cómo funciona (arquitectura)

```
metadatos.json
      │
      ▼
┌──────────────────────────────────────────────┐
│  Para cada capítulo (1..N):                  │
│                                              │
│  FASE 1  Escaleta (guionista)                │
│     └─ aprobación manual (s/n, máx. 5 tries) │
│  FASE 2  Redacción (escritor)                │
│  FASE 3  Storyboard (director de arte)       │
│     └─ lista JSON: 5–10 escenas + prompts    │
│  Guardado                                    │
│     ├─ Capitulo_N.md                         │
│     ├─ Capitulo_N_storyboard.json            │
│     ├─ Capitulo_N.mp3   (Edge TTS)           │
│     └─ imagenes_capitulo_N/ (Cloudflare IA)  │
│  FASE 4  Resumen acumulado (resumidor)       │
│     └─ máx. 250 palabras, contexto siguiente │
└──────────────────────────────────────────────┘
      │
      ▼
resumen_acumulado.md  ──► alimenta el capítulo N+1
```

Componentes principales:

- **`main.py`** — orquestador. Define las constantes globales, la cadena de modelos LLM y el flujo completo de fases.
- **`config/agentes.yaml`** — definición de los 4 agentes (rol, objetivo, historia).
- **`config/tareas.yaml`** — definición de las 4 tareas (descripción, salida esperada).
- **`metadatos.json`** — "biblia" de la historia: género, tono, narrador, personajes, espacio, tiempo, conflicto, formato y extensión.
- **CrewAI** ejecuta cada fase como un `Crew` secuencial de un solo agente.

Cadena de modelos LLM (definida en `MODELOS_RESPALDO` en `main.py`):

1. `openrouter/free` — OpenRouter (se omite si no hay `OPENROUTER_API_KEY`).
2. `gemini/gemini-3.5-flash-lite` — Gemini (se omite o falla si no hay `GEMINI_API_KEY`).
3. `gemini/gemini-3.8-flash` — Gemini Flash estándar.
4. `ollama/<OLLAMA_MODEL>` — respaldo local 100 % offline (por defecto `ollama/qwen2.5`).

Cada fase intenta los modelos en orden hasta que uno responde. Si no hay claves cloud, el pipeline usa directamente Ollama. En Docker, Ollama corre como servicio aparte y el modelo se descarga automáticamente.

Los agentes son:

| Agente | Clave en YAML | Tarea |
|---|---|---|
| Arquitecto de Historias | `guionista_estructurador` | Escaleta técnica del capítulo |
| Escritor Creativo | `escritor_creativo_capitulos` | Prosa final del capítulo |
| Director de Arte / Storyboard | `director_storyboard` | Lista JSON de escenas con prompts en inglés |
| Editor de Continuidad | `resumidor_contexto` | Resumen acumulado (contexto del siguiente capítulo) |

Reglas de negocio importantes:

- **No se inicia un capítulo nuevo sin terminar el anterior.**
- Entre capítulos se inyecta el **resumen acumulado** como `CONTEXTO PREVIO` para mantener voz y coherencia y evitar repetir situaciones, remates y chistes.
- Pasado el mínimo de capítulos, el programa pregunta si se desea continuar hasta el máximo.
- Si el capítulo y su resumen ya existen en disco, se **saltan** (reanudación automática, controlada por `REANUDAR = True`).

---

## Requisitos previos

### Opción recomendada: Docker

| Requisito | Detalle |
|---|---|
| **Docker Engine + Docker Compose v2** | Probado con Docker 29 y Compose v5. En Docker Desktop para macOS/Windows también funciona con ajustes menores. |
| **Hardware** | CPU x86_64 con ~8 GB de RAM libre recomendados para el modelo local `qwen2.5` (7B). Con GPU NVIDIA el rendimiento mejora mucho (ver `docs/DOCKER.md`). |
| **Disco** | ~3 GB para la imagen de la app + ~5 GB para la imagen y el modelo de Ollama + espacio para las salidas. |
| **Internet** | Necesaria la primera vez (descargar imágenes/modelo) y luego para Edge TTS y Cloudflare Workers AI. Los proveedores LLM cloud son opcionales. |

### Opción local (sin Docker)

| Requisito | Detalle |
|---|---|
| **Sistema operativo** | Linux (desarrollado y probado ahí); macOS/Windows con ajustes menores. |
| **Python** | 3.12 recomendado. |
| **ffmpeg / ffprobe** | Necesarios para generar los videos con `generar_video.py` (en Docker ya vienen incluidos). |
| **Ollama** | Instalado y en ejecución (`http://localhost:11434`) si se usa el respaldo local. |
| **Modelo local** | `ollama pull qwen2.5` (o el valor de `OLLAMA_MODEL`). |
| **Cuenta de Cloudflare** | Opcional. Sin credenciales, las imágenes quedan "pendientes" y el resto del pipeline funciona igual. |

---

## Instalación

### Opción A — Docker (recomendada)

1. Instala Docker Engine y el plugin `docker compose` (o Docker Desktop).
2. Clona el repositorio y entra en él.
3. Crea tu `.env` a partir de la plantilla y rellena solo las claves que vayas a usar:

   ```bash
   cp .env.example .env
   mkdir -p salida/pruebas
   ```

4. Ejecuta el pipeline:

   ```bash
   docker compose run --rm app
   ```

La primera vez Compose:
- construye la imagen `storytelling:latest` con todas las dependencias de `requirements.txt`;
- descarga la imagen de Ollama;
- arranca `ollama` y ejecuta `ollama-pull` para descargar `qwen2.5` (configurable con `OLLAMA_MODEL`) en el volumen `ollama_data`;
- arranca la app conectada a `http://ollama:11434`.

En ejecuciones posteriores la imagen y el modelo ya están en caché y el arranque es rápido.

Detalles, comandos útiles, GPU y resolución de problemas: **[docs/DOCKER.md](docs/DOCKER.md)**.

### Opción B — Local con entorno virtual

1. Instala Ollama y descarga el modelo:

   ```bash
   curl -fsSL https://ollama.com/install.sh | sh   # Linux; macOS/Windows: instalador de ollama.com
   ollama pull qwen2.5
   ```

2. Crea el entorno virtual e instala dependencias:

   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate      # Linux/macOS
   # .venv\Scripts\activate       # Windows

   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

   > `requirements.txt` es un `pip freeze` completo y su instalación puede tardar varios minutos.

3. Crea el archivo `.env`:

   ```bash
   cp .env.example .env
   ```

4. Verificación rápida:

   ```bash
   ollama list
   python -c "import main"
   ```

---

## Configuración (.env)

El repositorio **no** incluye `.env` (está en `.gitignore` y en `.dockerignore`). Usa `.env.example` como plantilla. **Todas las claves son opcionales**: sin ninguna clave el pipeline puede funcionar con Ollama local, aunque sin imágenes.

| Variable | Usada por | Obligatoria | Descripción |
|---|---|---|---|
| `OPENROUTER_API_KEY` | LLM (prioridad 1) | No | Habilita `openrouter/free`. Si falta, se omite OpenRouter. |
| `GEMINI_API_KEY` | LLM (prioridad 2 y 3) | No | Habilita los modelos Gemini. Si falta, se pasa al respaldo local. |
| `CLOUDFLARE_ACCOUNT_ID` | Generación de imágenes | Solo para imágenes | ID de la cuenta de Cloudflare. |
| `CLOUDFLARE_API_TOKEN` | Generación de imágenes | Solo para imágenes | Token con permiso Workers AI. |
| `OLLAMA_BASE_URL` | Respaldo local | No | URL de Ollama. Por defecto `http://localhost:11434`. `docker-compose.yml` la fija a `http://ollama:11434`. |
| `OLLAMA_MODEL` | Respaldo local | No | Modelo de Ollama. Por defecto `qwen2.5`. En Docker también es el modelo que descarga `ollama-pull`. |
| `DIRECTORIO_SALIDA` | Salida | No | Carpeta de salida. Por defecto `salida/pruebas`. |
| `OLLAMA_PORT` | Docker Compose | No | Puerto del host para el Ollama de Compose. Por defecto `11434`. |

Dónde obtener las credenciales de Cloudflare:

1. Entra a <https://dash.cloudflare.com> → **Workers & Pages** → **AI** (Workers AI).
2. Tu `ACCOUNT_ID` aparece en la URL del dashboard (`dash.cloudflare.com/<account_id>/...`).
3. Crea un **API Token** en **My Profile → API Tokens** con permisos de Workers AI.

Las variables antiguas `OPENAI_API_BASE`, `OPENAI_API_KEY` y `GOOGLE_API_KEY` no las usa el flujo actual y no son necesarias.

---

## Cambiar el modelo de lenguaje

### Ollama (respaldo local)

El modelo y la URL se configuran por variables de entorno, sin tocar código:

```dotenv
OLLAMA_MODEL=qwen2.5:14b
OLLAMA_BASE_URL=http://localhost:11434
```

Con Docker, cambia `OLLAMA_MODEL` en `.env` y vuelve a lanzar `docker compose run --rm app`: el servicio `ollama-pull` descargará el nuevo modelo automáticamente en el volumen `ollama_data`.

También puedes editar `MODELOS_RESPALDO` en `main.py` para cambiar la lista y el orden de los modelos cloud o añadir otros. CrewAI/LiteLLM exige el prefijo `ollama/` para modelos locales; `crear_llm()` lo añade solo cuando el nombre ya viene con ese prefijo en la lista.

Consejos:

- Modelos más grandes (`qwen2.5:14b`, `qwen2.5:32b`) producen mejor prosa pero requieren más RAM/VRAM y son más lentos.
- Si usas un modelo con poca capacidad de seguir formato, es más probable que el storyboard devuelva JSON inválido (ver [Solución de problemas](#solución-de-problemas)).
- Si tienes `OPENROUTER_API_KEY` o `GEMINI_API_KEY`, el flujo intentará primero esos proveedores; para forzar solo local, deja esas variables vacías en `.env`.

---

## Estructura del proyecto

```
storytelling/
├── main.py                  # Orquestador del pipeline (punto de entrada)
├── generar_video.py         # Ensambla un capítulo en MP4 (imágenes + audio con ffmpeg)
├── metadatos.json           # Definición de la historia ("única fuente de verdad")
├── requirements.txt         # Dependencias Python fijadas (pip freeze)
├── .env.example             # Plantilla de variables de entorno (sí se versiona)
├── .env                     # Credenciales reales (NO versionado)
├── .gitignore
├── .dockerignore            # Evita hornear .env, .venv y salidas en la imagen
├── Dockerfile               # Imagen Python 3.12 con todas las dependencias
├── docker-compose.yml       # Servicios app + ollama + ollama-pull y volúmenes
├── config/
│   ├── agentes.yaml         # Roles/objetivos/historias de los 4 agentes
│   └── tareas.yaml          # Descripciones y salidas esperadas de las 4 tareas
├── docs/
│   ├── DOCKER.md            # Guía específica de Docker y reproducibilidad
│   ├── main.html            # Documentación técnica de main.py
│   ├── config.html          # Documentación de config/
│   └── salida.html          # Documentación de salida/
├── salida/
│   └── pruebas/             # Salida por defecto (configurable vía DIRECTORIO_SALIDA)
│       ├── Capitulo_N.md
│       ├── Capitulo_N.mp3
│       ├── Capitulo_N_storyboard.json
│       ├── imagenes_capitulo_N/
│       ├── resumen_capitulo_N.md
│       ├── resumen_acumulado.md
│       ├── cloudflare_neuronas.json   # contador local de cuota diaria
│       └── imagenes_pendientes.json   # imágenes que no se pudieron generar
├── README.md
└── LICENSE.md
```

---

## Uso

### Con Docker (recomendado)

```bash
# Flujo completo interactivo
docker compose run --rm app

# Solo completar imágenes pendientes (sin correr los agentes)
docker compose run --rm app --solo-imagenes

# Abrir una shell dentro del contenedor de la app
docker compose run --rm --entrypoint bash app
```

`docker compose run` conecta el teclado a la terminal, así que los `input()` funcionan con normalidad. Si usas `docker compose up`, la app queda como servicio interactivo con TTY; para reanudar una ejecución o reintentar pendientes suele ser más cómodo `docker compose run --rm app`.

### En local con venv

```bash
source .venv/bin/activate
python main.py

# Solo imágenes pendientes
python main.py --solo-imagenes
```

El programa es **interactivo** (usa `input()`); ejecútalo en una terminal real, no en cron ni sin TTY. Por capítulo:

1. **FASE 1 — Escaleta.** Genera la escaleta y pregunta:
   `¿La escaleta es decente y está lista para redactar? (s/n):`
   - `s` → continúa a redacción.
   - `n` → te pide qué corregir y regenera (hasta **5 intentos**; después usa la última versión).
2. **FASE 2 — Redacción.** Escribe el capítulo completo según la escaleta aprobada.
3. **FASE 3 — Storyboard.** Genera el JSON de escenas (5–10) con prompts en inglés.
4. **Guardado.** Escribe `Capitulo_N.md`, `Capitulo_N_storyboard.json`, genera el `.mp3` y las imágenes.
5. **FASE 4 — Resumen.** Actualiza el resumen acumulado (máx. 250 palabras) para el siguiente capítulo.
6. Si ya completaste el **mínimo** de capítulos, pregunta si quieres seguir hasta el **máximo**:
   `¿Generar el capítulo X de Y? (s/n):`

### Reanudar una ejecución anterior

Con `REANUDAR = True` (valor por defecto en `main.py`), si ya existen `salida/pruebas/Capitulo_N.md` **y** `resumen_capitulo_N.md`, ese capítulo se salta y su resumen se carga como contexto. Puedes matar el proceso y relanzarlo sin perder progreso. En Docker, `./salida` está montado como volumen, así que la reanudación funciona igual entre contenedores.

### Completar solo las imágenes pendientes

Si la cuota de Cloudflare se agotó o faltaron credenciales, las imágenes quedan registradas en `imagenes_pendientes.json`. Para reintentarlas sin volver a correr los agentes:

```bash
docker compose run --rm app --solo-imagenes
# o en local:
python main.py --solo-imagenes
```

Esto muestra el estado de la cuota diaria y reintenta las pendientes (las que ya existen en disco se saltan).

### Generar el video de un capítulo

`generar_video.py` toma `Capitulo_N_storyboard.json`, las imágenes de `imagenes_capitulo_N/` y (opcionalmente) `Capitulo_N.mp3`, y produce un MP4 con efecto Ken Burns (zoom suave), fondo difuminado para adaptar las imágenes cuadradas al formato destino y audio narrado.

En local (requiere `ffmpeg`/`ffprobe`):

```bash
# Por defecto: capítulo más reciente con imágenes, formato Shorts 1080x1920
python generar_video.py

# Elegir capítulo y formato horizontal 1920x1080
python generar_video.py --capitulo 2 --orientacion horizontal

# Forzar voz por escena con Edge TTS (en vez de usar Capitulo_N.mp3)
python generar_video.py --capitulo 2 --audio escenas --voz es-MX-JorgeNeural

# Ruta de salida personalizada
python generar_video.py --capitulo 2 --salida salida/pruebas/videos/mi_video.mp4
```

En Docker:

```bash
docker compose run --rm --entrypoint python app generar_video.py --capitulo 2
docker compose run --rm --entrypoint python app generar_video.py --capitulo 2 --orientacion horizontal
```

Modos de audio:

- `--audio auto` (por defecto): usa `Capitulo_N.mp3` si existe y reparte su duración entre las escenas; si no existe, genera TTS por escena.
- `--audio capitulo`: usa la narración completa existente.
- `--audio escenas`: genera un audio con Edge TTS para cada `fragmento_texto` del storyboard (como el código de ejemplo), añade una pausa breve entre escenas y concatena.

Si falta la imagen de una escena, se reutiliza la última imagen disponible y se avisa por consola. La salida por defecto es `salida/pruebas/videos/Capitulo_N_short.mp4` (o `_horizontal.mp4`).

### Rango de capítulos

Se lee de `metadatos.json` → `historia.formato`. El código **nunca genera más capítulos que el máximo indicado**:

1. Si existen `cantidad_capitulos_min` y `cantidad_capitulos_max` (enteros explícitos), se usan directamente.
2. Si `cantidad_capitulos` es un número, se genera exactamente esa cantidad.
3. Si es texto (`"Entre 5 y 10 capítulos como máximo"`), solo se tienen en cuenta los números asociados a la palabra «capítulo(s)», para no confundirlos con la duración. Se obtiene mínimo 5 y máximo 10.
4. Sin datos válidos se usa 5–10 como respaldo.

El bucle recorre de 1 a `max_cap` y, si `min_cap < max_cap`, pregunta si continuar a partir del capítulo siguiente al mínimo. Si `min_cap == max_cap`, genera exactamente ese número sin preguntar. Los capítulos ya existentes se saltan con `REANUDAR = True`.

---

## Archivos de salida

Todo se escribe en `DIRECTORIO_SALIDA` (por defecto `salida/pruebas`). En Docker esa carpeta se monta desde `./salida` del host. Contenido por capítulo `N`:

| Archivo | Descripción |
|---|---|
| `Capitulo_N.md` | Texto del capítulo (prosa + título como encabezado). |
| `Capitulo_N_storyboard.json` | Lista de escenas con `numero_escena`, `fragmento_texto`, `descripcion_visual`, `personajes_en_escena`, `prompt_ingles`. |
| `Capitulo_N.mp3` | Narración con Edge TTS (voz `es-MX-JorgeNeural` por defecto). |
| `imagenes_capitulo_N/escena_M.jpg` | Imagen de la escena M (FLUX.1 schnell). |
| `resumen_capitulo_N.md` | Resumen acumulado justo después del capítulo N. |
| `resumen_acumulado.md` | Copia del último resumen (siempre el vigente). |

Archivos de control:

| Archivo | Descripción |
|---|---|
| `cloudflare_neuronas.json` | Contador local de neuronas consumidas en el día UTC. Se reinicia solo al cambiar la fecha. |
| `imagenes_pendientes.json` | Cola de imágenes que no se pudieron generar (cuota, credenciales o errores). Se procesa automáticamente al inicio de cada ejecución y con `--solo-imagenes`. |

---

## Cuota gratuita de imágenes (Cloudflare)

El modelo usado es `@cf/black-forest-labs/flux-1-schnell`. La cuota gratuita de Workers AI es de **10 000 neuronas/día** y se reinicia a las **00:00 UTC** (19:00 hora de Colombia).

El script lleva un control defensivo:

- Estimación de coste por imagen según la tarifa publicada (4 teselas de 512×512 × 4,80 + 4 pasos × 9,60 ≈ **57,6 neuronas/imagen**).
- Reserva de **200 neuronas** de seguridad (`RESERVA_NEURONAS`).
- Si el contador local indica que se agotaría la cuota, **no llama a la API**: la imagen queda pendiente.
- Si Cloudflare responde `429` con código `3036` ("daily free allocation"), marca el día como agotado y deja de intentar hasta el reinicio.
- Tras **3 errores seguidos** (no de cuota/credenciales), detiene el lote y deja el resto pendiente.
- Al terminar, imprime cuántas imágenes siguen pendientes y cómo completarlas.

Nada de esto bloquea el resto del pipeline: si las imágenes no se pueden generar, el texto, el audio y los resúmenes se producen igualmente.

Si necesitas más capacidad, Cloudflare ofrece planes de pago en Workers AI.

---

## Personalización

Todas las "perillas" están en `main.py`, en `config/` o en variables de entorno:

| Qué | Dónde | Valor actual |
|---|---|---|
| Carpeta de salida | `DIRECTORIO_SALIDA` (env) | `salida/pruebas` |
| URL de Ollama | `OLLAMA_BASE_URL` (env) | `http://localhost:11434` (Docker: `http://ollama:11434`) |
| Modelo de Ollama | `OLLAMA_MODEL` (env) | `qwen2.5` |
| Cadena de modelos LLM | `MODELOS_RESPALDO` en `main.py` | OpenRouter → Gemini → Ollama |
| Reanudar capítulos | `REANUDAR` | `True` |
| Intentos de escaleta | `MAX_INTENTOS_ESCALETA` | `5` |
| Límite del resumen | `PALABRAS_MAX_RESUMEN` | `250` palabras |
| Voz de Edge TTS | `generar_audio_capitulo()` → `voz` | `es-MX-JorgeNeural` (`es-MX-DaliaNeural` para voz femenina) |
| Modelo de imágenes | `MODELO_IMAGEN` | `@cf/black-forest-labs/flux-1-schnell` |
| Pasos de FLUX | `PASOS_IMAGEN` | `4` (máx. 8) |
| Límite diario | `LIMITE_NEURONAS_DIA` | `10_000` |
| Reserva de seguridad | `RESERVA_NEURONAS` | `200` |
| Pausa entre imágenes | `PAUSA_ENTRE_IMAGENES` | `1` s |
| Agentes y tareas | `config/agentes.yaml`, `config/tareas.yaml` | ver esos archivos |

**Para escribir otra historia**, reemplaza `metadatos.json`. En Docker se monta desde el host (`./metadatos.json`), así que basta con editar el archivo y relanzar sin reconstruir la imagen. Campos relevantes (ejemplo abreviado):

```json
{
  "historia": {
    "titulo_sugerido": "…",
    "formato": {
      "tipo_narrativo": "Serie de historias cortas autoconclusivas para YouTube Shorts",
      "duracion": "Máximo 1 minuto por capítulo",
      "cantidad_capitulos": "Entre 5 y 10 capítulos como máximo",
      "cantidad_capitulos_min": 5,
      "cantidad_capitulos_max": 10,
      "promedio_palabras_por_capitulo": 140
    },
    "tema": { "idea_central": "…" },
    "narrador": { "tipo": "…", "estilo_voz": "…" },
    "contexto": { "espacio": {…}, "tiempo": {…} },
    "personajes": [ … ],
    "conflicto": { "problematica_principal": "…" },
    "trama_tipo_por_capitulo": { "inicio": "…", "desarrollo": "…", "climax": "…", "desenlace": "…" }
  }
}
```

El `¿La escaleta es decente…?` y el `¿Generar el capítulo…?` son los únicos puntos interactivos; el resto es automático.

---

## Solución de problemas

| Síntoma | Causa probable | Solución |
|---|---|---|
| `Connection refused` / CrewAI no conecta con Ollama | Ollama no está corriendo o la URL no es correcta | En local: `ollama serve` y verifica `curl http://localhost:11434/api/tags`. En Docker: `docker compose ps` y `docker compose logs ollama`; `OLLAMA_BASE_URL` debe ser `http://ollama:11434`. |
| `model 'qwen2.5' not found` | Modelo no descargado | En Docker: `docker compose run --rm ollama-pull` o `docker compose exec ollama ollama pull qwen2.5`. En local: `ollama pull qwen2.5`. |
| El LLM responde muy lento o se queda colgado | Modelo demasiado grande para tu hardware | Usa una variante menor (`OLLAMA_MODEL=qwen2.5:7b` o `:3b`) o configura una clave cloud (`OPENROUTER_API_KEY`/`GEMINI_API_KEY`). |
| La app falla al arrancar pidiendo `OPENROUTER_API_KEY` | Versión antigua de `main.py` sin fallback al arranque | Actualiza el código: si no hay clave, debe inicializarse directamente con Ollama (`MODELO_INICIAL`). |
| `KeyError: Falta '...' en config/...` | YAML editado sin alguna clave requerida | Restaura la clave o revisa la sintaxis YAML. |
| Storyboard devuelve algo que no es JSON / `ValueError: No se encontró una lista JSON…` | El modelo no respetó el formato | Reintenta (la tarea se regenera al relanzar), prueba un modelo más capaz, o ajusta `generar_storyboard_task` en `config/tareas.yaml`. Las imágenes de ese capítulo simplemente quedarán pendientes. |
| `⛔ Cuota diaria de Cloudflare agotada` | Se superó la asignación gratuita | Espera al reinicio (00:00 UTC) y ejecuta `docker compose run --rm app --solo-imagenes` (o `python main.py --solo-imagenes`). |
| `🔑 Cloudflare rechazó las credenciales` | Token/Account ID incorrectos o sin permiso | Revisa `.env`; el token necesita permiso Workers AI. |
| El audio no se genera (`⚠️ No se pudo generar el audio…`) | Sin internet o Edge TTS caído | El resto del capítulo se guarda igualmente; reintenta con conexión. La voz `es-MX-JorgeNeural` está en `generar_audio_capitulo()`. |
| El proceso "se cuelga" al terminar un capítulo | Está esperando tu respuesta `s/n` | Responde por teclado; es un flujo interactivo. En Docker usa `docker compose run --rm app` (con TTY), no `docker compose up -d`. |
| Un capítulo se regenera entero pese a que existía | Falta `resumen_capitulo_N.md` (el script exige **ambos** archivos) | Conserva también el resumen, o pon `REANUDAR = False` si quieres forzar regeneración. |
| Docker: `port 11434 already in use` | Otro Ollama/servicio usa ese puerto en el host | Añade `OLLAMA_PORT=11435` a `.env` o detén el servicio del host. |
| Docker: no se pueden escribir archivos en `salida/` | UID/GID del contenedor no coincide con el tuyo | Ejecuta con `UID=$(id -u) GID=$(id -g) docker compose run --rm app` o revisa permisos de `salida/`. |
| Docker: falla la descarga del modelo | Sin internet, poco disco o modelo inexistente | Revisa `docker compose logs ollama-pull`; verifica `OLLAMA_MODEL` y espacio libre (`docker system df`). |

Más problemas específicos de Docker en [docs/DOCKER.md](docs/DOCKER.md).

---

## Notas de seguridad

- `.env` está en `.gitignore` y en `.dockerignore`: no se versiona ni se copia dentro de la imagen. **No lo subas nunca** ni compartas su contenido.
- Si alguna clave llegó a exponerse (capturas, commits, logs), **revoca y rota** los tokens afectados (Cloudflare, OpenRouter, Gemini).
- `metadatos.json`, `salida/` y `resumen_acumulado.md` pueden contener contenido personal/narrativo tuyo; revísalos antes de publicarlos.
- El pipeline llama a proveedores LLM cloud (si hay claves), a **Edge TTS** (Microsoft) y a **Cloudflare Workers AI**: los textos/prompts que envías salen de tu máquina. Si dejas las claves cloud vacías, el LLM (Ollama) y los archivos generados permanecen en local.
- La imagen Docker no incluye credenciales; se pasan en tiempo de ejecución mediante `env_file: .env`.

---

## Alcance y trabajo futuro

Implementado hoy:

- Generación completa del guion por capítulos con aprobación humana de la escaleta.
- Contexto acumulado entre capítulos (anti-repetición).
- Narración TTS (`.mp3`) y storyboard JSON por capítulo.
- Generación de imágenes con control de cuota diaria y reanudación de pendientes.
- Empaquetado reproducible con Docker (app + Ollama + descarga automática de modelo).
- Ensamblaje básico del vídeo MP4 por capítulo con `generar_video.py` (Shorts 9:16 o 16:9, zoom suave, audio existente o TTS por escena).

Pendiente / ideas (ver documentación en `docs/`):

- Integrar `generar_video.py` como fase automática del pipeline y añadir subtítulos/recortes dinámicos.
- Pasos futuros del diagrama de diseño: publicación y flujo de «episodios» completos.
- Migración opcional a un modelo cloud más potente para el escritor, manteniendo el resto local.

---

## Licencia

MIT. Ver [LICENSE.md](LICENSE.md).
