# Storytelling Asistido con IA

Pipeline local (y gratuito en su mayor parte) para **generar historias narradas por capítulos** a partir de unos metadatos en JSON, usando **CrewAI** + **Ollama** como modelos de lenguaje, **Edge TTS** para convertir el texto en audio y **Cloudflare Workers AI** para generar las imágenes del storyboard.

El flujo toma una idea de historia definida en `metadatos.json` y produce, por cada capítulo:

- `Capitulo_N.md` — el texto redactado del capítulo.
- `Capitulo_N_storyboard.json` — 5 a 10 escenas con prompts en inglés para generación de imágenes.
- `Capitulo_N.mp3` — el capítulo narrado con voz neuronal (Edge TTS).
- `imagenes_capitulo_N/` — una imagen por escena (FLUX.1 schnell vía Cloudflare Workers AI).
- `resumen_capitulo_N.md` / `resumen_acumulado.md` — contexto acumulado para mantener la coherencia y evitar repetir situaciones entre capítulos.

> Nota: las carpetas `entregables/` y `ultimo_entregable/` no forman parte del proyecto y quedan fuera de esta documentación.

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

- **`main.py`** — orquestador. Define los constantes globales, los clientes LLM de Ollama y el flujo completo de fases.
- **`config/agentes.yaml`** — definición de los 4 agentes (rol, objetivo, historia).
- **`config/tareas.yaml`** — definición de las 4 tareas (descripción, salida esperada).
- **`metadatos.json`** — "biblia" de la historia: género, tono, narrador, personajes, espacio, tiempo, conflicto, formato y extensión.
- **CrewAI** ejecuta cada fase como un `Crew` secuencial de un solo agente.

Los agentes son:

| Agente | Clave en YAML | Tarea |
|---|---|---|
| Arquitecto de Historias | `guionista_estructurador` | Escaleta técnica del capítulo |
| Escritor Creativo | `escritor_creativo_capitulos` | Prosa final del capítulo |
| Director de Arte / Storyboard | `director_storyboard` | Lista JSON de escenas con prompts en inglés |
| Editor de Continuidad | `resumidor_contexto` | Resumen acumulado (contexto del siguiente capítulo) |

Reglas de negocio importantes (definidas en `Documentacion.md` y en el código):

- **No se inicia un capítulo nuevo sin terminar el anterior.**
- Entre capítulos se inyecta el **resumen acumulado** como `CONTEXTO PREVIO` para mantener voz y coherencia y evitar repetir situaciones, remates y chistes.
- Pasado el mínimo de capítulos, el programa pregunta si se desea continuar hasta el máximo.
- Si el capítulo y su resumen ya existen en disco, se **saltan** (reanudación automática, controlada por `REANUDAR = True`).

---

## Requisitos previos

| Requisito | Detalle |
|---|---|
| **Sistema operativo** | Linux (desarrollado y probado ahí); debería funcionar en macOS/Windows con ajustes menores. |
| **Python** | 3.12 recomendado (hay un `.venv3.12` con 3.12.15). Otros 3.x recientes pueden funcionar si las dependencias tienen wheels. |
| **Ollama** | Instalado y en ejecución (`http://localhost:11434`). Ver abajo. |
| **Modelo local `qwen2.5`** | `ollama pull qwen2.5`. Si quieres usar **otro modelo local**, instálalo con Ollama y cambia la línea correspondiente en `main.py` (ver [Cambiar el modelo de lenguaje](#cambiar-el-modelo-de-lenguaje)). |
| **Conexión a internet** | Necesaria para Edge TTS (servicio de Microsoft) y para Cloudflare Workers AI. El LLM en sí es 100 % local. |
| **Cuenta de Cloudflare** | Opcional pero recomendada para las imágenes: Workers AI tiene una cuota gratuita diaria (ver [Cuota gratuita](#cuota-gratuita-de-imágenes-cloudflare)). Sin credenciales, las imágenes quedan "pendientes" y el resto del pipeline funciona igual. |

---

## Instalación

### 1. Instalar Ollama y el modelo

**Linux:**

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

**macOS / Windows:** descargar el instalador desde <https://ollama.com/download>.

Luego, descarga el modelo por defecto del proyecto:

```bash
ollama pull qwen2.5
ollama list        # verifica que qwen2.5 aparece
```

> Ollama suele ejecutarse como servicio y escucha en `http://localhost:11434`. Si no responde, arráncalo con `ollama serve` en otra terminal.

### 2. Clonar e instalar dependencias

```bash
python3.12 -m venv .venv
source .venv/bin/activate      # Linux/macOS
# .venv\Scripts\activate       # Windows

python -m pip install --upgrade pip
pip install -r requirements.txt
```

> `requirements.txt` es un `pip freeze` completo (CrewAI, ChromaDB, LangChain, etc.) y su instalación puede tardar varios minutos.

### 3. Crear el archivo `.env`

El repositorio **no** incluye `.env` (está en `.gitignore`). Créalo en la raíz con este contenido, reemplazando los valores:

```dotenv
# Cloudflare Workers AI (generación de imágenes con FLUX.1 schnell)
CLOUDFLARE_ACCOUNT_ID=tu_account_id
CLOUDFLARE_API_TOKEN=tu_api_token

# Compatibilidad / no usados por el flujo actual de main.py
OPENAI_API_BASE=http://localhost:11434/v1
OPENAI_API_KEY=ollama
GOOGLE_API_KEY=tu_google_api_key
```

Solo `CLOUDFLARE_ACCOUNT_ID` y `CLOUDFLARE_API_TOKEN` son leídos por el código (si faltan, las imágenes quedan pendientes; todo lo demás funciona).

Dónde obtener las credenciales de Cloudflare:

1. Entra a <https://dash.cloudflare.com> → **Workers & Pages** → **AI** (Workers AI).
2. Tu `ACCOUNT_ID` aparece en la URL del dashboard (`dash.cloudflare.com/<account_id>/...`).
3. Crea un **API Token** en **My Profile → API Tokens** con permisos de Workers AI (o usa `Workers AI: Edit`).

### 4. Verificación rápida

```bash
ollama list                     # qwen2.5 debe aparecer
python -c "import main"         # no debe lanzar errores de importación
```

---

## Configuración (.env)

| Variable | Usada por | Obligatoria | Descripción |
|---|---|---|---|
| `CLOUDFLARE_ACCOUNT_ID` | Generación de imágenes | Solo para imágenes | ID de la cuenta de Cloudflare. |
| `CLOUDFLARE_API_TOKEN` | Generación de imágenes | Solo para imágenes | Token con permiso Workers AI. |
| `OPENAI_API_BASE` | — | No | Compatibilidad; apunta al endpoint OpenAI-compatible de Ollama (`http://localhost:11434/v1`). |
| `OPENAI_API_KEY` | — | No | Compatibilidad; Ollama ignora el valor (se usa `ollama` por convención). |
| `GOOGLE_API_KEY` | — | No | Compatibilidad con dependencias de LangChain/Google; no la usa el flujo actual. |

`.env` está en `.gitignore` y **nunca** debe subirse al repositorio.

---

## Cambiar el modelo de lenguaje

El proyecto usa `qwen2.5` para **las cuatro** etapas. La elección está en `main.py`, cerca de la parte superior:

```python
llm_estructurador = LLM(model="ollama/qwen2.5", base_url="http://localhost:11434")
llm_escritor      = LLM(model="ollama/qwen2.5", base_url="http://localhost:11434")
llm_storyboarder  = LLM(model="ollama/qwen2.5", base_url="http://localhost:11434")
llm_resumidor     = LLM(model="ollama/qwen2.5", base_url="http://localhost:11434")
```

Para usar **otro modelo local servido por Ollama**:

1. Instálalo: `ollama pull <modelo>` (por ejemplo `ollama pull qwen2.5:14b`, `ollama pull llama3.1`, `ollama pull mistral`).
2. Edita las cuatro líneas en `main.py` cambiando el nombre tras el prefijo `ollama/`:

   ```python
   llm_escritor = LLM(model="ollama/qwen2.5:14b", base_url="http://localhost:11434")
   ```

   > CrewAI/LiteLLM exige el prefijo `ollama/`; sin él, el modelo no se enruta a tu instancia local.

3. Si tu Ollama escucha en otro host/puerto, cambia también `base_url`.

Consejos:

- Modelos más grandes (p. ej. `qwen2.5:14b` o `qwen2.5:32b`) producen mejor prosa y storyboards más fiables, pero requieren más RAM/VRAM y son más lentos.
- Si cambias a un modelo con menos capacidad de seguir formato, es más probable que el **storyboard** devuelva JSON inválido (ver [Solución de problemas](#solución-de-problemas)).
- Puedes usar modelos distintos por etapa si lo deseas (p. ej. un modelo grande para el escritor y uno pequeño para el resumidor); basta con editar el `LLM` correspondiente.

`main_bk.py` es una copia/versión anterior de `main.py` y no forma parte del flujo; puedes ignorarlo o borrarlo.

---

## Estructura del proyecto

```
storytelling/
├── main.py                  # Orquestador del pipeline (punto de entrada)
├── main_bk.py               # Versión anterior de main.py (no se usa)
├── metadatos.json           # Definición de la historia (la "única fuente de verdad")
├── requirements.txt         # Dependencias (pip freeze)
├── Documentacion.md         # Documento de diseño del flujo completo
├── .env                     # Credenciales (NO versionado, ver .gitignore)
├── .gitignore
├── config/
│   ├── agentes.yaml         # Roles/objetivos/historias de los 4 agentes
│   └── tareas.yaml          # Descripciones y salidas esperadas de las 4 tareas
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
└── README.md
```

---

## Uso

### Ejecución normal

```bash
source .venv/bin/activate
python main.py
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

Con `REANUDAR = True` (valor por defecto en `main.py`), si ya existen `salida/pruebas/Capitulo_N.md` **y** `resumen_capitulo_N.md`, ese capítulo se salta y su resumen se carga como contexto. Puedes matar el proceso y relanzarlo sin perder progreso.

### Completar solo las imágenes pendientes

Si la cuota de Cloudflare se agotó o faltaron credenciales, las imágenes quedan registradas en `imagenes_pendientes.json`. Para reintentarlas sin volver a correr los agentes:

```bash
python main.py --solo-imagenes
```

Esto muestra el estado de la cuota diaria y reintenta las pendientes (las que ya existen en disco se saltan).

### Rango de capítulos

Se lee de `metadatos.json` → `historia.formato.cantidad_capitulos`. El código extrae los números con una expresión regular (`"Entre 5 y 10 capítulos como máximo"` → mínimo 5, máximo 10). Si no encuentra dos números, asume 5 y 10. Con un solo número, fija mínimo = máximo = ese número.

---

## Archivos de salida

Todo se escribe en `DIRECTORIO_SALIDA` (por defecto `salida/pruebas`, relativo al directorio de trabajo). Contenido por capítulo `N`:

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

Todas las "perillas" están en `main.py` o en `config/`:

| Qué | Dónde | Valor actual |
|---|---|---|
| Carpeta de salida | `DIRECTORIO_SALIDA` | `salida/pruebas` |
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

**Para escribir otra historia**, reemplaza `metadatos.json`. Campos relevantes (ejemplo abreviado):

```json
{
  "historia": {
    "titulo_sugerido": "…",
    "formato": {
      "tipo_narrativo": "Historia continua | Antología autoconclusiva",
      "cantidad_capitulos": "Entre 5 y 10 capítulos como máximo",
      "promedio_palabras_por_capitulo": 2000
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
| `Connection refused` / CrewAI no conecta con Ollama | Ollama no está corriendo | `ollama serve` o reinicia el servicio; verifica con `curl http://localhost:11434/api/tags`. |
| `model 'qwen2.5' not found` | Modelo no descargado | `ollama pull qwen2.5`. |
| El LLM responde muy lento o se queda colgado | Modelo demasiado grande para tu hardware | Usa una variante menor (`ollama pull qwen2.5:7b` o `:3b`) y actualiza el nombre en `main.py`. |
| `KeyError: Falta '...' en config/...` | YAML editado sin alguna clave requerida | Restaura la clave o deja que el código use el valor por defecto (solo si existe `defecto`); revisa la sintaxis YAML. |
| Storyboard devuelve algo que no es JSON / `ValueError: No se encontró una lista JSON…` | El modelo no respetó el formato | Reintenta (la tarea se regenera al relanzar), prueba un modelo más capaz, o ajusta `generar_storyboard_task` en `config/tareas.yaml`. Las imágenes de ese capítulo simplemente quedarán pendientes. |
| `⛔ Cuota diaria de Cloudflare agotada` | Se superó la asignación gratuita | Espera al reinicio (00:00 UTC) y ejecuta `python main.py --solo-imagenes`. |
| `🔑 Cloudflare rechazó las credenciales` | Token/Account ID incorrectos o sin permiso | Revisa `.env`; el token necesita permiso Workers AI. |
| El audio no se genera (`⚠️ No se pudo generar el audio…`) | Sin internet o Edge TTS caído | El resto del capítulo se guarda igualmente; reintenta con conexión. La voz `es-MX-JorgeNeural` está en `generar_audio_capitulo()`. |
| El proceso "se cuelga" al terminar un capítulo | Está esperando tu respuesta `s/n` | Responde por teclado; es un flujo interactivo. |
| Un capítulo se regenera entero pese a que existía | Falta `resumen_capitulo_N.md` (el script exige **ambos** archivos) | Conserva también el resumen, o pon `REANUDAR = False` si quieres forzar regeneración. |

---

## Notas de seguridad

- `.env` está en `.gitignore` y no se versiona. **No lo subas nunca** ni compartas su contenido.
- Si alguna clave llegó a exponerse (capturas, commits, logs), **revoca y rota** los tokens afectados (Cloudflare, Google).
- `metadatos.json`, `salida/` y `resumen_acumulado.md` pueden contener contenido personal/narrativo tuyo; revísalos antes de publicarlos.
- El pipeline llama a **Edge TTS** (Microsoft) y **Cloudflare Workers AI**: los textos/prompts que envías salen de tu máquina. El LLM (Ollama) y los archivos generados permanecen en local.

---

## Alcance y trabajo futuro

Implementado hoy:

- Generación completa del guion por capítulos con aprobación humana de la escaleta.
- Contexto acumulado entre capítulos (anti-repetición).
- Narración TTS (`.mp3`) y storyboard JSON por capítulo.
- Generación de imágenes con control de cuota diaria y reanudación de pendientes.

Pendiente / ideas (ver `Documentacion.md`):

- Ensamblaje automático del vídeo final (imágenes + narración + cortes) para YouTube — por ahora se hace a mano.
- Pasos futuros del diagrama de diseño: composición final de vídeo, publicación y flujo de «episodios» completos.
- Migración opcional a un modelo cloud más potente para el escritor, manteniendo el resto local.

---

## Licencia

Proyecto personal/educativo; sin licencia explícita todavía. Si planeas publicarlo, añade una (p. ej. MIT).
