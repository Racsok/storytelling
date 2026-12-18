# Ejecución con Docker

Guía específica para ejecutar el proyecto de forma reproducible con Docker, sin instalar Python, dependencias ni Ollama en el host.

## Qué incluye el empaquetado

| Archivo | Función |
|---|---|
| `Dockerfile` | Imagen `python:3.12-slim` con las dependencias fijadas de `requirements.txt`. Ejecuta `python main.py` como usuario sin privilegios (`app`, UID 1000). |
| `docker-compose.yml` | Orquesta tres servicios: `ollama` (servidor de modelos), `ollama-pull` (descarga el modelo una vez) y `app` (pipeline). Define volúmenes para persistir el modelo y las salidas. |
| `.dockerignore` | Excluye `.env`, `.venv*`, `.git/`, `salida/` y documentación para que no se copien en la imagen. |
| `.env.example` | Plantilla de variables de entorno versionada (sin credenciales reales). |

Servicios de Compose:

```
┌──────────────────────────── docker compose ────────────────────────────┐
│                                                                        │
│  ollama-pull ──(pull qwen2.5)──► ollama ◄── HTTP :11434 ── app         │
│                                  │                         │           │
│                                  ▼                         ▼           │
│                            volumen ollama_data       ./salida (host)   │
│                                                      ./config (ro)     │
│                                                      ./metadatos.json  │
└────────────────────────────────────────────────────────────────────────┘
```

- `app` no incluye `.env` en la imagen: las variables se inyectan en ejecución con `env_file: .env`.
- `OLLAMA_BASE_URL` se sobrescribe en Compose a `http://ollama:11434`.
- `./salida` se monta en `/app/salida` para que todo lo generado quede en el host.
- `./config` y `./metadatos.json` se montan en solo lectura para poder cambiar la historia o los agentes sin reconstruir la imagen.

## Requisitos

- Docker Engine 24+ con el plugin `docker compose` (o Docker Desktop).
- ~8 GB de RAM libre recomendados para `qwen2.5` (7B) en CPU.
- ~3 GB de disco para la imagen de la app + ~5 GB para la imagen/modelo de Ollama + espacio para salidas.
- Conexión a internet la primera vez (descarga de imágenes y modelo).

## Inicio rápido

Desde la raíz del repositorio:

```bash
cp .env.example .env
mkdir -p salida/pruebas

# Flujo completo (interactivo)
docker compose run --rm app
```

La primera ejecución puede tardar varios minutos:

1. Construye la imagen `storytelling:latest` (instala `requirements.txt`).
2. Descarga `ollama/ollama:latest`.
3. Arranca `ollama` y `ollama-pull` descarga `qwen2.5` (~4,7 GB) en el volumen `ollama_data`.
4. Arranca `app` con TTY y stdin conectados.

Las siguientes ejecuciones reutilizan la imagen, la caché de capas y el modelo descargado.

> El pipeline es interactivo (pide confirmaciones `s/n`). Usa `docker compose run --rm app` en una terminal real, no en segundo plano.

## Comandos frecuentes

```bash
# Reconstruir la imagen tras cambiar requirements.txt o el código
docker compose build app
docker compose run --rm app

# Solo completar imágenes pendientes (no ejecuta agentes)
docker compose run --rm app --solo-imagenes

# Ver estado y logs
docker compose ps
docker compose logs -f ollama
docker compose logs ollama-pull

# Abrir una shell en el contenedor de la app
docker compose run --rm --entrypoint bash app

# Ver el modelo descargado en Ollama
docker compose exec ollama ollama list

# Descargar otro modelo manualmente
docker compose exec ollama ollama pull qwen2.5:14b

# Detener servicios (conserva el modelo en el volumen)
docker compose down

# Detener y borrar también el modelo descargado y la caché de Ollama
docker compose down -v

# Limpiar imágenes construidas
docker rmi storytelling:latest
```

## Generar video desde Docker

La imagen incluye `ffmpeg` y `ffprobe`, y `./salida` está montado en `/app/salida`, así que `generar_video.py` puede leer los entregables y escribir el MP4 directamente en el host:

```bash
# Video Shorts 1080x1920 del capítulo indicado (o el más reciente con imágenes)
docker compose run --rm --entrypoint python app generar_video.py --capitulo 2

# Video horizontal 1920x1080
docker compose run --rm --entrypoint python app generar_video.py --capitulo 2 --orientacion horizontal

# Forzar TTS por escena con Edge TTS en lugar de usar Capitulo_2.mp3
docker compose run --rm --entrypoint python app generar_video.py --capitulo 2 --audio escenas
```

La salida queda en `salida/pruebas/videos/Capitulo_N_short.mp4` (o `_horizontal.mp4`). Si el código o el `Dockerfile` cambiaron después de tu última construcción, ejecuta antes `docker compose build app`.

## Configuración de variables

Las variables se leen de `.env` en la raíz (Compose lo usa además para interpolar `${...}`):

| Variable | Uso en Docker |
|---|---|
| `OPENROUTER_API_KEY` | Opcional. Si falta, `main.py` arranca directamente con Ollama. |
| `GEMINI_API_KEY` | Opcional. |
| `CLOUDFLARE_ACCOUNT_ID` / `CLOUDFLARE_API_TOKEN` | Opcionales. Sin ellas las imágenes quedan pendientes. |
| `OLLAMA_MODEL` | Modelo que descarga `ollama-pull` y usa la app. Por defecto `qwen2.5`. |
| `OLLAMA_PORT` | Puerto del host mapeado al Ollama del contenedor. Por defecto `11434`. |
| `OLLAMA_BASE_URL` | Compose lo fija a `http://ollama:11434`; no hace falta cambiarlo para el flujo normal. |
| `DIRECTORIO_SALIDA` | Por defecto `salida/pruebas` (dentro del volumen `/app/salida`). |

Cambiar de modelo:

```bash
# .env
OLLAMA_MODEL=qwen2.5:14b
```

y volver a ejecutar `docker compose run --rm app`; `ollama-pull` descargará el nuevo modelo.

Si el puerto 11434 del host está ocupado:

```bash
# .env
OLLAMA_PORT=11435
```

## Usar el Ollama del host en lugar del contenedor (opcional)

Si ya tienes Ollama corriendo en el host y prefieres no duplicarlo, crea un `docker-compose.override.yml`:

```yaml
services:
  app:
    depends_on: {}
    environment:
      OLLAMA_BASE_URL: http://host.docker.internal:11434
    extra_hosts:
      - "host.docker.internal:host-gateway"
```

y ejecuta `docker compose up app` (en Linux el host debe escuchar en una interfaz accesible por Docker, no solo en `127.0.0.1`). El flujo por defecto con el contenedor de Ollama es el recomendado para reproducibilidad.

## GPU NVIDIA (opcional)

El contenedor de Ollama puede usar GPU si el host tiene drivers NVIDIA y el NVIDIA Container Toolkit. Descomenta el bloque `deploy` del servicio `ollama` en `docker-compose.yml`:

```yaml
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
```

Comprueba que Docker ve la GPU con `docker run --rm --gpus all nvidia/cuda:12.4.0-base-ubuntu22.04 nvidia-smi` y luego relanza `docker compose run --rm app`. Sin GPU funciona igual en CPU, solo más lento.

## Permisos de archivos

En `docker-compose.yml` la app se ejecuta con:

```yaml
user: "${UID:-1000}:${GID:-1000}"
```

En la mayoría de sistemas Linux el usuario del host es UID/GID 1000 y los archivos creados en `./salida` te pertenecen. Si tu usuario tiene otro UID/GID, ejecuta:

```bash
UID=$(id -u) GID=$(id -g) docker compose run --rm app
```

o exporta `UID` y `GID` en tu shell antes de lanzar Compose. Si aparecen archivos propiedad de `root`, corrige con:

```bash
sudo chown -R "$(id -u):$(id -g)" salida
```

## Reproducibilidad

Qué garantiza el empaquetado:

- **Dependencias Python fijadas** en `requirements.txt` (`pip freeze`, versiones exactas) y Python 3.12 en la imagen.
- **Mismo entorno en cualquier host**: no depende del `.venv` local ni de librerías del sistema.
- **Secretos fuera de la imagen**: `.dockerignore` excluye `.env`; las variables se pasan en ejecución.
- **Persistencia separada del contenedor**: `./salida`, `./config`, `./metadatos.json` y el volumen `ollama_data` sobreviven a reconstrucciones.
- **Reanudación**: si `Capitulo_N.md` y `resumen_capitulo_N.md` existen en `./salida`, el capítulo se salta igual que en local.
- **Sin claves cloud**: `main.py` usa directamente Ollama como modelo inicial; el pipeline arranca sin `OPENROUTER_API_KEY` ni `GEMINI_API_KEY`. Edge TTS y Cloudflare sí requieren red (Cloudflare además es opcional).

Límites a tener en cuenta si necesitas reproducibilidad estricta:

- La imagen de Ollama usa `ollama/ollama:latest` y el modelo `qwen2.5` es un tag mutable. Para congelar versiones, fija una etiqueta/digest concreta en `docker-compose.yml` (por ejemplo `ollama/ollama:<versión>`) y un tag de modelo concreto.
- Los proveedores LLM cloud (`openrouter/free`, Gemini) y los servicios externos (Edge TTS, Cloudflare) pueden cambiar con el tiempo y no son deterministas. Para un flujo 100 % local, deja las claves cloud vacías en `.env`.
- Las imágenes generadas por FLUX y la prosa del LLM no son deterministas incluso con el mismo modelo.

## Resolución de problemas

| Síntoma | Causa / solución |
|---|---|
| `port 11434 already in use` | Otro proceso usa el puerto. Define `OLLAMA_PORT=11435` en `.env` o detén el Ollama del host. |
| `ollama-pull` falla o se queda descargando | Revisa `docker compose logs ollama-pull`; verifica conexión, espacio (`docker system df`) y que `OLLAMA_MODEL` existe en Ollama. |
| La app termina con error de conexión a Ollama | Verifica `docker compose ps` (servicio `ollama` healthy) y que `OLLAMA_BASE_URL=http://ollama:11434` esté en `docker-compose.yml`. |
| `Permission denied` al escribir en `/app/salida` | Ajusta `UID`/`GID` al usuario host (ver [Permisos de archivos](#permisos-de-archivos)) o revisa permisos de `./salida`. |
| `env file .env not found` | Crea `.env` con `cp .env.example .env`. |
| Error pidiendo `OPENROUTER_API_KEY` al arrancar | Usa la versión actual de `main.py` (si no hay clave, arranca con Ollama) o define la clave en `.env`. |
| Quiero empezar de cero con la app | `docker compose down -v && docker rmi storytelling:latest` y conserva o borra `./salida` según prefieras. |
| No se generan imágenes | Revisa `CLOUDFLARE_ACCOUNT_ID` y `CLOUDFLARE_API_TOKEN` en `.env`; sin ellos las imágenes quedan en `salida/pruebas/imagenes_pendientes.json` y se pueden reintentar con `--solo-imagenes`. |

## Seguridad

- Nunca subas `.env` al repositorio (`git status` antes de commitear).
- La imagen se construye sin `.env`; comprueba con `docker run --rm --entrypoint sh storytelling:latest -c 'ls -a /app'` que no aparezca.
- Si una credencial se filtró, revócala y rótala.
