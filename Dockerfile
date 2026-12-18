# syntax=docker/dockerfile:1
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# ffmpeg se usa para ensamblar los videos con generar_video.py.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Instalar dependencias primero para aprovechar la caché de capas.
# Todas las dependencias de requirements.txt tienen wheels para Python 3.12/Linux.
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir -r requirements.txt

# Copiar el proyecto (sin .env, .venv ni salida gracias a .dockerignore).
COPY . .

# Usuario sin privilegios. En docker-compose se puede sobrescribir con
# user: "${UID}:${GID}" para que los archivos de salida pertenezcan al usuario host.
RUN useradd --create-home --uid 1000 app \
    && chown -R app:app /app
USER app

ENTRYPOINT ["python", "main.py"]
