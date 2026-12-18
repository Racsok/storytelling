import os
import yaml
import edge_tts
import asyncio
import re
import json
import sys
import time
import base64
import requests
from datetime import datetime, timezone
from pathlib import Path
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process, LLM

# Cargar variables de entorno desde el archivo .env
load_dotenv()

# ---------- Configuración general ----------
# Configurables por variables de entorno (útil en Docker o al cambiar de máquina).
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5")
RUTA_METADATOS = Path("metadatos.json")
DIRECTORIO_SALIDA = Path(os.getenv("DIRECTORIO_SALIDA", "salida/pruebas"))
MAX_INTENTOS_ESCALETA = 5
PALABRAS_MAX_RESUMEN = 250   # tamaño máximo del resumen acumulado (para no inflar el contexto)
REANUDAR = True              # si ya existen Capitulo_N.md y resumen_capitulo_N.md, se salta ese capítulo

# ---------- Imágenes: Cloudflare Workers AI (FLUX.1 schnell) ----------
# Credenciales en el .env: CLOUDFLARE_ACCOUNT_ID y CLOUDFLARE_API_TOKEN
MODELO_IMAGEN = "@cf/black-forest-labs/flux-1-schnell"
LIMITE_NEURONAS_DIA = 10_000   # cuota gratuita diaria de Workers AI (se reinicia a las 00:00 UTC)
RESERVA_NEURONAS = 200         # margen de seguridad para no rozar el límite
PASOS_IMAGEN = 4               # FLUX schnell: 4 por defecto, máximo 8
TILES_ESTIMADOS = 4            # estimación conservadora: 1024x1024 = 4 teselas de 512x512
NEURONAS_POR_TESELA = 4.80     # tarifa publicada por Cloudflare para flux-1-schnell
NEURONAS_POR_PASO = 9.60
PAUSA_ENTRE_IMAGENES = 1       # segundos (el límite de Cloudflare es de 720 peticiones/min)
ARCHIVO_PRESUPUESTO = DIRECTORIO_SALIDA / "cloudflare_neuronas.json"
ARCHIVO_PENDIENTES = DIRECTORIO_SALIDA / "imagenes_pendientes.json"

ESTADO_OK = "ok"
ESTADO_CUOTA = "cuota_agotada"
ESTADO_AUTH = "sin_credenciales"
ESTADO_ERROR = "error"
MAX_ERRORES_SEGUIDOS = 3  # tras estos errores seguidos se detiene el lote y queda pendiente

# ---------- Modelos LLM con respaldo ----------
# Orden de prioridad: OpenRouter primero, luego Gemini, y por último Ollama local (100 % offline).
# Credenciales en el .env: OPENROUTER_API_KEY, GEMINI_API_KEY
MODELOS_RESPALDO = [
    "openrouter/free",                 # 1. Enruta gratis entre modelos rápidos (sin tarjeta)
    "gemini/gemini-3.5-flash-lite",    # 2. Tu clave de Gemini (menos saturado que 3.8-flash)
    "gemini/gemini-3.8-flash",         # 3. Gemini Flash estándar
    f"ollama/{OLLAMA_MODEL}"           # 4. Tu modelo local (respaldo 100 % offline)
]


def crear_llm(nombre_modelo: str) -> LLM:
    if nombre_modelo.startswith("ollama/"):
        return LLM(model=nombre_modelo, base_url=OLLAMA_BASE_URL)
    if nombre_modelo.startswith("openrouter/"):
        # CrewAI separa el proveedor del id del modelo; el id real de OpenRouter
        # es 'openrouter/<modelo>', por lo que va como 'openrouter/openrouter/<modelo>'.
        # (Sin num_retries: el cliente nativo de OpenRouter no acepta ese kwarg.)
        modelo = nombre_modelo[len("openrouter/"):]
        return LLM(model=f"openrouter/openrouter/{modelo}", max_retries=2)
    return LLM(model=nombre_modelo, num_retries=2)


def ejecutar_con_respaldo(agente: Agent, tarea: Task) -> str:
    """Prueba cada modelo en orden hasta que uno responda con éxito."""
    for nombre_modelo in MODELOS_RESPALDO:
        if nombre_modelo.startswith("openrouter/") and not os.getenv("OPENROUTER_API_KEY"):
            continue
        try:
            agente.llm = crear_llm(nombre_modelo)
            equipo = Crew(agents=[agente], tasks=[tarea], process=Process.sequential)
            return equipo.kickoff().raw
        except Exception as e:
            print(f"⚠️ {nombre_modelo} falló ({type(e).__name__}). Probando siguiente respaldo...")
    raise RuntimeError("❌ Ningún modelo respondió.")


# Los cuatro agentes usan OpenRouter como proveedor principal si hay clave;
# si no, se inicializan directamente con Ollama para poder arrancar sin claves cloud.
# En cada llamada se sigue aplicando MODELOS_RESPALDO (ejecutar_con_respaldo).
MODELO_INICIAL = "openrouter/free" if os.getenv("OPENROUTER_API_KEY") else f"ollama/{OLLAMA_MODEL}"
llm_estructurador = crear_llm(MODELO_INICIAL)
llm_escritor = crear_llm(MODELO_INICIAL)
llm_storyboarder = crear_llm(MODELO_INICIAL)
llm_resumidor = crear_llm(MODELO_INICIAL)

# ---------- Utilidades de salida (audio / imágenes) ----------
async def generar_audio_capitulo(texto_limpio: str, ruta_salida_mp3: Path):
    """Genera el archivo .mp3 usando la voz de Edge TTS."""
    voz = "es-MX-JorgeNeural"  # O "es-MX-DaliaNeural" para voz femenina
    communicate = edge_tts.Communicate(texto_limpio, voz)
    await communicate.save(str(ruta_salida_mp3))
    print(f"🎙️ Audio generado exitosamente en: {ruta_salida_mp3}")


# ---------- Imágenes con Cloudflare Workers AI ----------
def costo_estimado_imagen() -> float:
    """Neuronas estimadas por imagen según la tarifa publicada (teselas 512x512 + pasos)."""
    return TILES_ESTIMADOS * NEURONAS_POR_TESELA + PASOS_IMAGEN * NEURONAS_POR_PASO


def cargar_presupuesto() -> dict:
    """Contador local de neuronas del día (UTC). Se reinicia solo cuando cambia la fecha UTC."""
    hoy = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    try:
        with open(ARCHIVO_PRESUPUESTO, 'r', encoding='utf-8') as f:
            datos = json.load(f)
        if datos.get("fecha") == hoy:
            return datos
    except (FileNotFoundError, json.JSONDecodeError):
        pass
    return {"fecha": hoy, "usadas": 0.0, "agotado": False}


def guardar_presupuesto(presupuesto: dict):
    ARCHIVO_PRESUPUESTO.parent.mkdir(parents=True, exist_ok=True)
    with open(ARCHIVO_PRESUPUESTO, 'w', encoding='utf-8') as f:
        json.dump(presupuesto, f, indent=2)


def cargar_pendientes() -> list:
    try:
        with open(ARCHIVO_PENDIENTES, 'r', encoding='utf-8') as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def guardar_pendientes(pendientes: list):
    ARCHIVO_PENDIENTES.parent.mkdir(parents=True, exist_ok=True)
    with open(ARCHIVO_PENDIENTES, 'w', encoding='utf-8') as f:
        json.dump(pendientes, f, ensure_ascii=False, indent=2)


def registrar_pendientes(nuevos: list):
    """Agrega imágenes pendientes al archivo, sin duplicar por ruta de salida."""
    por_ruta = {item["ruta"]: item for item in cargar_pendientes()}
    for item in nuevos:
        por_ruta[item["ruta"]] = item
    guardar_pendientes(list(por_ruta.values()))


def extraer_error_cloudflare(respuesta):
    """Devuelve (codigo, mensaje) del cuerpo de error de Cloudflare."""
    try:
        errores = respuesta.json().get("errors") or []
        if errores:
            return errores[0].get("code"), str(errores[0].get("message", ""))
    except (ValueError, AttributeError):
        pass
    return None, respuesta.text[:200]


def extraer_bytes_imagen(respuesta):
    """
    La REST de Workers AI suele devolver JSON con la imagen en base64 (result.image),
    pero se acepta también una respuesta binaria directa (image/*).
    """
    if respuesta.headers.get("Content-Type", "").startswith("image/"):
        return respuesta.content
    try:
        datos = respuesta.json()
    except ValueError:
        return None
    resultado = datos.get("result", datos) if isinstance(datos, dict) else None
    imagen_b64 = resultado.get("image") if isinstance(resultado, dict) else None
    if not imagen_b64:
        return None
    if imagen_b64.startswith("data:"):
        imagen_b64 = imagen_b64.split(",", 1)[1]
    try:
        return base64.b64decode(imagen_b64)
    except Exception:
        return None


def generar_imagen_cloudflare(prompt_escena: str, ruta_salida_imagen: Path, max_reintentos=3) -> str:
    """
    Genera una imagen con FLUX.1 schnell en Cloudflare Workers AI y la guarda en disco.
    No lanza excepciones por cuota ni por credenciales: devuelve un estado (ESTADO_*)
    para que el flujo continúe y la imagen quede pendiente.
    """
    account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID")
    api_token = os.getenv("CLOUDFLARE_API_TOKEN")
    if not account_id or not api_token:
        print("🔑 Faltan CLOUDFLARE_ACCOUNT_ID / CLOUDFLARE_API_TOKEN en el .env. La imagen queda pendiente.")
        return ESTADO_AUTH

    presupuesto = cargar_presupuesto()
    costo = costo_estimado_imagen()
    if presupuesto["agotado"] or presupuesto["usadas"] + costo > LIMITE_NEURONAS_DIA - RESERVA_NEURONAS:
        print("⛔ Cuota diaria de Cloudflare agotada (o por agotarse). La imagen queda pendiente hasta el reinicio (00:00 UTC).")
        return ESTADO_CUOTA

    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{MODELO_IMAGEN}"
    headers = {"Authorization": f"Bearer {api_token}"}
    payload = {"prompt": prompt_escena[:2048], "steps": PASOS_IMAGEN}

    for intento in range(1, max_reintentos + 1):
        print(f"🎨 [Intento {intento}/{max_reintentos}] Generando: {prompt_escena[:50]}...")
        try:
            respuesta = requests.post(url, headers=headers, json=payload, timeout=90)
        except requests.RequestException as e:
            print(f"❌ Error de conexión: {e}")
            respuesta = None

        if respuesta is not None:
            if respuesta.status_code == 200:
                imagen = extraer_bytes_imagen(respuesta)
                if imagen:
                    ruta_salida_imagen.parent.mkdir(parents=True, exist_ok=True)
                    with open(ruta_salida_imagen, 'wb') as f:
                        f.write(imagen)
                    presupuesto["usadas"] += costo
                    guardar_presupuesto(presupuesto)
                    print(f"✅ Guardada en: {ruta_salida_imagen} (~{presupuesto['usadas']:.0f}/{LIMITE_NEURONAS_DIA} neuronas hoy)")
                    return ESTADO_OK
                print("⚠️ La respuesta no contenía una imagen válida.")
            else:
                codigo, mensaje = extraer_error_cloudflare(respuesta)
                # 3036 (HTTP 429): se agotó la asignación gratuita diaria; reintentar no sirve
                if respuesta.status_code == 429 and (codigo == 3036 or "daily free allocation" in mensaje.lower()):
                    presupuesto["agotado"] = True
                    guardar_presupuesto(presupuesto)
                    print("⛔ Cloudflare informa que se agotó la cuota gratuita diaria. Se reinicia a las 00:00 UTC.")
                    return ESTADO_CUOTA
                if respuesta.status_code in (401, 403):
                    print(f"🔑 Cloudflare rechazó las credenciales (HTTP {respuesta.status_code}, código {codigo}): {mensaje}")
                    return ESTADO_AUTH
                propiedad = re.search(r"properties '/(\w+)'", mensaje)
                if (respuesta.status_code == 400 and propiedad
                        and propiedad.group(1) in payload and propiedad.group(1) != "prompt"):
                    rechazada = propiedad.group(1)
                    payload.pop(rechazada)
                    print(f"ℹ️ Cloudflare no acepta el parámetro '{rechazada}'; se reintenta sin él.")
                    continue
                if respuesta.status_code in (408, 429) or respuesta.status_code >= 500:
                    print(f"⚠️ Servicio ocupado (HTTP {respuesta.status_code}, código {codigo}).")
                else:
                    print(f"❌ Error no recuperable (HTTP {respuesta.status_code}, código {codigo}): {mensaje}")
                    return ESTADO_ERROR

        if intento < max_reintentos:
            espera = intento * 5
            print(f"🔄 Reintentando en {espera} segundos...")
            time.sleep(espera)

    print(f"❌ No se pudo generar esta escena tras {max_reintentos} intentos.")
    return ESTADO_ERROR


def procesar_imagenes(items: list) -> list:
    """
    Genera las imágenes de la lista [{capitulo, escena, prompt, ruta}].
    Devuelve las que quedaron pendientes. Si se agota la cuota o fallan las credenciales,
    deja de llamar a la API y deja el resto como pendiente (sin errores).
    """
    pendientes = []
    detenido = False
    errores_seguidos = 0
    for item in items:
        ruta = Path(item["ruta"])
        if ruta.exists():
            continue
        if detenido:
            pendientes.append(item)
            continue

        estado = generar_imagen_cloudflare(item["prompt"], ruta)
        if estado == ESTADO_OK:
            errores_seguidos = 0
            time.sleep(PAUSA_ENTRE_IMAGENES)
        else:
            pendientes.append(item)
            if estado in (ESTADO_CUOTA, ESTADO_AUTH):
                detenido = True
            else:
                errores_seguidos += 1
                if errores_seguidos >= MAX_ERRORES_SEGUIDOS:
                    print(f"⛔ {errores_seguidos} errores seguidos: se detiene el lote. Lo que falta queda pendiente.")
                    detenido = True
    return pendientes


def generar_imagenes_del_storyboard(numero, storyboard, directorio_imagenes: Path):
    """Convierte el storyboard del capítulo en imágenes; lo que no se pueda hacer hoy queda pendiente."""
    lista_escenas = extraer_json_lista(storyboard)
    items = []
    for escena in lista_escenas:
        num_escena = escena.get("numero_escena")
        prompt_img = escena.get("prompt_ingles")
        if prompt_img and num_escena:
            items.append({
                "capitulo": numero,
                "escena": num_escena,
                "prompt": prompt_img,
                "ruta": str(directorio_imagenes / f"escena_{num_escena}.jpg"),
            })

    restantes = procesar_imagenes(items)
    if restantes:
        registrar_pendientes(restantes)
        print(f"🕒 {len(restantes)} imagen(es) del capítulo {numero} quedaron pendientes "
              f"(se completarán en la próxima ejecución o con: python main.py --solo-imagenes).")
    else:
        print(f"\n✨ ¡Todas las imágenes del capítulo {numero} fueron generadas!")


def reintentar_imagenes_pendientes():
    """Intenta completar imágenes pendientes de ejecuciones anteriores."""
    pendientes = cargar_pendientes()
    if not pendientes:
        return
    print(f"\n🔁 Hay {len(pendientes)} imagen(es) pendiente(s) de ejecuciones anteriores. Intentando completarlas...")
    restantes = procesar_imagenes(pendientes)
    guardar_pendientes(restantes)
    if restantes:
        print(f"🕒 Siguen pendientes {len(restantes)} imagen(es).")
    else:
        print("✅ Todas las imágenes pendientes fueron completadas.")


def mostrar_estado_cloudflare():
    """Resumen del consumo estimado de neuronas del día y de las credenciales."""
    presupuesto = cargar_presupuesto()
    disponibles = max(0.0, LIMITE_NEURONAS_DIA - RESERVA_NEURONAS - presupuesto["usadas"])
    capacidad = int(disponibles // costo_estimado_imagen())
    print(f"☁️ Cloudflare Workers AI: ~{presupuesto['usadas']:.0f}/{LIMITE_NEURONAS_DIA} neuronas estimadas hoy (UTC); "
          f"capacidad restante ≈ {capacidad} imágenes (~{costo_estimado_imagen():.0f} neuronas c/u).")
    if presupuesto["agotado"]:
        print("⚠️ La cuota de hoy ya se marcó como agotada; las imágenes quedarán pendientes hasta las 00:00 UTC.")
    if not os.getenv("CLOUDFLARE_ACCOUNT_ID") or not os.getenv("CLOUDFLARE_API_TOKEN"):
        print("⚠️ Faltan CLOUDFLARE_ACCOUNT_ID / CLOUDFLARE_API_TOKEN en el .env: las imágenes quedarán pendientes.")


def cargar_yaml(ruta_archivo):
    """Carga un archivo YAML."""
    with open(ruta_archivo, 'r', encoding='utf-8') as archivo:
        return yaml.safe_load(archivo)


def limpiar_markdown_para_tts(texto: str) -> str:
    """Quita la sintaxis Markdown para que el TTS no lea símbolos."""
    texto = re.sub(r"```.*?```", "", texto, flags=re.DOTALL)
    texto = re.sub(r"`([^`]*)`", r"\1", texto)
    texto = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", texto)
    texto = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", texto)
    texto = re.sub(r"^\s{0,3}#{1,6}\s*", "", texto, flags=re.MULTILINE)
    texto = re.sub(r"(\*\*|__)(.*?)\1", r"\2", texto)
    texto = re.sub(r"(\*|_)(.*?)\1", r"\2", texto)
    texto = re.sub(r"^\s*>\s?", "", texto, flags=re.MULTILINE)
    texto = re.sub(r"^\s*[-*+]\s+", "", texto, flags=re.MULTILINE)
    texto = re.sub(r"^\s*([-*_]\s*){3,}$", "", texto, flags=re.MULTILINE)
    texto = re.sub(r"\n{3,}", "\n\n", texto)
    return texto.strip()


def extraer_json_lista(texto: str):
    """Extrae una lista JSON del texto del LLM (con o sin bloque ```json)."""
    texto = texto.strip()
    inicio = texto.find("[")
    fin = texto.rfind("]")
    if inicio == -1 or fin == -1 or fin < inicio:
        raise ValueError("No se encontró una lista JSON en la respuesta del storyboard.")
    return json.loads(texto[inicio:fin + 1])


# ---------- Metadatos y configuración ----------
def cargar_metadatos(ruta: Path) -> dict:
    """Carga los metadatos de la historia desde metadatos.json."""
    with open(ruta, 'r', encoding='utf-8') as f:
        return json.load(f)


def leer_rango_capitulos(metadatos: dict, minimo_defecto=5, maximo_defecto=10):
    """
    Devuelve (minimo, maximo) de capítulos según los metadatos.

    Prioridad:
      1. cantidad_capitulos_min / cantidad_capitulos_max (enteros explícitos).
      2. cantidad_capitulos numérico (ej. 7 -> 7,7).
      3. Texto de cantidad_capitulos: solo tiene en cuenta los números asociados a
         'capítulo(s)' para no confundirlos con duración u otros campos.
      4. Si no hay datos válidos, usa (5, 10).
    """
    formato = (metadatos.get("historia") or {}).get("formato") or {}

    min_explicito = formato.get("cantidad_capitulos_min")
    max_explicito = formato.get("cantidad_capitulos_max")
    if min_explicito is not None or max_explicito is not None:
        try:
            minimo = int(min_explicito if min_explicito is not None else max_explicito)
            maximo = int(max_explicito if max_explicito is not None else min_explicito)
            if minimo > maximo:
                minimo, maximo = maximo, minimo
            return max(0, minimo), max(0, maximo)
        except (TypeError, ValueError):
            print("⚠️ cantidad_capitulos_min/max inválidos; se usará cantidad_capitulos.")

    cantidad = formato.get("cantidad_capitulos", "")
    if isinstance(cantidad, int):
        return max(0, cantidad), max(0, cantidad)

    texto = str(cantidad)
    patron = re.compile(
        r"(?:entre\s+)?(\d+)(?:\s*(?:y|a|-|–)\s*(\d+))?\s*cap[ií]tulos?",
        re.IGNORECASE,
    )
    coincidencia = patron.search(texto)
    if coincidencia:
        primero = int(coincidencia.group(1))
        segundo = int(coincidencia.group(2)) if coincidencia.group(2) else primero
        return min(primero, segundo), max(primero, segundo)

    numeros = [int(n) for n in re.findall(r"\d+", texto)]
    if len(numeros) >= 2:
        return min(numeros[:2]), max(numeros[:2])
    if len(numeros) == 1:
        return numeros[0], numeros[0]
    return minimo_defecto, maximo_defecto


def construir_agente(config_agentes, clave, llm, defecto=None):
    """Crea un Agent desde agentes.yaml; si la clave no existe usa la definición por defecto."""
    cfg = (config_agentes or {}).get(clave)
    if cfg is None:
        if defecto is None:
            raise KeyError(f"Falta '{clave}' en config/agentes.yaml")
        print(f"ℹ️ '{clave}' no está en agentes.yaml; usando la definición por defecto.")
        cfg = defecto
    return Agent(
        role=cfg['role'],
        goal=cfg['goal'],
        backstory=cfg['backstory'],
        verbose=True,
        allow_delegation=False,
        llm=llm
    )


def obtener_config_tarea(config_tareas, clave, defecto=None):
    """Devuelve la config de una tarea; si no existe en tareas.yaml usa la de por defecto."""
    cfg = (config_tareas or {}).get(clave)
    if cfg is None:
        if defecto is None:
            raise KeyError(f"Falta '{clave}' en config/tareas.yaml")
        print(f"ℹ️ '{clave}' no está en tareas.yaml; usando la definición por defecto.")
        cfg = defecto
    return cfg


def bloque_contexto_previo(resumen_acumulado: str, numero: int) -> str:
    """Texto de contexto que se inyecta en las tareas de escaleta y redacción."""
    if not resumen_acumulado:
        return f"CONTEXTO PREVIO: este es el PRIMER capítulo (capítulo {numero}); todavía no hay capítulos anteriores."
    return (
        f"CONTEXTO PREVIO (resumen de los capítulos 1 a {numero - 1}). "
        "Úsalo para mantener la voz del narrador y la coherencia con lo ya narrado, y para NO repetir situaciones, "
        "remates ni recursos ya usados. Respeta el formato indicado en los metadatos "
        "(capítulos autoconclusivos o historia continua):\n"
        f"{resumen_acumulado}"
    )


# ---------- Fases (se ejecutan una vez por capítulo) ----------
def fase_escaleta(numero, max_cap, metadatos_txt, contexto_previo, guionista, cfg_tarea) -> str:
    """FASE 1: escaleta del capítulo con ciclo de aprobación manual."""
    descripcion_base = cfg_tarea['description']
    contexto_tarea = (
        f"\n\nGenera EXCLUSIVAMENTE la escaleta para el CAPÍTULO {numero} (máximo {max_cap} capítulos en total) "
        f"basándote en los siguientes metadatos, respetando el género, el tono, el narrador y el formato que indican:\n"
        f"{metadatos_txt}\n\n{contexto_previo}"
    )
    feedback = ""
    escaleta = ""

    for intento in range(1, MAX_INTENTOS_ESCALETA + 1):
        print(f"\nGenerando escaleta del capítulo {numero}... Intento {intento} de {MAX_INTENTOS_ESCALETA}")

        tarea = Task(
            description=descripcion_base + contexto_tarea + feedback,
            expected_output=cfg_tarea['expected_output'],
            agent=guionista
        )
        escaleta = ejecutar_con_respaldo(guionista, tarea)

        print(f"\n================ ESCALETA CAPÍTULO {numero} ================")
        print(escaleta)
        print("===========================================================")

        respuesta = input("\n¿La escaleta es decente y está lista para redactar? (s/n): ").strip().lower()
        if respuesta == 's':
            print("¡Escaleta aprobada! Pasando al escritor...")
            return escaleta

        if intento < MAX_INTENTOS_ESCALETA:
            comentario = input("¿Qué debemos corregir/mejorar para el siguiente intento?: ")
            feedback = f"\n\n[FEEDBACK ANTERIOR]: {comentario}. Corrige los errores mencionados."

    print("\nSe alcanzó el máximo de iteraciones. Procediendo con la última versión.")
    return escaleta


def fase_redaccion(numero, metadatos_txt, contexto_previo, escaleta, escritor, cfg_tarea) -> str:
    """FASE 2: redacción del capítulo (metadatos + resumen de contexto + escaleta)."""
    descripcion = (
        f"{cfg_tarea['description']}\n\n"
        f"Estás escribiendo el CAPÍTULO {numero} de la historia.\n\n"
        f"METADATOS DE LA HISTORIA:\n{metadatos_txt}\n\n"
        f"{contexto_previo}\n\n"
        f"Básate strictly en esta escaleta aprobada para escribir el texto:\n{escaleta}"
    )
    tarea = Task(description=descripcion, expected_output=cfg_tarea['expected_output'], agent=escritor)
    print(f"Redactando el capítulo {numero}...")
    return ejecutar_con_respaldo(escritor, tarea)


def fase_storyboard(numero, capitulo, metadatos_txt, estoryboarder, cfg_tarea) -> str:
    """FASE 3: storyboard (JSON con prompts de imagen) del capítulo."""
    tarea = Task(
        description=(
            f"{cfg_tarea['description']}\n\n"
            f"METADATOS DE LA HISTORIA (úsalos para el estilo visual, la época, el ambiente y el aspecto de los personajes):\n"
            f"{metadatos_txt}\n\n"
            f"Capítulo a analizar:\n{capitulo}"
        ),
        expected_output=cfg_tarea['expected_output'],
        agent=estoryboarder
    )
    print(f"Generando prompts y desglose de escenas del capítulo {numero}...")
    return ejecutar_con_respaldo(estoryboarder, tarea)


def fase_resumen(numero, capitulo, resumen_previo, metadatos_txt, resumidor, cfg_tarea) -> str:
    """FASE 4: actualiza el resumen acumulado que se usará como contexto en el siguiente capítulo."""
    descripcion = (
        f"{cfg_tarea['description']}\n\n"
        f"METADATOS DE LA HISTORIA:\n{metadatos_txt}\n\n"
        f"RESUMEN ACUMULADO ANTERIOR:\n{resumen_previo or '(vacío: este es el primer capítulo)'}\n\n"
        f"CAPÍTULO {numero} RECIÉN ESCRITO:\n{capitulo}\n\n"
        f"Actualiza el resumen acumulado incorporando el capítulo {numero}. "
        f"Máximo {PALABRAS_MAX_RESUMEN} palabras en total."
    )
    tarea = Task(description=descripcion, expected_output=cfg_tarea['expected_output'], agent=resumidor)
    print(f"Actualizando resumen de contexto con el capítulo {numero}...")
    return ejecutar_con_respaldo(resumidor, tarea).strip()


# ---------- Guardado de entregables ----------
def guardar_entregables(numero, capitulo, storyboard):
    """Guarda .md, .json, genera el .mp3 y las imágenes del capítulo."""
    DIRECTORIO_SALIDA.mkdir(parents=True, exist_ok=True)
    directorio_imagenes = DIRECTORIO_SALIDA / f"imagenes_capitulo_{numero}"
    directorio_imagenes.mkdir(parents=True, exist_ok=True)

    ruta_md = DIRECTORIO_SALIDA / f"Capitulo_{numero}.md"
    ruta_mp3 = DIRECTORIO_SALIDA / f"Capitulo_{numero}.mp3"
    ruta_json = DIRECTORIO_SALIDA / f"Capitulo_{numero}_storyboard.json"

    with open(ruta_md, 'w', encoding='utf-8') as f:
        f.write(capitulo)
    with open(ruta_json, 'w', encoding='utf-8') as f:
        f.write(storyboard)

    print(f"\n===================================================")
    print(f"✅ Capítulo {numero} guardado en texto: {ruta_md}")
    print(f"🎬 Storyboard guardado en: {ruta_json}")

    # Audio (.mp3)
    print("🎙️ Convirtiendo capítulo a audio (Edge TTS)...")
    texto_para_leer = limpiar_markdown_para_tts(capitulo)
    try:
        asyncio.run(generar_audio_capitulo(texto_para_leer, ruta_mp3))
    except Exception as e:
        print(f"⚠️ No se pudo generar el audio del capítulo {numero}: {e}")

    # Imágenes con Cloudflare Workers AI (con control de cuota diaria)
    print("🖼️ Procesando storyboard y generando imágenes de las escenas...")
    try:
        generar_imagenes_del_storyboard(numero, storyboard, directorio_imagenes)
    except Exception as e:
        print(f"⚠️ No se pudieron procesar las imágenes del capítulo {numero}: {e}")

    return ruta_md, ruta_mp3, ruta_json, directorio_imagenes


def guardar_resumen(numero, resumen):
    """Guarda el resumen acumulado tras el capítulo N (histórico + el vigente)."""
    DIRECTORIO_SALIDA.mkdir(parents=True, exist_ok=True)
    with open(DIRECTORIO_SALIDA / f"resumen_capitulo_{numero}.md", 'w', encoding='utf-8') as f:
        f.write(resumen)
    with open(DIRECTORIO_SALIDA / "resumen_acumulado.md", 'w', encoding='utf-8') as f:
        f.write(resumen)


# ---------- Orquestador ----------
def main():
    # Modo auxiliar: solo completar imágenes pendientes (sin correr los agentes)
    if "--solo-imagenes" in sys.argv:
        mostrar_estado_cloudflare()
        reintentar_imagenes_pendientes()
        return

    metadatos = cargar_metadatos(RUTA_METADATOS)
    # JSON legible en lugar del repr de un dict de Python
    metadatos_txt = json.dumps(metadatos, ensure_ascii=False, indent=2)
    min_cap, max_cap = leer_rango_capitulos(metadatos)
    if min_cap == max_cap:
        print(f"📚 Historia: {max_cap} capítulo(s) exacto(s) según metadatos.")
    else:
        print(f"📚 Historia: mínimo {min_cap} y máximo {max_cap} capítulos según metadatos.")
    mostrar_estado_cloudflare()
    reintentar_imagenes_pendientes()

    print("Cargando configuraciones YAML...")
    config_agentes = cargar_yaml('config/agentes.yaml')
    config_tareas = cargar_yaml('config/tareas.yaml')

    print("Instanciando Agentes...")
    guionista = construir_agente(config_agentes, 'guionista_estructurador', llm_estructurador)
    escritor = construir_agente(config_agentes, 'escritor_creativo_capitulos', llm_escritor)
    estoryboarder = construir_agente(config_agentes, 'director_storyboard', llm_storyboarder)
    resumidor = construir_agente(config_agentes, 'resumidor_contexto', llm_resumidor)

    cfg_escaleta = obtener_config_tarea(config_tareas, 'estructurar_capitulos_task')
    cfg_redactar = obtener_config_tarea(config_tareas, 'redactar_capitulo_task')
    cfg_storyboard = obtener_config_tarea(config_tareas, 'generar_storyboard_task')
    cfg_resumen = obtener_config_tarea(config_tareas, 'resumir_capitulo_task')

    resumen_acumulado = ""
    capitulos_completados = []

    for numero in range(1, max_cap + 1):
        ruta_md = DIRECTORIO_SALIDA / f"Capitulo_{numero}.md"
        ruta_resumen = DIRECTORIO_SALIDA / f"resumen_capitulo_{numero}.md"

        # Reanudar: si el capítulo y su resumen ya existen, se carga y se salta
        if REANUDAR and ruta_md.exists() and ruta_resumen.exists():
            resumen_acumulado = ruta_resumen.read_text(encoding='utf-8')
            capitulos_completados.append(numero)
            print(f"⏭️ Capítulo {numero} ya existe (con resumen). Se salta y se carga su contexto.")
            continue

        # Pasado el mínimo, se pregunta si se quiere seguir hasta el máximo
        if numero > min_cap:
            seguir = input(
                f"\nYa tienes {numero - 1} capítulos (mínimo pedido: {min_cap}). "
                f"¿Generar el capítulo {numero} de {max_cap}? (s/n): "
            ).strip().lower()
            if seguir != 's':
                print("Deteniendo la generación de capítulos.")
                break

        print(f"\n\n################ CAPÍTULO {numero} de {max_cap} ################")
        contexto_previo = bloque_contexto_previo(resumen_acumulado, numero)

        print(f"\n--- FASE 1: ESCALETA (CAPÍTULO {numero}) ---")
        escaleta = fase_escaleta(numero, max_cap, metadatos_txt, contexto_previo, guionista, cfg_escaleta)

        print(f"\n--- FASE 2: REDACCIÓN (CAPÍTULO {numero}) ---")
        capitulo = fase_redaccion(numero, metadatos_txt, contexto_previo, escaleta, escritor, cfg_redactar)

        print(f"\n--- FASE 3: STORYBOARD (CAPÍTULO {numero}) ---")
        storyboard = fase_storyboard(numero, capitulo, metadatos_txt, estoryboarder, cfg_storyboard)

        guardar_entregables(numero, capitulo, storyboard)

        print(f"\n--- FASE 4: RESUMEN DE CONTEXTO (CAPÍTULO {numero}) ---")
        resumen_acumulado = fase_resumen(numero, capitulo, resumen_acumulado, metadatos_txt, resumidor, cfg_resumen)
        guardar_resumen(numero, resumen_acumulado)
        print("\n----------- RESUMEN ACUMULADO ACTUAL -----------")
        print(resumen_acumulado)
        print("------------------------------------------------")

        capitulos_completados.append(numero)

    print(f"\n===================================================")
    print(f"🚀 ¡PROCESO TERMINADO! Capítulos completados: {len(capitulos_completados)}")
    print(f"📂 Carpeta de salida: {DIRECTORIO_SALIDA.resolve()}")
    pendientes_finales = cargar_pendientes()
    if pendientes_finales:
        print(f"🕒 Quedan {len(pendientes_finales)} imagen(es) pendientes por la cuota diaria (se reinicia a las 00:00 UTC, "
              f"7:00 p. m. hora Colombia). Ejecuta de nuevo el script o: python main.py --solo-imagenes")
    if len(capitulos_completados) < min_cap:
        print(f"⚠️ Quedaron menos de los {min_cap} capítulos mínimos pedidos en los metadatos.")


if __name__ == "__main__":
    main()
