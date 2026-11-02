import os
import yaml
import edge_tts
import asyncio
import re
import json
import time
import requests
from pathlib import Path
from urllib.parse import quote
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process, LLM

# Cargar variables de entorno desde el archivo .env
load_dotenv()

# ---------- Configuración general ----------
RUTA_METADATOS = Path("metadatos.json")
DIRECTORIO_SALIDA = Path("salida/pruebas")
MAX_INTENTOS_ESCALETA = 5
PALABRAS_MAX_RESUMEN = 250   # tamaño máximo del resumen acumulado (para no inflar el contexto)
REANUDAR = True              # si ya existen Capitulo_N.md y resumen_capitulo_N.md, se salta ese capítulo

# Usamos qwen2.5 para todas las tareas
llm_estructurador = LLM(model="ollama/qwen2.5", base_url="http://localhost:11434")
llm_escritor = LLM(model="ollama/qwen2.5", base_url="http://localhost:11434")
llm_storyboarder = LLM(model="ollama/qwen2.5", base_url="http://localhost:11434")
llm_resumidor = LLM(model="ollama/qwen2.5", base_url="http://localhost:11434")

# ---------- Utilidades de salida (audio / imágenes) ----------
async def generar_audio_capitulo(texto_limpio: str, ruta_salida_mp3: Path):
    """Genera el archivo .mp3 usando la voz de Edge TTS."""
    voz = "es-MX-JorgeNeural"  # O "es-MX-DaliaNeural" para voz femenina
    communicate = edge_tts.Communicate(texto_limpio, voz)
    await communicate.save(str(ruta_salida_mp3))
    print(f"🎙️ Audio generado exitosamente en: {ruta_salida_mp3}")


def generar_imagen_pollinations(prompt_escena: str, ruta_salida_imagen: Path, max_reintentos=3):
    """Genera y descarga una imagen usando la API gratuita de Pollinations.ai con reintentos automáticos."""
    prompt_codificado = quote(prompt_escena)
    url = f"https://image.pollinations.ai/prompt/{prompt_codificado}?width=1280&height=720&nologo=true"

    for intento in range(1, max_reintentos + 1):
        try:
            print(f"🎨 [Intento {intento}/{max_reintentos}] Generando: {prompt_escena[:50]}...")
            respuesta = requests.get(url, timeout=60)

            if respuesta.status_code == 200:
                with open(ruta_salida_imagen, 'wb') as f:
                    f.write(respuesta.content)
                print(f"✅ ¡Guardada con éxito en: {ruta_salida_imagen}!")
                return True
            else:
                print(f"⚠️ Servidor ocupado (Código HTTP {respuesta.status_code}).")
        except Exception as e:
            print(f"❌ Error de conexión: {e}")

        # Espera progresiva antes del siguiente intento
        if intento < max_reintentos:
            tiempo_espera = intento * 5
            print(f"🔄 Reintentando en {tiempo_espera} segundos...")
            time.sleep(tiempo_espera)

    print(f"❌ No se pudo descargar esta escena tras {max_reintentos} intentos. Saltando...")
    return False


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
    Lee 'cantidad_capitulos' (ej. 'Entre 5 y 10 capítulos como máximo')
    y devuelve (minimo, maximo). Si no puede interpretarlo usa 5 y 10.
    """
    texto = str(metadatos.get("historia", {}).get("formato", {}).get("cantidad_capitulos", ""))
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
        equipo = Crew(agents=[guionista], tasks=[tarea], process=Process.sequential)
        escaleta = equipo.kickoff().raw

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
    equipo = Crew(agents=[escritor], tasks=[tarea], process=Process.sequential)
    print(f"Redactando el capítulo {numero}...")
    return equipo.kickoff().raw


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
    equipo = Crew(agents=[estoryboarder], tasks=[tarea], process=Process.sequential)
    print(f"Generando prompts y desglose de escenas del capítulo {numero}...")
    return equipo.kickoff().raw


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
    equipo = Crew(agents=[resumidor], tasks=[tarea], process=Process.sequential)
    print(f"Actualizando resumen de contexto con el capítulo {numero}...")
    return equipo.kickoff().raw.strip()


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

    # Imágenes con Pollinations.ai (con reintentos y pausas)
    print("🖼️ Procesando storyboard y descargando imágenes de las escenas...")
    try:
        lista_escenas = extraer_json_lista(storyboard)

        for i, escena in enumerate(lista_escenas, start=1):
            num_escena = escena.get("numero_escena")
            prompt_img = escena.get("prompt_ingles")

            if prompt_img and num_escena:
                ruta_img_salida = directorio_imagenes / f"escena_{num_escena}.jpg"
                generar_imagen_pollinations(prompt_img, ruta_img_salida)

                # Pausa entre peticiones para cuidar el servidor gratuito
                if i < len(lista_escenas):
                    print("⏳ Pausa de cortesía de 5 segundos para la siguiente escena...\n")
                    time.sleep(5)

        print(f"\n✨ ¡Todas las imágenes del capítulo {numero} fueron procesadas!")

    except Exception as e:
        print(f"⚠️ Hubo un error al parsear el JSON del storyboard para las imágenes: {e}")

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
    metadatos = cargar_metadatos(RUTA_METADATOS)
    # JSON legible en lugar del repr de un dict de Python
    metadatos_txt = json.dumps(metadatos, ensure_ascii=False, indent=2)
    min_cap, max_cap = leer_rango_capitulos(metadatos)
    print(f"📚 Antología: mínimo {min_cap} y máximo {max_cap} capítulos.")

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
    if len(capitulos_completados) < min_cap:
        print(f"⚠️ Quedaron menos de los {min_cap} capítulos mínimos pedidos en los metadatos.")


if __name__ == "__main__":
    main()
