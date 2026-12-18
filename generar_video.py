#!/usr/bin/env python3
"""
Ensambla un capítulo en un video MP4 a partir de los entregables de salida:

  - Capitulo_N_storyboard.json   (escenas, fragmentos de texto y prompts)
  - imagenes_capitulo_N/escena_M.jpg
  - Capitulo_N.mp3               (opcional; narración completa ya generada)

Usa ffmpeg para el render (Ken Burns + codificación) y Pillow para adaptar las
imágenes al formato destino con fondo difuminado. No necesita moviepy.

Ejemplos:
  python generar_video.py
  python generar_video.py --capitulo 2
  python generar_video.py --capitulo 2 --orientacion horizontal
  python generar_video.py --capitulo 2 --audio escenas
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageFilter

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    def load_dotenv(*_args, **_kwargs):
        return False

try:
    import edge_tts
except ImportError:
    edge_tts = None


ORIENTACIONES = {
    # nombre: (ancho, alto, etiqueta de salida)
    "shorts": (1080, 1920, "short"),
    "horizontal": (1920, 1080, "horizontal"),
}

VOZ_POR_DEFECTO = "es-MX-JorgeNeural"
FPS_POR_DEFECTO = 30
ZOOM_POR_DEFECTO = 1.06
PAUSA_POR_DEFECTO = 0.35
CRF_POR_DEFECTO = 20
PRESET_POR_DEFECTO = "medium"


# ---------- Utilidades generales ----------
def ejecutar(cmd: list[str], descripcion: str | None = None) -> None:
    """Ejecuta un comando externo y muestra un error legible si falla."""
    try:
        resultado = subprocess.run(cmd, check=False, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise RuntimeError(f"No se encontró el ejecutable: {cmd[0]}") from exc
    if resultado.returncode != 0:
        detalle = (resultado.stderr or resultado.stdout or "").strip()
        prefijo = f"{descripcion}: " if descripcion else ""
        raise RuntimeError(f"{prefijo}falló ({cmd[0]}).\n{detalle[-2000:]}")


def comprobar_ffmpeg() -> None:
    for binario in ("ffmpeg", "ffprobe"):
        if not shutil.which(binario):
            raise RuntimeError(
                f"No se encontró '{binario}'. Instala ffmpeg (en Docker ya viene incluido en la imagen)."
            )


def duracion_audio(ruta: Path) -> float:
    """Devuelve la duración en segundos de un archivo de audio usando ffprobe."""
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(ruta),
    ]
    resultado = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if resultado.returncode != 0:
        raise RuntimeError(f"No se pudo leer la duración de {ruta}: {resultado.stderr.strip()}")
    try:
        return max(0.0, float(resultado.stdout.strip()))
    except ValueError as exc:
        raise RuntimeError(f"Duración inválida para {ruta}: {resultado.stdout!r}") from exc


# ---------- Carga de archivos ----------
def cargar_storyboard(ruta: Path) -> list[dict]:
    texto = ruta.read_text(encoding="utf-8")
    try:
        datos = json.loads(texto)
    except json.JSONDecodeError as error_json:
        try:
            import json_repair  # Dependencia ya presente en requirements.txt
            datos = json_repair.loads(texto)
        except Exception as error_reparacion:
            raise RuntimeError(
                f"No se pudo interpretar el storyboard {ruta}: {error_json}; "
                f"tampoco se pudo reparar ({error_reparacion})."
            ) from error_json
    if not isinstance(datos, list) or not datos:
        raise RuntimeError(f"El storyboard {ruta} no contiene una lista de escenas.")
    return [escena for escena in datos if isinstance(escena, dict)]


def detectar_capitulo(directorio: Path) -> int:
    candidatos = []
    for ruta in directorio.glob("Capitulo_*_storyboard.json"):
        coincidencia = re.fullmatch(r"Capitulo_(\d+)_storyboard\.json", ruta.name)
        if coincidencia:
            capitulos = int(coincidencia.group(1))
            carpeta = directorio / f"imagenes_capitulo_{capitulos}"
            tiene_imagenes = carpeta.is_dir() and any(carpeta.glob("escena_*.*"))
            candidatos.append((tiene_imagenes, capitulos))
    if not candidatos:
        raise RuntimeError(f"No encontré storyboards 'Capitulo_N_storyboard.json' en {directorio}.")
    # Preferir el capítulo más alto que tenga imágenes; si ninguno, el primero encontrado.
    con_imagenes = [n for tiene, n in candidatos if tiene]
    return max(con_imagenes) if con_imagenes else max(n for _, n in candidatos)


def buscar_imagen(carpeta: Path, numero_escena) -> Path | None:
    if numero_escena is None:
        return None
    try:
        numero = int(numero_escena)
    except (TypeError, ValueError):
        numero = numero_escena
    for extension in (".jpg", ".jpeg", ".png", ".webp"):
        ruta = carpeta / f"escena_{numero}{extension}"
        if ruta.exists():
            return ruta
    # Algunos storyboards pueden guardar el número con ceros (escena_01.jpg)
    for ruta in carpeta.glob(f"escena_*{numero}*.*"):
        if ruta.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
            return ruta
    return None


# ---------- Imagen ----------
def preparar_imagen(ruta_imagen: Path, ruta_salida: Path, ancho: int, alto: int, blur_radius: int = 30) -> None:
    """
    Adapta una imagen (normalmente cuadrada) a la resolución destino:
    fondo difuminado de la misma imagen + imagen principal centrada sin recortar.
    """
    img = Image.open(ruta_imagen).convert("RGB")

    # Fondo que cubre todo el lienzo
    ratio_fondo = max(ancho / img.width, alto / img.height)
    tam_fondo = (max(1, int(img.width * ratio_fondo)), max(1, int(img.height * ratio_fondo)))
    fondo = img.resize(tam_fondo, Image.Resampling.LANCZOS)
    left = max(0, (fondo.width - ancho) // 2)
    top = max(0, (fondo.height - alto) // 2)
    fondo = fondo.crop((left, top, left + ancho, top + alto))
    fondo = fondo.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    # Imagen principal escalada para caber completa
    ratio_frente = min(ancho / img.width, alto / img.height)
    tam_frente = (max(1, int(img.width * ratio_frente)), max(1, int(img.height * ratio_frente)))
    frente = img.resize(tam_frente, Image.Resampling.LANCZOS)

    pos_x = (ancho - frente.width) // 2
    pos_y = (alto - frente.height) // 2
    fondo.paste(frente, (pos_x, pos_y))
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    fondo.save(ruta_salida, quality=95)


# ---------- Audio ----------
def limpiar_texto_tts(texto: str) -> str:
    texto = re.sub(r"```.*?```", "", texto, flags=re.DOTALL)
    texto = re.sub(r"`([^`]*)`", r"\1", texto)
    texto = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", texto)
    texto = re.sub(r"^\s{0,3}#{1,6}\s*", "", texto, flags=re.MULTILINE)
    texto = re.sub(r"(\*\*|__)(.*?)\1", r"\2", texto)
    texto = re.sub(r"(\*|_)(.*?)\1", r"\2", texto)
    texto = re.sub(r"\s+", " ", texto)
    return texto.strip()


async def _generar_audio_async(texto: str, ruta_salida: Path, voz: str) -> None:
    comunicador = edge_tts.Communicate(texto, voz)
    await comunicador.save(str(ruta_salida))


def generar_audio_escena(texto: str, ruta_salida: Path, voz: str) -> None:
    if edge_tts is None:
        raise RuntimeError("Falta edge-tts. Instala requirements.txt o usa --audio capitulo.")
    texto_limpio = limpiar_texto_tts(texto)
    if not texto_limpio:
        raise RuntimeError("La escena no tiene fragmento_texto para narrar.")
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    asyncio.run(_generar_audio_async(texto_limpio, ruta_salida, voz))


def concatenar_audios(rutas: list[Path], ruta_salida: Path, pausa: float) -> None:
    """Concatena los audios de escena añadiendo una pequeña pausa final a cada uno."""
    if not rutas:
        raise RuntimeError("No hay audios de escena para concatenar.")
    cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    for ruta in rutas:
        cmd += ["-i", str(ruta)]
    filtros = []
    entradas = []
    for indice in range(len(rutas)):
        filtros.append(
            f"[{indice}:a]aformat=sample_rates=44100:channel_layouts=stereo,"
            f"apad=pad_dur={pausa}[a{indice}]"
        )
        entradas.append(f"[a{indice}]")
    filtros.append(f"{''.join(entradas)}concat=n={len(rutas)}:v=0:a=1[out]")
    cmd += [
        "-filter_complex", ";".join(filtros),
        "-map", "[out]",
        "-c:a", "aac",
        "-b:a", "192k",
        str(ruta_salida),
    ]
    ejecutar(cmd, "Concatenar audio de escenas")


# ---------- Video ----------
def crear_clip_escena(
    imagen: Path,
    duracion: float,
    ruta_salida: Path,
    ancho: int,
    alto: int,
    fps: int,
    zoom_max: float,
    crf: int,
    preset: str,
) -> int:
    """Crea un clip de video silencioso con efecto zoom suave. Devuelve los frames usados."""
    frames = max(1, round(duracion * fps))
    incremento = (zoom_max - 1.0) / max(1, frames - 1)
    filtro = (
        f"zoompan=z='min(1+{incremento:.10f}*on,{zoom_max:.6f})':"
        f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
        f"d={frames}:s={ancho}x{alto}:fps={fps}"
    )
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(imagen),
        "-vf", filtro,
        "-frames:v", str(frames),
        "-c:v", "libx264",
        "-preset", preset,
        "-crf", str(crf),
        "-pix_fmt", "yuv420p",
        "-an",
        str(ruta_salida),
    ]
    ejecutar(cmd, f"Renderizar clip {ruta_salida.name}")
    return frames


def concatenar_videos(rutas: list[Path], ruta_salida: Path, directorio_temp: Path) -> None:
    lista = directorio_temp / "lista_videos.txt"
    lineas = []
    for ruta in rutas:
        ruta_abs = ruta.resolve().as_posix().replace("'", "'\\''")
        lineas.append(f"file '{ruta_abs}'")
    lista.write_text("\n".join(lineas) + "\n", encoding="utf-8")
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "concat", "-safe", "0",
        "-i", str(lista),
        "-c", "copy",
        str(ruta_salida),
    ]
    ejecutar(cmd, "Concatenar clips de video")


def unir_video_y_audio(video: Path, audio: Path, salida: Path) -> None:
    salida.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(video),
        "-i", str(audio),
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "copy",
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        "-movflags", "+faststart",
        str(salida),
    ]
    ejecutar(cmd, "Unir video y audio")


# ---------- Orquestación ----------
def generar_video(args: argparse.Namespace) -> Path:
    comprobar_ffmpeg()
    directorio = Path(args.directorio)
    if not directorio.is_dir():
        raise RuntimeError(f"No existe el directorio de salida: {directorio}")

    capitulo = args.capitulo if args.capitulo is not None else detectar_capitulo(directorio)
    ruta_storyboard = directorio / f"Capitulo_{capitulo}_storyboard.json"
    carpeta_imagenes = directorio / f"imagenes_capitulo_{capitulo}"
    ruta_audio_capitulo = directorio / f"Capitulo_{capitulo}.mp3"

    if not ruta_storyboard.exists():
        raise RuntimeError(f"No existe el storyboard: {ruta_storyboard}")
    if not carpeta_imagenes.is_dir():
        raise RuntimeError(f"No existe la carpeta de imágenes: {carpeta_imagenes}")

    escenas = cargar_storyboard(ruta_storyboard)
    ancho, alto, etiqueta = ORIENTACIONES[args.orientacion]

    # Resolver imágenes; si falta la de una escena, reutilizar la anterior/siguiente.
    imagenes_existentes = []
    for escena in escenas:
        ruta = buscar_imagen(carpeta_imagenes, escena.get("numero_escena"))
        if ruta:
            imagenes_existentes.append(ruta)
    if not imagenes_existentes:
        raise RuntimeError(f"No hay imágenes de escenas en {carpeta_imagenes}")

    escenas_imagen: list[tuple[dict, Path]] = []
    ultima_imagen: Path | None = None
    ultimo_numero: object = None
    for escena in escenas:
        numero = escena.get("numero_escena")
        ruta = buscar_imagen(carpeta_imagenes, numero)
        if ruta is None:
            if ultima_imagen is not None:
                ruta = ultima_imagen
                print(f"⚠️ Falta imagen de la escena {numero}; se reutiliza la de la escena {ultimo_numero}.")
            else:
                ruta = imagenes_existentes[0]
                print(f"⚠️ Falta imagen de la escena {numero}; se usa la primera imagen disponible ({ruta.name}).")
        else:
            ultima_imagen = ruta
            ultimo_numero = numero
        escenas_imagen.append((escena, ruta))

    # Elegir fuente de audio
    modo_audio = args.audio
    if modo_audio == "auto":
        modo_audio = "capitulo" if ruta_audio_capitulo.exists() else "escenas"
    if modo_audio == "capitulo" and not ruta_audio_capitulo.exists():
        raise RuntimeError(f"Se pidió --audio capitulo pero no existe {ruta_audio_capitulo}")

    print(f"🎬 Capítulo {capitulo}: {len(escenas_imagen)} escena(s), salida {ancho}x{alto} @ {args.fps} fps")
    print(f"🔊 Audio: {modo_audio} ({'Capitulo_' + str(capitulo) + '.mp3' if modo_audio == 'capitulo' else 'Edge TTS por escena'})")

    if args.salida:
        ruta_salida = Path(args.salida)
    else:
        ruta_salida = directorio / "videos" / f"Capitulo_{capitulo}_{etiqueta}.mp4"

    with tempfile.TemporaryDirectory(prefix=f"storytelling_video_cap{capitulo}_") as temp_str:
        temp = Path(temp_str)
        clips: list[Path] = []
        duraciones: list[float] = []

        if modo_audio == "capitulo":
            duracion_total = duracion_audio(ruta_audio_capitulo)
            pesos = [max(1, len(str(e.get("fragmento_texto") or "").split())) for e, _ in escenas_imagen]
            suma_pesos = sum(pesos)
            duraciones = [duracion_total * peso / suma_pesos for peso in pesos]
            ruta_audio_final = ruta_audio_capitulo
        else:
            audios_escena: list[Path] = []
            for indice, (escena, _) in enumerate(escenas_imagen, start=1):
                numero = escena.get("numero_escena", indice)
                texto = str(escena.get("fragmento_texto") or "").strip()
                if not texto:
                    print(f"⚠️ Escena {numero} sin fragmento_texto; se omite del video.")
                    continue
                audio_escena = temp / f"audio_escena_{numero}.mp3"
                print(f"🎙️ Generando audio de escena {numero}...")
                generar_audio_escena(texto, audio_escena, args.voz)
                duracion = duracion_audio(audio_escena) + args.pausa
                audios_escena.append(audio_escena)
                duraciones.append(duracion)
            # Filtrar escenas sin texto para que imágenes y duraciones coincidan
            escenas_con_texto = [
                (e, img) for (e, img) in escenas_imagen
                if str(e.get("fragmento_texto") or "").strip()
            ]
            escenas_imagen = escenas_con_texto
            if not audios_escena:
                raise RuntimeError("Ninguna escena tiene texto narrable.")
            ruta_audio_final = temp / "audio_completo.m4a"
            concatenar_audios(audios_escena, ruta_audio_final, args.pausa)

        # Preparar imágenes y renderizar clips
        for indice, ((escena, ruta_imagen), duracion) in enumerate(zip(escenas_imagen, duraciones), start=1):
            numero = escena.get("numero_escena", indice)
            print(f"🖼️ Escena {numero}: {duracion:.2f}s ({ruta_imagen.name})")
            imagen_adaptada = temp / f"escena_{indice}_adaptada.jpg"
            preparar_imagen(ruta_imagen, imagen_adaptada, ancho, alto)
            clip = temp / f"clip_{indice:03d}.mp4"
            crear_clip_escena(
                imagen_adaptada, duracion, clip, ancho, alto, args.fps,
                args.zoom, args.crf, args.preset,
            )
            clips.append(clip)

        print("🔗 Concatenando clips...")
        video_silencioso = temp / "video_silencioso.mp4"
        concatenar_videos(clips, video_silencioso, temp)

        print(f"🎞️ Exportando video final: {ruta_salida}")
        unir_video_y_audio(video_silencioso, ruta_audio_final, ruta_salida)

    print(f"✅ Video listo: {ruta_salida}")
    return ruta_salida


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Genera un video MP4 a partir de un capítulo de salida/pruebas.",
    )
    parser.add_argument("--capitulo", type=int, default=None, help="Número de capítulo (por defecto: el último con imágenes).")
    parser.add_argument(
        "--directorio",
        default="salida/pruebas",
        help="Directorio con los entregables del capítulo (por defecto: salida/pruebas).",
    )
    parser.add_argument(
        "--orientacion",
        choices=sorted(ORIENTACIONES),
        default="shorts",
        help="Formato del video: shorts (1080x1920, por defecto) o horizontal (1920x1080).",
    )
    parser.add_argument(
        "--audio",
        choices=("auto", "capitulo", "escenas"),
        default="auto",
        help="auto: usa Capitulo_N.mp3 si existe, si no TTS por escena; capitulo: fuerza el MP3 existente; escenas: genera TTS por escena con Edge TTS (como el ejemplo).",
    )
    parser.add_argument("--voz", default=VOZ_POR_DEFECTO, help=f"Voz de Edge TTS para --audio escenas (por defecto: {VOZ_POR_DEFECTO}).")
    parser.add_argument("--salida", default=None, help="Ruta del MP4 de salida (por defecto: <directorio>/videos/Capitulo_N_<formato>.mp4).")
    parser.add_argument("--fps", type=int, default=FPS_POR_DEFECTO, help="Frames por segundo (por defecto: 30).")
    parser.add_argument("--zoom", type=float, default=ZOOM_POR_DEFECTO, help="Zoom máximo del efecto Ken Burns (por defecto: 1.06).")
    parser.add_argument("--pausa", type=float, default=PAUSA_POR_DEFECTO, help="Pausa en segundos al final de cada escena en modo escenas (por defecto: 0.35).")
    parser.add_argument("--crf", type=int, default=CRF_POR_DEFECTO, help="Calidad x264 (menor = mejor, por defecto: 20).")
    parser.add_argument("--preset", default=PRESET_POR_DEFECTO, help="Preset de x264 (por defecto: medium).")
    return parser


def main() -> None:
    load_dotenv()
    args = construir_parser().parse_args()
    try:
        generar_video(args)
    except Exception as error:
        print(f"❌ Error: {error}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
