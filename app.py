"""
PINTOR CON LA MANO - Proyecto 4 - Estructura de Datos (TSI503)

Dibujas en el aire con el dedo índice. MediaPipe detecta la mano,
y Gradio muestra la cámara en el navegador.

Gestos:
    ÍNDICE  -> dibujar
    PUÑO    -> cambiar de color (mantener 0.8 s)
    PAZ     -> deshacer         (mantener 0.8 s)
    PALMA   -> borrar todo      (mantener 1.5 s, se puede deshacer)

Estructuras de datos:
    deque       -> guarda los últimos puntos/gestos (tamaño fijo, lo viejo sale solo)
    lista       -> trazos y puntos de cada trazo
    pila        -> historial para deshacer (lo último que hice se deshace primero)
    diccionario -> relaciona cada gesto con su acción
"""

import json
import os
import threading
import time
import urllib.request
from collections import Counter, deque

import cv2
import numpy as np
import pandas as pd

# ====================== CONSTANTES (todos los umbrales) ======================
MODEL_PATH = "hand_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
CARPETA_SESIONES = "sesiones"

ANCHO = 256                  # ancho al que se reduce cada fotograma (pequeño: servidor lento)
MIN_CONF_MANO = 0.5          # confianza mínima de MediaPipe

CALIB_FRAMES = 15            # fotogramas de calibración (menos: llegan pocos fps)
JITTER_UNIDAD = 0.004        # temblor que equivale a un paso extra de suavizado
JITTER_SEG = 0.03            # segundos extra de suavizado por cada paso
VENTANA_SEG = 0.12           # segundos que cubre el promedio de la punta del dedo
VENTANA_MAX = 8              # máximo de puntos en el promedio

FACTOR_EXT = 1.15            # dedo extendido: punta lejos de la muñeca vs. su articulación
GESTO_VENTANA = 3            # gestos recientes que votan
GESTO_MIN_VOTOS = 2          # votos mínimos para aceptar un gesto
ESPERA_SEG = {"cambiar_color": 0.8, "deshacer": 0.8, "borrar": 1.5}

MIN_MOV = 0.04               # movimiento mínimo para añadir un punto (en tamaños de mano)
MAX_SALTO = 3.0              # si la punta salta más que esto, se corta el trazo
GROSOR_REL = 0.06            # grosor = 6 % del tamaño de la mano
GROSOR_MIN, GROSOR_MAX = 3, 20
MIN_PUNTOS = 2               # trazos con menos puntos se descartan
SUBDIV = 6                   # puntos extra entre dos puntos para curvar el trazo

ACCIONES = {"INDICE": "dibujar", "PUNO": "cambiar_color",
            "PAZ": "deshacer", "PALMA": "borrar"}

COLORES = [("Rojo", (230, 57, 70)), ("Azul", (29, 78, 216)),
           ("Verde", (22, 163, 74)), ("Naranja", (249, 115, 22)),
           ("Morado", (147, 51, 234)), ("Negro", (20, 20, 20))]

DEDOS = [(8, 6), (12, 10), (16, 14), (20, 18)]   # (punta, articulación) de 4 dedos
CONEXIONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
              (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
              (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


# ====================== MEDIAPIPE ======================
_lock = threading.RLock()
_detector = None


def obtener_detector():
    """Crea el detector de manos una sola vez (descarga el modelo si falta)."""
    global _detector
    with _lock:
        if _detector is None:
            import mediapipe as mp  # noqa: F401
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
            if not os.path.exists(MODEL_PATH):
                urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
            _detector = vision.HandLandmarker.create_from_options(
                vision.HandLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
                    running_mode=vision.RunningMode.IMAGE,
                    num_hands=1,
                    min_hand_detection_confidence=MIN_CONF_MANO,
                    min_hand_presence_confidence=MIN_CONF_MANO,
                    min_tracking_confidence=MIN_CONF_MANO))
        return _detector


def detectar_mano(rgb):
    """Devuelve los 21 puntos de la mano en píxeles, o None si no hay mano."""
    import mediapipe as mp
    imagen = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    with _lock:
        resultado = obtener_detector().detect(imagen)
    if not resultado.hand_landmarks:
        return None
    h, w = rgb.shape[:2]
    return [(p.x * w, p.y * h) for p in resultado.hand_landmarks[0]]


# ====================== GESTOS ======================
def dist(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def clasificar(lm):
    """Gesto de un fotograma. Compara distancias a la muñeca, así no depende
    de qué tan lejos esté la mano de la cámara."""
    ext = [dist(lm[punta], lm[0]) > FACTOR_EXT * dist(lm[pip], lm[0])
           for punta, pip in DEDOS]
    if not any(ext):
        return "PUNO"
    if ext == [True, False, False, False]:
        return "INDICE"
    if ext == [True, True, False, False]:
        return "PAZ"
    if all(ext):
        return "PALMA"
    return "OTRO"


def voto_mayoritario(votos):
    """Gesto más repetido en la deque; si no hay mayoría, 'OTRO'."""
    gesto, n = Counter(votos).most_common(1)[0]
    return gesto if n >= GESTO_MIN_VOTOS else "OTRO"


# ====================== SESIÓN (estado de una persona) ======================
class Sesion:
    def __init__(self):
        self.t_inicio = time.time()
        self.lock = threading.Lock()      # procesa un fotograma a la vez
        self.dim = None                   # tamaño fijo de los fotogramas
        self.fps = 10.0
        self.t_frame_prev = None

        self.votos = deque(maxlen=GESTO_VENTANA)   # deque: últimos gestos
        self.buffer = deque(maxlen=VENTANA_MAX)    # deque: últimos puntos del dedo
        self.trazos = []                           # lista: trazos visibles
        self.todos = []                            # lista: todos los trazos (métricas)
        self.pila = []                             # pila: historial de deshacer

        self.trazo = None                 # trazo que se está dibujando
        self.ultimo_raw = None
        self.color = 0
        self.ver = 0                      # cambia cuando cambian los trazos
        self.cache = None                 # trazos terminados ya pintados

        self.gesto_prev = None            # para "mantener el gesto"
        self.t_gesto = time.time()
        self.disparado = False
        self.progreso = 0.0

        self.tam_ref = None               # tamaño de mano (calibración)
        self.jitter_base = 0.0            # temblor natural (calibración)
        self.seg = VENTANA_SEG
        self.ventana = 1
        self.iniciar_calibracion()

        self.frames = 0
        self.frames_con_mano = 0
        self.cambios_color = 0
        self.n_deshacer = 0
        self.n_borrar = 0

    # ---------- calibración ----------
    def iniciar_calibracion(self):
        self.calibrando = True
        self.calib_tams, self.calib_pasos, self.calib_prev = [], [], None
        self.cerrar_trazo()

    def calibrar_paso(self, lm, gesto, tam):
        """Con la palma quieta mide el tamaño de la mano y el temblor."""
        if lm is None or gesto != "PALMA":
            self.calib_prev = None
            return
        if self.calib_prev is not None:
            self.calib_pasos.append(dist(lm[8], self.calib_prev) / tam)
        self.calib_prev = lm[8]
        self.calib_tams.append(tam)
        if len(self.calib_tams) >= CALIB_FRAMES:
            self.tam_ref = float(np.median(self.calib_tams))
            self.jitter_base = float(np.mean(self.calib_pasos)) if self.calib_pasos else 0.0
            # más temblor -> más suavizado
            self.seg = VENTANA_SEG + (self.jitter_base / JITTER_UNIDAD) * JITTER_SEG
            self.buffer.clear()
            self.votos.clear()
            self.calibrando = False

    # ---------- trazos ----------
    def dibujar_paso(self, lm, tam):
        punta = lm[8]
        if self.trazo is not None and dist(punta, self.ultimo_raw) > MAX_SALTO * tam:
            self.cerrar_trazo()           # salto raro: se corta el trazo
        self.buffer.append(punta)
        # con pocos fps se promedian pocos puntos (si no, el trazo se atrasa)
        self.ventana = int(np.clip(round(self.fps * self.seg), 1, VENTANA_MAX))
        recientes = list(self.buffer)[-self.ventana:]
        suav = (sum(p[0] for p in recientes) / len(recientes),
                sum(p[1] for p in recientes) / len(recientes))

        if self.trazo is None:            # empieza un trazo nuevo
            grosor = int(np.clip(round(GROSOR_REL * tam), GROSOR_MIN, GROSOR_MAX))
            self.trazo = {"color": self.color, "grosor": grosor, "puntos": [suav],
                          "len_raw": 0.0, "len_suav": 0.0,
                          "t0": time.time(), "t1": None}
            self.ultimo_raw = punta
            return
        self.trazo["len_raw"] += dist(punta, self.ultimo_raw) / tam
        self.ultimo_raw = punta
        ultimo = self.trazo["puntos"][-1]
        if dist(suav, ultimo) >= MIN_MOV * tam:      # ignora micro-movimientos
            self.trazo["len_suav"] += dist(suav, ultimo) / tam
            self.trazo["puntos"].append(suav)

    def cerrar_trazo(self):
        t, self.trazo = self.trazo, None
        self.buffer.clear()
        if t is not None and len(t["puntos"]) >= MIN_PUNTOS:
            t["t1"] = time.time()
            self.trazos.append(t)
            self.todos.append(t)
            self.pila.append(("agregar", t))
            self.ver += 1

    # ---------- acciones ----------
    def cambiar_color(self):
        self.color = (self.color + 1) % len(COLORES)
        self.cambios_color += 1

    def deshacer(self):
        if not self.pila:
            return
        operacion, dato = self.pila.pop()
        if operacion == "agregar":
            self.trazos.pop()             # quita el último trazo
        else:
            self.trazos.extend(dato)      # devuelve lo que se había borrado
        self.n_deshacer += 1
        self.ver += 1

    def borrar(self):
        self.cerrar_trazo()
        if self.trazos:
            self.pila.append(("borrar", list(self.trazos)))   # así se puede deshacer
            self.trazos.clear()
            self.n_borrar += 1
            self.ver += 1

    def actualizar(self, lm, tam, gesto, ahora):
        """Ejecuta la acción del gesto actual."""
        if gesto != self.gesto_prev:      # gesto nuevo: reinicia el cronómetro
            self.gesto_prev, self.t_gesto, self.disparado = gesto, ahora, False
        accion = ACCIONES.get(gesto)      # diccionario gesto -> acción
        self.progreso = 0.0
        if accion == "dibujar" and lm is not None:
            self.dibujar_paso(lm, tam)
            return
        self.cerrar_trazo()
        if accion in ESPERA_SEG and not self.disparado:
            self.progreso = min(1.0, (ahora - self.t_gesto) / ESPERA_SEG[accion])
            if self.progreso >= 1.0:      # lo mantuvo el tiempo suficiente
                getattr(self, accion)()
                self.disparado, self.progreso = True, 0.0

    # ---------- métricas (solo números) ----------
    def metricas(self):
        filas = []
        for i, t in enumerate(self.todos, 1):
            dur = t["t1"] - t["t0"]
            red = 100 * (1 - t["len_suav"] / t["len_raw"]) if t["len_raw"] > 0 else 0.0
            filas.append({
                "trazo": i, "color": COLORES[t["color"]][0], "grosor_px": t["grosor"],
                "puntos": len(t["puntos"]), "longitud_rel": round(t["len_suav"], 3),
                "duracion_s": round(dur, 2),
                "velocidad_rel_s": round(t["len_suav"] / dur, 3) if dur > 0 else 0.0,
                "temblor_reducido_pct": round(red, 1)})
        df = pd.DataFrame(filas, columns=[
            "trazo", "color", "grosor_px", "puntos", "longitud_rel",
            "duracion_s", "velocidad_rel_s", "temblor_reducido_pct"])
        resumen = {
            "duracion_sesion_s": round(time.time() - self.t_inicio, 1),
            "fotogramas": self.frames,
            "pct_fotogramas_con_mano": round(100 * self.frames_con_mano / self.frames, 1) if self.frames else 0.0,
            "trazos_dibujados": len(df),
            "longitud_total_rel": round(float(df["longitud_rel"].sum()), 3) if len(df) else 0.0,
            "temblor_reducido_medio_pct": round(float(df["temblor_reducido_pct"].mean()), 1) if len(df) else 0.0,
            "cambios_de_color": self.cambios_color,
            "deshacer": self.n_deshacer,
            "borrados": self.n_borrar,
            "tam_mano_ref_px": round(self.tam_ref, 1) if self.tam_ref else None,
            "temblor_base_rel": round(self.jitter_base, 4)}
        return df, resumen

    def guardar(self):
        """Guarda el DataFrame y el resumen en un JSON (nunca video ni fotos)."""
        df, resumen = self.metricas()
        os.makedirs(CARPETA_SESIONES, exist_ok=True)
        ruta = os.path.join(CARPETA_SESIONES, f"sesion_{time.strftime('%Y%m%d_%H%M%S')}.json")
        with open(ruta, "w", encoding="utf-8") as f:
            json.dump({"resumen": resumen, "trazos": df.to_dict(orient="records")},
                      f, ensure_ascii=False, indent=2,
                      default=lambda o: o.item() if hasattr(o, "item") else str(o))
        return df, resumen, ruta


# ====================== PROCESAR UN FOTOGRAMA ======================
def texto(img, txt, pos):
    cv2.putText(img, txt, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, txt, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def curva(puntos):
    """Une los puntos con una curva suave (Catmull-Rom)."""
    p = np.array(puntos, np.float32)
    if len(p) < 3:
        return p
    ext = np.vstack([p[0], p, p[-1]])
    ts = np.linspace(0, 1, SUBDIV, endpoint=False, dtype=np.float32)[:, None]
    salida = []
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
        salida.append(0.5 * (2 * p1 + (-p0 + p2) * ts +
                             (2 * p0 - 5 * p1 + 4 * p2 - p3) * ts ** 2 +
                             (-p0 + 3 * p1 - 3 * p2 + p3) * ts ** 3))
    salida.append(p[-1][None, :])
    return np.vstack(salida)


def pintar_trazo(t, lienzo, mascara):
    pts = np.round(curva(t["puntos"])).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(lienzo, [pts], False, COLORES[t["color"]][1], t["grosor"], cv2.LINE_AA)
    cv2.polylines(mascara, [pts], False, 255, t["grosor"])


def procesar_frame(s, rgb):
    """Recibe un fotograma RGB y devuelve (vista, lienzo, texto de estado)."""
    ahora = time.time()
    rgb = cv2.flip(rgb, 1)                          # efecto espejo
    if s.dim is None:
        h0, w0 = rgb.shape[:2]
        s.dim = (ANCHO, int(round(h0 * ANCHO / w0)))
    rgb = cv2.resize(rgb, s.dim)
    s.frames += 1
    if s.t_frame_prev is not None and ahora > s.t_frame_prev:   # fps reales
        s.fps = 0.8 * s.fps + 0.2 * float(np.clip(1 / (ahora - s.t_frame_prev), 1, 60))
    s.t_frame_prev = ahora

    # 1) detectar mano y gesto
    lm = detectar_mano(rgb)
    tam, crudo = None, "NINGUNO"
    if lm is not None:
        s.frames_con_mano += 1
        tam = dist(lm[0], lm[9])                    # muñeca -> base del dedo medio
        crudo = clasificar(lm)
    s.votos.append(crudo)
    gesto = voto_mayoritario(s.votos)

    # 2) calibrar o actualizar el dibujo
    if s.calibrando:
        s.calibrar_paso(lm, crudo, tam)
    else:
        s.actualizar(lm, tam, gesto, ahora)

    # 3) pintar: los trazos terminados se pintan una vez (cache)
    h, w = rgb.shape[:2]
    if s.cache is None or s.cache[0] != s.ver:
        base, base_m = np.full((h, w, 3), 255, np.uint8), np.zeros((h, w), np.uint8)
        for t in s.trazos:
            pintar_trazo(t, base, base_m)
        s.cache = (s.ver, base, base_m)
    lienzo, mascara = s.cache[1].copy(), s.cache[2].copy()
    if s.trazo:
        pintar_trazo(s.trazo, lienzo, mascara)
    vista = rgb.copy()
    vista[mascara > 0] = lienzo[mascara > 0]

    nombre, col = COLORES[s.color]
    if lm is not None:
        for a, b in CONEXIONES:                     # esqueleto
            cv2.line(vista, tuple(map(int, lm[a])), tuple(map(int, lm[b])), (255, 255, 255), 1, cv2.LINE_AA)
        cv2.circle(vista, tuple(map(int, lm[8])), 8, col, 2, cv2.LINE_AA)

    if s.calibrando:
        avance = len(s.calib_tams) / CALIB_FRAMES
        texto(vista, "CALIBRANDO: palma abierta y quieta", (8, 20))
        cv2.rectangle(vista, (8, h - 20), (8 + int(150 * avance), h - 8), (255, 255, 255), -1)
        estado = f"Calibrando... {int(avance * 100)} %. Muestra la palma abierta y quieta."
    else:
        texto(vista, f"Color: {nombre}  Gesto: {gesto}", (8, 20))
        if s.progreso > 0:                          # barra de "mantén el gesto"
            cv2.rectangle(vista, (8, h - 20), (8 + int(150 * s.progreso), h - 8), col, -1)
        estado = f"Gesto: {gesto} · Color: {nombre} · Trazos: {len(s.trazos)} · {s.fps:.0f} fps"
    return vista, lienzo, estado


# ====================== GRADIO ======================
def construir_demo():
    import gradio as gr

    def al_fotograma(frame, s):
        s = s or Sesion()
        # si aún se procesa un fotograma, este se descarta (evita retraso y desorden)
        if frame is None or not s.lock.acquire(blocking=False):
            return gr.skip(), gr.skip(), gr.skip(), s
        try:
            vista, lienzo, estado = procesar_frame(s, frame)
        finally:
            s.lock.release()
        if s.frames % 4:                            # el dibujo aparte se manda cada 4
            lienzo = gr.skip()
        return vista, lienzo, estado, s

    def boton(metodo):
        def f(s):
            s = s or Sesion()
            getattr(s, metodo)()
            return s
        return f

    def al_guardar(s):
        return (s or Sesion()).guardar()

    with gr.Blocks(title="Pintor con la mano") as demo:
        gr.Markdown(
            "# Pintor con la mano\n"
            "1. Permite la cámara y muestra la **palma abierta y quieta** para calibrar.\n"
            "2. **Índice** = dibujar · **Puño** (0.8 s) = color · **Paz ✌** (0.8 s) = deshacer · "
            "**Palma** (1.5 s) = borrar todo.\n"
            "3. También puedes usar los botones. Solo se guardan números, nunca video ni fotos.")
        sesion = gr.State(None)
        # La cámara se ve pequeña (la pinta el navegador); el esqueleto va en la imagen grande.
        gr.HTML("<style>#cam{max-width:170px !important;} #cam video{max-height:110px;}</style>")
        with gr.Row():
            salida = gr.Image(label="Cámara con esqueleto", streaming=False, format="jpeg")
            lienzo = gr.Image(label="Tu dibujo (botón de descarga arriba a la derecha)")
        try:    # Gradio 6
            entrada = gr.Image(sources=["webcam"], streaming=True, label="Tu cámara",
                               elem_id="cam", webcam_options=gr.WebcamOptions(mirror=False))
        except (TypeError, AttributeError):    # Gradio 4 / 5
            entrada = gr.Image(sources=["webcam"], streaming=True, label="Tu cámara",
                               elem_id="cam", mirror_webcam=False)
        estado = gr.Textbox(label="Estado", interactive=False)
        with gr.Row():
            b_color = gr.Button("Cambiar color")
            b_des = gr.Button("Deshacer")
            b_bor = gr.Button("Borrar todo")
            b_cal = gr.Button("Recalibrar")
            b_gua = gr.Button("Guardar métricas", variant="primary")
        tabla = gr.Dataframe(label="Métricas por trazo (DataFrame)")
        resumen = gr.JSON(label="Resumen de la sesión")
        archivo = gr.File(label="JSON de la sesión")

        entrada.stream(al_fotograma, [entrada, sesion], [salida, lienzo, estado, sesion],
                       stream_every=0.25, time_limit=900, concurrency_limit=8,
                       show_progress="hidden")
        b_color.click(boton("cambiar_color"), sesion, sesion)
        b_des.click(boton("deshacer"), sesion, sesion)
        b_bor.click(boton("borrar"), sesion, sesion)
        b_cal.click(boton("iniciar_calibracion"), sesion, sesion)
        b_gua.click(al_guardar, sesion, [tabla, resumen, archivo])
    return demo


if __name__ == "__main__":
    # El modelo se carga en segundo plano para que el puerto abra de inmediato
    # (Render cancela el despliegue si el puerto tarda demasiado en abrirse)
    threading.Thread(target=obtener_detector, daemon=True).start()
    # Render indica el puerto con la variable PORT y exige escuchar en 0.0.0.0
    construir_demo().launch(server_name="0.0.0.0",
                            server_port=int(os.environ.get("PORT", 7860)))
