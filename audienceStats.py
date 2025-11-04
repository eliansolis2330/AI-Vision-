import cv2
import os
import csv
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from ultralytics import YOLO

# --- 1. CONFIGURACIÓN INICIAL ---
MODEL_PATH = '/Users/admin/PycharmProjects/AI ADS/doorStats/bestpersonas.pt'
REPORT_DIR = Path.home() / 'Documents' / 'audienceStatsReports'
VIDEO_SOURCE = 0  # 0 para webcam

# --- Rutas de Archivos de Log ---
COUNT_LOG_FILE = REPORT_DIR / 'audience_count_log.csv'
DURATION_LOG_FILE = REPORT_DIR / 'audience_duration_log.csv'
HEATMAP_DATA_FILE = REPORT_DIR / 'heatmap_data.npy'  # Guardará el array de NumPy

# --- Configuración de Métricas ---
# Con qué frecuencia (en seg) registramos el conteo de audiencia
COUNT_LOG_INTERVAL_SECONDS = 60

# Cuántos segundos (en seg) debe desaparecer un ID para considerarlo "ido"
STALENESS_TIMEOUT_SECONDS = 10.0

# --- 2. INICIALIZACIÓN ---
os.makedirs(REPORT_DIR, exist_ok=True)
print(f"INFO: Guardando reportes en: {REPORT_DIR}")

# Crear CSV de Conteo si no existe
if not COUNT_LOG_FILE.exists():
    with open(COUNT_LOG_FILE, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['timestamp', 'person_count'])

# Crear CSV de Duración si no existe
if not DURATION_LOG_FILE.exists():
    with open(DURATION_LOG_FILE, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['track_id', 'first_seen', 'last_seen', 'duration_seconds'])

# Cargar el modelo YOLO
model = YOLO(MODEL_PATH)

# Iniciar captura de video
cap = cv2.VideoCapture(VIDEO_SOURCE)
if not cap.isOpened():
    print(f"Error: No se pudo abrir la fuente de video {VIDEO_SOURCE}")
    exit()

ret, frame = cap.read()
if not ret:
    print("Error: No se pudo leer el primer frame.")
    exit()

FRAME_HEIGHT, FRAME_WIDTH, _ = frame.shape

# --- 3. INICIALIZACIÓN DE VARIABLES DE ESTADO ---

# Acumulador para el Heatmap (mapa de calor)
heatmap_accumulator = np.zeros((FRAME_HEIGHT, FRAME_WIDTH), dtype=np.float32)

# Diccionario para rastrear la duración de la audiencia
# live_audience[track_id] = {"first_seen": datetime, "last_seen": datetime}
live_audience = {}

# Temporizador para el log de conteo
last_count_log_time = datetime.now() - timedelta(seconds=COUNT_LOG_INTERVAL_SECONDS)

print("INFO: Iniciando análisis de audiencia. Presiona 'q' para salir.")


# --- 4. FUNCIÓN PARA REGISTRAR EN CSV (DURACIÓN) ---
def log_duration(track_id, first_seen, last_seen):
    duration_seconds = (last_seen - first_seen).total_seconds()
    # Solo registrar estancias significativas (más de 15 segundos)
    if duration_seconds > 15:
        print(f"INFO: Registrando estancia para ID {track_id}. Duración: {duration_seconds:.1f} seg")
        try:
            with open(DURATION_LOG_FILE, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([track_id, first_seen.isoformat(), last_seen.isoformat(), duration_seconds])
        except Exception as e:
            print(f"Error al escribir en CSV (Duración): {e}")


# --- 5. FUNCIÓN PARA REGISTRAR EN CSV (CONTEO) ---
def log_count(person_count):
    timestamp = datetime.now().isoformat()
    print(f"INFO: Registrando conteo de audiencia: {person_count}")
    try:
        with open(COUNT_LOG_FILE, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([timestamp, person_count])
    except Exception as e:
        print(f"Error al escribir en CSV (Conteo): {e}")


# --- 6. BUCLE PRINCIPAL DE PROCESAMIENTO ---
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("WARN: Se terminó el video o hubo un error.")
            break

        current_time = datetime.now()

        # --- 7. Detección y Seguimiento ---
        results = model.track(frame, persist=True, tracker="bytetrack.yaml", classes=[0], verbose=False)

        current_frame_track_ids = set()

        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.cpu().numpy().astype(int)

            for box, track_id in zip(boxes, track_ids):
                current_frame_track_ids.add(track_id)

                # --- 8. Lógica de Heatmap ---
                x1, y1, x2, y2 = box.astype(int)
                # Punto central inferior (donde están los "pies" o el asiento)
                bottom_center_x = int((x1 + x2) / 2)
                bottom_center_y = int(y2)

                # Asegurarse de que el punto esté dentro de los límites
                if 0 <= bottom_center_x < FRAME_WIDTH and 0 <= bottom_center_y < FRAME_HEIGHT:
                    heatmap_accumulator[bottom_center_y, bottom_center_x] += 1

                # --- 9. Lógica de Duración ---
                if track_id not in live_audience:
                    # Persona nueva detectada
                    live_audience[track_id] = {"first_seen": current_time, "last_seen": current_time}
                else:
                    # Persona existente actualizada
                    live_audience[track_id]["last_seen"] = current_time

                # Visualización en pantalla
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.putText(frame, f"ID: {track_id}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

        # --- 10. Lógica de "Staleness" (IDs que desaparecieron) ---
        # Revisa qué IDs del diccionario "live" no se vieron en este frame
        ids_to_remove = set()
        for track_id, data in live_audience.items():
            if track_id not in current_frame_track_ids:
                # El ID no está en el frame actual. ¿Ha pasado el timeout?
                time_since_last_seen = (current_time - data["last_seen"]).total_seconds()

                if time_since_last_seen > STALENESS_TIMEOUT_SECONDS:
                    # Se considera "ido". Registrar su duración y marcar para borrar.
                    log_duration(track_id, data["first_seen"], data["last_seen"])
                    ids_to_remove.add(track_id)

        # Limpiar el diccionario de IDs "idos"
        for track_id in ids_to_remove:
            del live_audience[track_id]

        # --- 11. Lógica de Registro de Conteo (cada X segundos) ---
        if (current_time - last_count_log_time).total_seconds() >= COUNT_LOG_INTERVAL_SECONDS:
            current_person_count = len(live_audience)
            log_count(current_person_count)
            last_count_log_time = current_time

        # --- 12. Mostrar Resultados en Pantalla ---
        current_person_count_display = len(live_audience)
        cv2.putText(frame, f"Personas en Audiencia: {current_person_count_display}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)

        # Mostrar un heatmap simple en tiempo real (opcional, puede ser lento)
        # heatmap_vis = cv2.normalize(heatmap_accumulator, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        # heatmap_vis = cv2.applyColorMap(heatmap_vis, cv2.COLORMAP_JET)
        # frame = cv2.addWeighted(frame, 0.7, heatmap_vis, 0.3, 0)

        cv2.imshow("Audience Stats - Analisis de Audiencia (Presiona 'q' para salir)", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("INFO: Saliendo del programa...")
            break

finally:
    # --- 13. Limpieza y Guardado Final ---
    print("INFO: Realizando limpieza...")
    cap.release()
    cv2.destroyAllWindows()

    # Registrar la duración de las personas que "quedaron" al cerrar
    print("INFO: Registrando estancias finales...")
    current_time = datetime.now()
    for track_id, data in live_audience.items():
        # Si no se ha ido, asumimos que se fue "ahora"
        log_duration(track_id, data["first_seen"], current_time)

    # Guardar el array del heatmap
    try:
        print(f"INFO: Guardando datos del heatmap en {HEATMAP_DATA_FILE}...")
        np.save(HEATMAP_DATA_FILE, heatmap_accumulator)
        print("INFO: Datos del heatmap guardados.")
    except Exception as e:
        print(f"Error al guardar el heatmap: {e}")

    print("Proceso de logging de audiencia finalizado.")