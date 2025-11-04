import cv2
import os
import csv
import numpy as np
import sys  # <--- NUEVA IMPORTACIÓN
from pathlib import Path
from datetime import datetime, timedelta
from ultralytics import YOLO

# --- Validar que recibimos un ID de conferencia ---
if len(sys.argv) < 2:
    print("Error: Se necesita un ID de conferencia. Ej: python audience_logger.py C01")
    sys.exit()

CONF_ID = sys.argv[1]  # <--- NUEVO: Ej: "C01"
print(f"INFO: Iniciando logger para Conferencia ID: {CONF_ID}")

# --- 1. CONFIGURACIÓN INICIAL ---
MODEL_PATH = '/Users/admin/PycharmProjects/AI ADS/bestpersonas.pt'
REPORT_DIR = Path.home() / 'Documents' / 'audienceStatsReports'
VIDEO_SOURCE = 0

# --- Rutas de Archivos de Log (AHORA SON ÚNICAS) ---
COUNT_LOG_FILE = REPORT_DIR / f'count_log_{CONF_ID}.csv'
DURATION_LOG_FILE = REPORT_DIR / f'duration_log_{CONF_ID}.csv'
HEATMAP_DATA_FILE = REPORT_DIR / f'heatmap_data_{CONF_ID}.npy'

# --- Configuración de Métricas ---
COUNT_LOG_INTERVAL_SECONDS = 60
STALENESS_TIMEOUT_SECONDS = 10.0

# --- 2. INICIALIZACIÓN ---
os.makedirs(REPORT_DIR, exist_ok=True)
print(f"INFO: Guardando reportes en: {REPORT_DIR}")

# (El resto del script es EXACTAMENTE el que me pasaste)
# (Crear CSV de Conteo...)
if not COUNT_LOG_FILE.exists():
    with open(COUNT_LOG_FILE, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['timestamp', 'person_count'])

# (Crear CSV de Duración...)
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
    sys.exit()

ret, frame = cap.read()
if not ret:
    print("Error: No se pudo leer el primer frame.")
    sys.exit()

FRAME_HEIGHT, FRAME_WIDTH, _ = frame.shape

# --- 3. INICIALIZACIÓN DE VARIABLES DE ESTADO ---
heatmap_accumulator = np.zeros((FRAME_HEIGHT, FRAME_WIDTH), dtype=np.float32)
live_audience = {}
last_count_log_time = datetime.now() - timedelta(seconds=COUNT_LOG_INTERVAL_SECONDS)

print(f"INFO: [{CONF_ID}] Análisis de audiencia INICIADO. Presiona 'q' para salir (si se ejecuta manualmente).")


# --- 4. FUNCIÓN PARA REGISTRAR EN CSV (DURACIÓN) ---
def log_duration(track_id, first_seen, last_seen):
    duration_seconds = (last_seen - first_seen).total_seconds()
    if duration_seconds > 15:
        # (El resto de la función es idéntica)
        print(f"INFO [{CONF_ID}]: Registrando estancia para ID {track_id}. Duración: {duration_seconds:.1f} seg")
        try:
            with open(DURATION_LOG_FILE, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([track_id, first_seen.isoformat(), last_seen.isoformat(), duration_seconds])
        except Exception as e:
            print(f"Error al escribir en CSV (Duración): {e}")


# --- 5. FUNCIÓN PARA REGISTRAR EN CSV (CONTEO) ---
def log_count(person_count):
    # (El resto de la función es idéntica)
    timestamp = datetime.now().isoformat()
    print(f"INFO [{CONF_ID}]: Registrando conteo de audiencia: {person_count}")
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
            print(f"WARN [{CONF_ID}]: Se terminó el video o hubo un error.")
            break

        current_time = datetime.now()

        # (El resto del bucle: Detección, Lógica de Heatmap, Lógica de Duración,
        # Lógica de Staleness, Lógica de Registro de Conteo... todo es idéntico)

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
                bottom_center_x = int((x1 + x2) / 2)
                bottom_center_y = int(y2)
                if 0 <= bottom_center_x < FRAME_WIDTH and 0 <= bottom_center_y < FRAME_HEIGHT:
                    heatmap_accumulator[bottom_center_y, bottom_center_x] += 1
                # --- 9. Lógica de Duración ---
                if track_id not in live_audience:
                    live_audience[track_id] = {"first_seen": current_time, "last_seen": current_time}
                else:
                    live_audience[track_id]["last_seen"] = current_time
                # Visualización en pantalla
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.putText(frame, f"ID: {track_id}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

        # --- 10. Lógica de "Staleness" (IDs que desaparecieron) ---
        ids_to_remove = set()
        for track_id, data in live_audience.items():
            if track_id not in current_frame_track_ids:
                time_since_last_seen = (current_time - data["last_seen"]).total_seconds()
                if time_since_last_seen > STALENESS_TIMEOUT_SECONDS:
                    log_duration(track_id, data["first_seen"], data["last_seen"])
                    ids_to_remove.add(track_id)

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

        cv2.imshow(f"Audience Stats - {CONF_ID} (Presiona 'q' para salir)", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print(f"INFO [{CONF_ID}]: Saliendo del programa...")
            break

finally:
    # --- 13. Limpieza y Guardado Final ---
    print(f"INFO [{CONF_ID}]: Realizando limpieza...")
    cap.release()
    cv2.destroyAllWindows()

    print(f"INFO [{CONF_ID}]: Registrando estancias finales...")
    current_time = datetime.now()
    for track_id, data in live_audience.items():
        log_duration(track_id, data["first_seen"], current_time)

    try:
        print(f"INFO [{CONF_ID}]: Guardando datos del heatmap en {HEATMAP_DATA_FILE}...")
        np.save(HEATMAP_DATA_FILE, heatmap_accumulator)
        print(f"INFO [{CONF_ID}]: Datos del heatmap guardados.")
    except Exception as e:
        print(f"Error al guardar el heatmap: {e}")

    print(f"Proceso de logging de audiencia {CONF_ID} finalizado.")