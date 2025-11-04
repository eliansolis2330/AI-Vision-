import cv2
import os
import csv
import json
import numpy as np
from pathlib import Path
from datetime import datetime
from ultralytics import YOLO

# --- 1. CONFIGURACIÓN INICIAL ---
MODEL_PATH = '/Users/admin/PycharmProjects/AI ADS/bestpersonas.pt'
REPORT_DIR = Path.home() / 'Documents' / 'exhibitorStatsReports'
VIDEO_SOURCE = 0

# Archivos de Log
ROI_FILE = REPORT_DIR / 'exhibitor_rois.json'
TRAFFIC_LOG_FILE = REPORT_DIR / 'exhibitor_traffic_log.csv'
STAND_LOG_FILE = REPORT_DIR / 'exhibitor_stand_log.csv'
HEATMAP_DATA_FILE = REPORT_DIR / 'exhibitor_heatmap_data.npy'

# Configuración de Métricas
TRAFFIC_LOG_INTERVAL_SECONDS = 60  # Cada cuanto loggear el tráfico general
STALENESS_TIMEOUT_SECONDS = 5.0  # Segundos para considerar que un ID se "fue" de un stand

# --- 2. INICIALIZACIÓN ---
os.makedirs(REPORT_DIR, exist_ok=True)
print(f"INFO: Guardando logs en: {REPORT_DIR}")

# Cargar ROIs
try:
    with open(ROI_FILE, 'r') as f:
        ROIS = json.load(f)
    if not ROIS:
        print(f"Error: El archivo ROI {ROI_FILE} está vacío.")
        exit()
    print(f"INFO: {len(ROIS)} Zonas (Stands) cargadas exitosamente.")
except FileNotFoundError:
    print(f"Error: No se encontró el archivo {ROI_FILE}. Ejecuta 'exhibitor_setup.py' primero.")
    exit()

# (Crear archivos CSV si no existen)
if not TRAFFIC_LOG_FILE.exists():
    with open(TRAFFIC_LOG_FILE, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['timestamp', 'total_people_in_pasillo'])

if not STAND_LOG_FILE.exists():
    with open(STAND_LOG_FILE, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['timestamp', 'track_id', 'stand_name', 'event_type'])  # event_type = 'enter' o 'exit'

# (Cargar modelo y cámara)
model = YOLO(MODEL_PATH)
cap = cv2.VideoCapture(VIDEO_SOURCE)
if not cap.isOpened():
    print(f"Error: No se pudo abrir la fuente de video {VIDEO_SOURCE}")
    exit()
ret, frame = cap.read()
if not ret:
    print("Error: No se pudo leer el primer frame.")
    exit()
FRAME_HEIGHT, FRAME_WIDTH, _ = frame.shape

# --- 3. VARIABLES DE ESTADO ---
heatmap_accumulator = np.zeros((FRAME_HEIGHT, FRAME_WIDTH), dtype=np.float32)

# Diccionario para rastrear el estado de cada persona
# visitor_state[track_id] = {"current_stand": "Stand_A", "last_seen": datetime, "last_pos": (x,y)}
visitor_state = {}

last_traffic_log_time = datetime.now()
print("INFO: Iniciando análisis de pasillo de expositores. Presiona 'q' para salir.")


# --- 4. FUNCIONES DE AYUDA ---
def get_stand_for_point(x, y):
    """Revisa si un punto (x,y) está dentro de alguna ROI (stand)"""
    for roi in ROIS:
        x1, y1, x2, y2 = roi["coords"]
        if x1 < x < x2 and y1 < y < y2:
            return roi["name"]
    return None  # El punto está en el "pasillo", no en un stand


def log_stand_event(track_id, stand_name, event_type):
    """Registra una entrada o salida de un stand en el CSV"""
    timestamp = datetime.now().isoformat()
    print(f"EVENTO: ID {track_id} {event_type} Stand '{stand_name}'")
    try:
        with open(STAND_LOG_FILE, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([timestamp, track_id, stand_name, event_type])
    except Exception as e:
        print(f"Error al escribir en CSV (Stand): {e}")


def log_traffic_count(person_count):
    """Registra el conteo total de personas en el pasillo"""
    timestamp = datetime.now().isoformat()
    try:
        with open(TRAFFIC_LOG_FILE, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([timestamp, person_count])
    except Exception as e:
        print(f"Error al escribir en CSV (Traffic): {e}")


# --- 5. BUCLE PRINCIPAL ---
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        current_time = datetime.now()

        # Dibujar las ROIs en el frame
        for roi in ROIS:
            x1, y1, x2, y2 = roi["coords"]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, roi["name"], (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # --- 6. Detección y Seguimiento ---
        results = model.track(frame, persist=True, tracker="bytetrack.yaml", classes=[0], verbose=False)

        current_frame_track_ids = set()

        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.cpu().numpy().astype(int)

            for box, track_id in zip(boxes, track_ids):
                current_frame_track_ids.add(track_id)
                x1, y1, x2, y2 = box.astype(int)

                # Punto de interés: "pies" de la persona
                foot_point_x = int((x1 + x2) / 2)
                foot_point_y = int(y2)

                # --- 7. Lógica de Heatmap (General) ---
                if 0 <= foot_point_x < FRAME_WIDTH and 0 <= foot_point_y < FRAME_HEIGHT:
                    heatmap_accumulator[foot_point_y, foot_point_x] += 1

                # --- 8. Lógica de Interés en Stands (ROI) ---
                current_stand = get_stand_for_point(foot_point_x, foot_point_y)

                if track_id not in visitor_state:
                    # Persona nueva
                    if current_stand:
                        # Apareció por primera vez DENTRO de un stand
                        log_stand_event(track_id, current_stand, 'enter')
                    visitor_state[track_id] = {"current_stand": current_stand, "last_seen": current_time,
                                               "last_pos": (foot_point_x, foot_point_y)}

                else:
                    # Persona ya registrada
                    prev_stand = visitor_state[track_id]["current_stand"]

                    if current_stand != prev_stand:
                        # ¡Hubo una transición!
                        if prev_stand:
                            # Salió del stand anterior
                            log_stand_event(track_id, prev_stand, 'exit')
                        if current_stand:
                            # Entró a un nuevo stand
                            log_stand_event(track_id, current_stand, 'enter')

                    # Actualizar estado
                    visitor_state[track_id]["current_stand"] = current_stand
                    visitor_state[track_id]["last_seen"] = current_time
                    visitor_state[track_id]["last_pos"] = (foot_point_x, foot_point_y)

                # Visualización
                color = (0, 0, 255) if current_stand else (255, 0, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"ID: {track_id}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

        # --- 9. Lógica de "Staleness" (IDs que desaparecieron) ---
        ids_to_remove = set()
        for track_id, data in visitor_state.items():
            if track_id not in current_frame_track_ids:
                # El ID no está en el frame. ¿Ha pasado el timeout?
                time_since_last_seen = (current_time - data["last_seen"]).total_seconds()

                if time_since_last_seen > STALENESS_TIMEOUT_SECONDS:
                    # Se considera "ido"
                    if data["current_stand"]:
                        # Estaba en un stand cuando desapareció, registrar su salida
                        log_stand_event(track_id, data["current_stand"], 'exit')
                    ids_to_remove.add(track_id)

        for track_id in ids_to_remove:
            del visitor_state[track_id]

        # --- 10. Lógica de Registro de Tráfico (cada X segundos) ---
        total_people_now = len(visitor_state)
        if (current_time - last_traffic_log_time).total_seconds() >= TRAFFIC_LOG_INTERVAL_SECONDS:
            log_traffic_count(total_people_now)
            last_traffic_log_time = current_time

        # --- 11. Mostrar Resultados en Pantalla ---
        cv2.putText(frame, f"Personas en Pasillo: {total_people_now}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)

        cv2.imshow("Exhibitor Stats - Analisis de Pasillo (Presiona 'q' para salir)", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("INFO: Saliendo del programa...")
            break

finally:
    # --- 12. Limpieza y Guardado Final ---
    print("INFO: Realizando limpieza...")
    cap.release()
    cv2.destroyAllWindows()

    # Registrar salida de todos los que quedaron "dentro"
    current_time = datetime.now()
    for track_id, data in visitor_state.items():
        if data["current_stand"]:
            log_stand_event(track_id, data["current_stand"], 'exit')

    try:
        print(f"INFO: Guardando datos del heatmap en {HEATMAP_DATA_FILE}...")
        np.save(HEATMAP_DATA_FILE, heatmap_accumulator)
        print("INFO: Datos del heatmap guardados.")
    except Exception as e:
        print(f"Error al guardar el heatmap: {e}")

    print("Proceso de logging de expositores finalizado.")