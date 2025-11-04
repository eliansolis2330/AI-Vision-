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
HEATMAP_DATA_FILE = REPORT_DIR / 'heatmap_data.npy'  # Para el reporte final

# --- Configuración de Métricas ---
COUNT_LOG_INTERVAL_SECONDS = 60
STALENESS_TIMEOUT_SECONDS = 10.0

# --- NUEVA: Configuración del Heatmap de Bloques (Simple) ---
DECAY_FACTOR = 0.92  # Cuánto se "enfría" el mapa (más bajo = enfría más rápido)
HEAT_BURST = 15  # Cuánto "calor" añade cada box por frame

# --- 2. INICIALIZACIÓN ---
os.makedirs(REPORT_DIR, exist_ok=True)
print(f"INFO: Guardando reportes en: {REPORT_DIR}")

# (Creación de archivos CSV... igual que antes)
if not COUNT_LOG_FILE.exists():
    with open(COUNT_LOG_FILE, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['timestamp', 'person_count'])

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

# Acumulador para el Reporte Final (persistente, sin cambios)
heatmap_accumulator = np.zeros((FRAME_HEIGHT, FRAME_WIDTH), dtype=np.float32)

# *** NUEVO: Acumulador para el Heatmap Visual (dinámico) ***
heatmap_visual = np.zeros((FRAME_HEIGHT, FRAME_WIDTH), dtype=np.float32)

# Diccionario para rastrear la duración de la audiencia
live_audience = {}

# Temporizador para el log de conteo
last_count_log_time = datetime.now() - timedelta(seconds=COUNT_LOG_INTERVAL_SECONDS)

print("INFO: Iniciando análisis de audiencia (CON HEATMAP DE BLOQUES). Presiona 'q' para salir.")


# --- 4. FUNCIÓN PARA REGISTRAR EN CSV (DURACIÓN) ---
# (Sin cambios... igual que antes)
def log_duration(track_id, first_seen, last_seen):
    duration_seconds = (last_seen - first_seen).total_seconds()
    if duration_seconds > 15:
        # (código de guardado en CSV igual que antes)
        try:
            with open(DURATION_LOG_FILE, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([track_id, first_seen.isoformat(), last_seen.isoformat(), duration_seconds])
        except Exception as e:
            print(f"Error al escribir en CSV (Duración): {e}")


# --- 5. FUNCIÓN PARA REGISTRAR EN CSV (CONTEO) ---
# (Sin cambios... igual que antes)
def log_count(person_count):
    # (código de guardado en CSV igual que antes)
    timestamp = datetime.now().isoformat()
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

        # --- NUEVO: Lógica de "Enfriamiento" ---
        # 1. Enfriar (decaer) todo el mapa. Esto es muy rápido.
        heatmap_visual *= DECAY_FACTOR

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
                # Asegurarse que las coordenadas estén dentro de los límites
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(FRAME_WIDTH, x2), min(FRAME_HEIGHT, y2)

                # Log para el reporte final (persistente, sin cambios)
                bottom_center_x = int((x1 + x2) / 2)
                bottom_center_y = int(y2)
                if 0 <= bottom_center_x < FRAME_WIDTH and 0 <= bottom_center_y < FRAME_HEIGHT:
                    heatmap_accumulator[bottom_center_y, bottom_center_x] += 1

                # *** NUEVO: "Pulso" de calor en toda el área del BOX ***
                heatmap_visual[y1:y2, x1:x2] += HEAT_BURST

                # --- 9. Lógica de Duración ---
                # (Sin cambios... igual que antes)
                if track_id not in live_audience:
                    live_audience[track_id] = {"first_seen": current_time, "last_seen": current_time}
                else:
                    live_audience[track_id]["last_seen"] = current_time

                # Visualización en pantalla (Dibujamos el box normal)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.putText(frame, f"ID: {track_id}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

        # --- 10. Lógica de "Staleness" (IDs que desaparecieron) ---
        # (Sin cambios... igual que antes)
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
        # (Sin cambios... igual que antes)
        if (current_time - last_count_log_time).total_seconds() >= COUNT_LOG_INTERVAL_SECONDS:
            current_person_count = len(live_audience)
            log_count(current_person_count)
            last_count_log_time = current_time

        # --- 12. Mostrar Resultados en Pantalla ---
        current_person_count_display = len(live_audience)
        cv2.putText(frame, f"Personas en Audiencia: {current_person_count_display}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)

        # *** NUEVO: Renderizado del Heatmap de Bloques ***
        try:
            # 1. Normalizar el heatmap visual (0-255)
            # Usamos np.clip para asegurarnos que los valores no se pasen de 255
            heatmap_norm = np.clip(heatmap_visual, 0, 255).astype(np.uint8)

            # 2. Aplicar el mapa de color (JET o HOT son buenas opciones)
            heatmap_color = cv2.applyColorMap(heatmap_norm, cv2.COLORMAP_JET)

            # 3. Mezclar el frame original con el heatmap
            frame = cv2.addWeighted(frame, 0.7, heatmap_color, 0.3, 0)
        except Exception as e:
            print(f"Error al renderizar heatmap en vivo: {e}")
        # *** FIN DE LA MODIFICACIÓN ***

        cv2.imshow("Audience Stats - Analisis de Audiencia (Presiona 'q' para salir)", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("INFO: Saliendo del programa...")
            break

finally:
    # --- 13. Limpieza y Guardado Final ---
    # (Sin cambios... igual que antes)
    print("INFO: Realizando limpieza...")
    cap.release()
    cv2.destroyAllWindows()

    print("INFO: Registrando estancias finales...")
    current_time = datetime.now()
    for track_id, data in live_audience.items():
        log_duration(track_id, data["first_seen"], current_time)

    try:
        print(f"INFO: Guardando datos del heatmap (reporte final) en {HEATMAP_DATA_FILE}...")
        np.save(HEATMAP_DATA_FILE, heatmap_accumulator)
        print("INFO: Datos del heatmap guardados.")
    except Exception as e:
        print(f"Error al guardar el heatmap: {e}")

    print("Proceso de logging de audiencia finalizado.")