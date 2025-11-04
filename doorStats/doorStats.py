import cv2
import os
import csv
from pathlib import Path
from datetime import datetime
from ultralytics import YOLO

# --- 1. CONFIGURACIÓN INICIAL ---
MODEL_PATH = '/Users/admin/PycharmProjects/AI ADS/doorStats/bestpersonas.pt'
REPORT_DIR = Path.home() / 'Documents' / 'doorStatsReports'
VIDEO_SOURCE = 0

# El archivo CSV donde se registrará CADA evento
LOG_FILE = REPORT_DIR / 'flow_log.csv'

# --- 2. INICIALIZACIÓN ---
os.makedirs(REPORT_DIR, exist_ok=True)
print(f"INFO: Guardando registros en: {LOG_FILE}")

# Crear el archivo CSV y escribir la cabecera si no existe
if not LOG_FILE.exists():
    with open(LOG_FILE, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['timestamp', 'track_id', 'event_type'])  # Columnas

# Cargar el modelo YOLO
try:
    model = YOLO(MODEL_PATH)
except Exception as e:
    print(f"Error cargando el modelo YOLO: {e}")
    exit()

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
LINE_Y = int(FRAME_HEIGHT / 2)  # Línea virtual

print(f"INFO: Línea virtual establecida en Y={LINE_Y}")

# --- 3. VARIABLES DE SEGUIMIENTO ---
track_history = {}  # track_history[id] = y_position
crossed_ids = set()  # IDs que ya cruzaron en este "viaje"

# Contadores solo para la pantalla, los datos reales se guardan en CSV
display_entries = 0
display_exits = 0

print("INFO: Iniciando registro de flujo. Presiona 'q' para salir.")


# --- 4. FUNCIÓN PARA REGISTRAR EN CSV ---
def log_event_to_csv(track_id, event_type):
    """Añade una nueva fila al archivo CSV de eventos."""
    timestamp = datetime.now().isoformat()
    try:
        with open(LOG_FILE, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([timestamp, track_id, event_type])
    except Exception as e:
        print(f"Error al escribir en CSV: {e}")


# --- 5. BUCLE PRINCIPAL DE PROCESAMIENTO ---
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # --- 6. Detección y Seguimiento (Tracking) ---
    results = model.track(frame, persist=True, tracker="bytetrack.yaml", classes=[0], verbose=False)

    cv2.line(frame, (0, LINE_Y), (FRAME_WIDTH, LINE_Y), (0, 255, 0), 2)

    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        track_ids = results[0].boxes.id.cpu().numpy().astype(int)

        # Limpieza de IDs antiguos
        current_frame_ids = set(track_ids)
        ids_to_remove = set(track_history.keys()) - current_frame_ids
        for old_id in ids_to_remove:
            del track_history[old_id]
            if old_id in crossed_ids:
                crossed_ids.remove(old_id)

        # --- 7. Lógica de Cruce de Línea ---
        for box, track_id in zip(boxes, track_ids):
            x1, y1, x2, y2 = box
            cy = int((y1 + y2) / 2)

            # Dibujar BBox y ID
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 2)
            cv2.putText(frame, f"ID: {track_id}", (int(x1), int(y1) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

            if track_id in track_history:
                prev_y = track_history[track_id]

                if track_id not in crossed_ids:
                    # 1. Detectar ENTRADA (cruzó de arriba hacia abajo)
                    if prev_y < LINE_Y and cy >= LINE_Y:
                        log_event_to_csv(track_id, 'entrada')
                        crossed_ids.add(track_id)
                        display_entries += 1
                        print(f"EVENTO: Entrada registrada (ID: {track_id})")
                        cv2.circle(frame, (int((x1 + x2) / 2), cy), 10, (0, 255, 0), -1)

                    # 2. Detectar SALIDA (cruzó de abajo hacia arriba)
                    elif prev_y > LINE_Y and cy <= LINE_Y:
                        log_event_to_csv(track_id, 'salida')
                        crossed_ids.add(track_id)
                        display_exits += 1
                        print(f"EVENTO: Salida registrada (ID: {track_id})")
                        cv2.circle(frame, (int((x1 + x2) / 2), cy), 10, (0, 0, 255), -1)

            track_history[track_id] = cy

    # --- 8. Mostrar Resultados en Pantalla (Solo visual) ---
    cv2.putText(frame, f"Entradas: {display_entries}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
    cv2.putText(frame, f"Salidas: {display_exits}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

    cv2.imshow("Door Stats - Registro de Flujo (Presiona 'q' para salir)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("INFO: Saliendo del programa...")
        break

# --- 9. Limpieza ---
cap.release()
cv2.destroyAllWindows()
print(f"Registro de eventos guardado en {LOG_FILE}")