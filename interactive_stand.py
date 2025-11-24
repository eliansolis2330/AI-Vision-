import cv2
import os
import csv
import numpy as np
import ssl
from pathlib import Path
from datetime import datetime, timedelta
from ultralytics import YOLO

# --- PARCHE PARA SSL EN MAC (Por si falla la descarga del modelo) ---
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

# --- 1. CONFIGURACIÓN ---
MODEL_NAME = 'yolov8s.pt'
REPORT_DIR = Path.home() / 'Documents' / 'standReports'
VIDEO_SOURCE = 0  # Intenta cambiar a 1 si el 0 no funciona

# --- CONFIGURACIÓN DE "CERCANÍA" ---
CLOSE_THRESHOLD_RATIO = 0.40
LOG_INTERVAL_SECONDS = 2.0

# --- 2. INICIALIZACIÓN ---
os.makedirs(REPORT_DIR, exist_ok=True)
today_str = datetime.now().strftime('%Y-%m-%d')
LOG_FILE = REPORT_DIR / f'stand_visitors_{today_str}.csv'

print(f"INFO: Guardando registros en: {LOG_FILE}")

if not LOG_FILE.exists():
    with open(LOG_FILE, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['timestamp', 'track_id', 'box_height_ratio', 'status'])

# Cargar Modelo
print(f"INFO: Cargando modelo {MODEL_NAME}...")
try:
    model = YOLO(MODEL_NAME)
except Exception as e:
    print(f"Error cargando modelo: {e}")
    print("TIP: Si es un error de SSL, descarga 'yolov8s.pt' manualmente y ponlo en esta carpeta.")
    exit()

# --- INICIAR CÁMARA (ROBUSTO PARA MAC) ---
print(f"INFO: Intentando abrir cámara con índice {VIDEO_SOURCE}...")

# En Mac, a veces es necesario especificar el backend AVFOUNDATION
if os.name == 'posix':
    cap = cv2.VideoCapture(VIDEO_SOURCE, cv2.CAP_AVFOUNDATION)
else:
    cap = cv2.VideoCapture(VIDEO_SOURCE)

# Configuración de resolución (Intentar forzar 640x480)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print(f"ERROR CRÍTICO: No se pudo abrir la cámara {VIDEO_SOURCE}.")
    print("SOLUCIÓN MAC: Ve a Preferencias -> Seguridad y Privacidad -> Cámara y da permiso a tu Terminal/PyCharm.")
    exit()

# Leer un frame de prueba para asegurar que funciona
ret, frame = cap.read()
if not ret or frame is None:
    print("ERROR CRÍTICO: La cámara se abrió, pero no envía imagen (frame vacío).")
    print("Intenta cambiar VIDEO_SOURCE = 1 en el código.")
    exit()

FRAME_HEIGHT, FRAME_WIDTH, _ = frame.shape
print(f"INFO: Cámara operativa. Resolución: {FRAME_WIDTH}x{FRAME_HEIGHT}")

# Variables de estado
last_log_times = {}
total_visitors_count = 0
unique_visitor_ids = set()

print("INFO: Stand Inteligente INICIADO. Presiona 'q' para salir.")

# --- 3. BUCLE PRINCIPAL ---
while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        print("Error al leer frame. Saliendo...")
        break

    # Inferencia
    results = model.track(frame, persist=True, tracker="botsort.yaml",
                          classes=[0], verbose=False, imgsz=320, device="cpu")

    # Overlay
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (FRAME_WIDTH, 60), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)

    cv2.putText(frame, f"VISITANTES INTERESADOS: {total_visitors_count}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        track_ids = results[0].boxes.id.cpu().numpy().astype(int)

        for box, track_id in zip(boxes, track_ids):
            x1, y1, x2, y2 = box.astype(int)

            box_height = y2 - y1
            height_ratio = box_height / FRAME_HEIGHT

            if height_ratio >= CLOSE_THRESHOLD_RATIO:
                # === CERCA ===
                color = (0, 255, 0)
                label = f"ID:{track_id} Cerca ({height_ratio:.2f})"

                if track_id not in unique_visitor_ids:
                    unique_visitor_ids.add(track_id)
                    total_visitors_count += 1

                current_time = datetime.now()
                should_log = False
                if track_id not in last_log_times:
                    should_log = True
                elif (current_time - last_log_times[track_id]).total_seconds() > LOG_INTERVAL_SECONDS:
                    should_log = True

                if should_log:
                    last_log_times[track_id] = current_time
                    try:
                        with open(LOG_FILE, 'a', newline='') as f:
                            writer = csv.writer(f)
                            writer.writerow([current_time.isoformat(), track_id, f"{height_ratio:.2f}", "INTERESADO"])
                            cv2.circle(frame, (30, 80), 10, (0, 0, 255), -1)
                    except:
                        pass

            else:
                # === LEJOS ===
                color = (0, 0, 255)
                label = f"Lejos"

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.rectangle(frame, (x1, y1 - 20), (x1 + 150, y1), color, -1)
            cv2.putText(frame, label, (x1 + 5, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    cv2.imshow("Smart Stand - Monitor de Visitantes", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(f"Sesión finalizada. Total visitantes únicos: {total_visitors_count}")