import cv2
import json
from pathlib import Path

# --- CONFIGURACIÓN ---
REPORT_DIR = Path.home() / 'Documents' / 'exhibitorStatsReports'
ROI_FILE = REPORT_DIR / 'exhibitor_rois.json'
VIDEO_SOURCE = 0
# ---

# Variables globales
drawing = False
ix, iy = -1, -1
current_box = None
rois = []

# Asegurarse de que el directorio exista
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def draw_rectangle(event, x, y, flags, param):
    """Callback del mouse para dibujar rectángulos"""
    global ix, iy, drawing, current_box, frame

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        ix, iy = x, y
        current_box = [(x, y), (x, y)]

    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            current_box[1] = (x, y)

    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        current_box[1] = (x, y)


# Iniciar captura
cap = cv2.VideoCapture(VIDEO_SOURCE)
if not cap.isOpened():
    print("Error: No se puede abrir la cámara.")
    exit()

print("\n--- CONFIGURADOR DE ZONAS (ROIs) ---")
print("1. Dibuja un rectangulo sobre un stand.")
print("2. Presiona 's' para guardar la zona (te pedira un nombre).")
print("3. Repite para todos los stands.")
print("4. Presiona 'r' para reiniciar el rectangulo actual.")
print("5. Presiona 'q' para GUARDAR y SALIR.")

cv2.namedWindow("Configurador de Zonas")
cv2.setMouseCallback("Configurador de Zonas", draw_rectangle)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Dibujar Is ya guardadas
    for roi in rois:
        box = roi["coords"]
        cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
        cv2.putText(frame, roi["name"], (box[0], box[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Dibujar el ROI actual (si se está dibujando)
    if current_box:
        cv2.rectangle(frame, current_box[0], current_box[1], (0, 0, 255), 2)

    cv2.imshow("Configurador de Zonas", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('s'):
        if current_box:
            # Normalizar coordenadas (para que x1 < x2, y1 < y2)
            x1 = min(current_box[0][0], current_box[1][0])
            y1 = min(current_box[0][1], current_box[1][1])
            x2 = max(current_box[0][0], current_box[1][0])
            y2 = max(current_box[0][1], current_box[1][1])

            # Pedir nombre en la terminal
            stand_name = input(f"Ingresa el nombre para esta zona (ej. Stand_A): ")
            if stand_name:
                rois.append({"name": stand_name, "coords": [x1, y1, x2, y2]})
                print(f"Zona '{stand_name}' guardada.")
                current_box = None
            else:
                print("Nombre invalido. Zona no guardada.")
        else:
            print("No hay rectangulo dibujado. Dibuja uno primero.")

    elif key == ord('r'):
        current_box = None
        print("Rectangulo actual reiniciado.")

    elif key == ord('q'):
        # Guardar todas la ROI en el archivo JSON
        try:
            with open(ROI_FILE, 'w') as f:
                json.dump(rois, f, indent=4)
            print(f"\n¡Configuración guardada! {len(rois)} zonas guardadas en {ROI_FILE}")
        except Exception as e:
            print(f"Error al guardar el archivo JSON: {e}")
        break

cap.release()
cv2.destroyAllWindows()