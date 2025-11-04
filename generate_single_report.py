import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import cv2
import sys
import os
from fpdf import FPDF
from pathlib import Path
from datetime import datetime

# --- Validar argumentos ---
if len(sys.argv) < 3:
    print("Error: Se necesita ID y Nombre. Ej: python generate_single_report.py C01 'Panel: ...'")
    sys.exit()

CONF_ID = sys.argv[1]
CONF_NAME = sys.argv[2]

print(f"Generando reporte para {CONF_ID} - {CONF_NAME}...")

# --- 1. CONFIGURACIÓN ---
LOGO_PATH = '/Users/admin/PycharmProjects/AI ADS/logo.png'
DATA_DIR = Path.home() / 'Documents' / 'audienceStatsReports'
REPORT_OUTPUT_DIR = DATA_DIR

# Rutas de archivos (basadas en CONF_ID)
COUNT_LOG_FILE = DATA_DIR / f'count_log_{CONF_ID}.csv'
DURATION_LOG_FILE = DATA_DIR / f'duration_log_{CONF_ID}.csv'
HEATMAP_DATA_FILE = DATA_DIR / f'heatmap_data_{CONF_ID}.npy'
BACKGROUND_IMAGE_PATH = DATA_DIR / 'audience_background.jpg'

# Archivos temporales para las gráficas
GRAPH_COUNT_PATH = DATA_DIR / f'temp_audience_count_{CONF_ID}.png'
GRAPH_DURATION_PATH = DATA_DIR / f'temp_audience_duration_{CONF_ID}.png'
GRAPH_HEATMAP_PATH = DATA_DIR / f'temp_audience_heatmap_{CONF_ID}.png'


# (El resto del script es el 'generate_audience_report.py' que ya teníamos,
# solo asegúrate de que use las variables CONF_NAME en el título del PDF)

# --- 2. CLASE PDF PERSONALIZADA (Reutilizada) ---
class PDF(FPDF):
    def header(self):
        self.image(LOGO_PATH, 10, 8, 33)
        self.set_font('Arial', 'B', 15)
        self.cell(80)
        self.cell(30, 10, 'REPORTE DE AUDIENCIA', 0, 0, 'C')
        self.ln(5)
        self.set_font('Arial', 'B', 10)  # <-- Título de la conferencia
        self.cell(80)
        # Usar FPDF_CACHE_MODE para manejar caracteres especiales
        self.multi_cell(0, 5, CONF_NAME, 0, 'C')
        self.ln(5)
        self.set_font('Arial', 'I', 8)
        self.cell(80)
        timestamp = datetime.now().strftime("%d/%m/%Y a las %H:%M:%S")
        self.cell(30, 10, f'Generado: {timestamp}', 0, 0, 'C')
        self.ln(20)

    def footer(self):
        self.set_y(-15)
        self.set_font('Arial', 'I', 8)
        self.cell(0, 10, f'Pagina {self.page_no()}', 0, 0, 'C')

    def chapter_title(self, title):
        self.set_font('Arial', 'B', 12)
        self.cell(0, 10, title, 0, 1, 'L')
        self.ln(4)

    def chapter_body(self, content_dict):
        self.set_font('Arial', '', 11)
        for key, value in content_dict.items():
            self.set_font('Arial', 'B', 11)
            self.cell(80, 10, f'{key}:', 0, 0, 'L')
            self.set_font('Arial', '', 11)
            self.cell(0, 10, str(value), 0, 1, 'L')
        self.ln(5)


# (Las funciones analyze_data() y create_graphs() son idénticas a las del script
# 'generate_audience_report.py' anterior, no es necesario cambiarlas)
# ... [Incluir aquí las funciones analyze_data y create_graphs sin modificar] ...
def analyze_data():
    print("Iniciando análisis de datos de audiencia...")
    metrics = {}
    df_count, df_duration = None, None
    try:
        df_count = pd.read_csv(COUNT_LOG_FILE)
        df_count['timestamp'] = pd.to_datetime(df_count['timestamp'])
        metrics["Audiencia Promedio (por registro)"] = f"{df_count['person_count'].mean():.1f} personas"
        peak_audience = df_count['person_count'].max()
        metrics["Audiencia Pico"] = f"{peak_audience} personas"
        peak_time_row = df_count.loc[df_count['person_count'].idxmax()]
        metrics["Hora de Audiencia Pico"] = peak_time_row['timestamp'].strftime('%Y-%m-%d %H:%M')
    except Exception as e:
        print(f"WARN: No se pudieron procesar los datos de conteo. {e}")
        metrics["Audiencia"] = "Datos no disponibles"
    try:
        df_duration = pd.read_csv(DURATION_LOG_FILE)
        df_duration['duration_minutes'] = df_duration['duration_seconds'] / 60.0
        avg_stay_minutes = df_duration['duration_minutes'].mean()
        metrics["Tiempo Promedio de Estancia"] = f"{avg_stay_minutes:.1f} minutos"
    except Exception as e:
        print(f"WARN: No se pudieron procesar los datos de duración. {e}")
        metrics["Tiempo Promedio de Estancia"] = "Datos no disponibles"
    print("Análisis completado.")
    return metrics, df_count, df_duration


def create_graphs(df_count, df_duration):
    print("Generando gráficas...")
    if df_count is not None:
        plt.figure(figsize=(10, 5))
        plt.plot(df_count['timestamp'], df_count['person_count'], marker='o', linestyle='-', color='#17becf')
        plt.title('Audiencia a lo Largo del Tiempo')
        plt.ylabel('Número de Personas')
        plt.xlabel('Hora')
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
        plt.tight_layout()
        plt.savefig(GRAPH_COUNT_PATH)
        plt.close()
        print(f"Gráfica de conteo guardada.")
    if df_duration is not None:
        plt.figure(figsize=(10, 5))
        df_duration['duration_minutes'].plot(kind='hist', bins=20, color='#2ca02c', edgecolor='black')
        plt.title('Distribución del Tiempo de Estancia de la Audiencia')
        plt.ylabel('Número de Personas (Frecuencia)')
        plt.xlabel('Tiempo de Estancia (Minutos)')
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.tight_layout()
        plt.savefig(GRAPH_DURATION_PATH)
        plt.close()
        print(f"Gráfica de duración guardada.")
    try:
        if not BACKGROUND_IMAGE_PATH.exists():
            raise FileNotFoundError(f"No se encontró la imagen de fondo: {BACKGROUND_IMAGE_PATH}")
        bg_image = cv2.imread(str(BACKGROUND_IMAGE_PATH))
        if not HEATMAP_DATA_FILE.exists():
            raise FileNotFoundError(f"No se encontró el archivo de datos: {HEATMAP_DATA_FILE}")
        heatmap_data = np.load(str(HEATMAP_DATA_FILE))
        heatmap_data = cv2.resize(heatmap_data, (bg_image.shape[1], bg_image.shape[0]))
        heatmap_norm = cv2.normalize(heatmap_data, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        heatmap_norm = cv2.GaussianBlur(heatmap_norm, (15, 15), 0)
        heatmap_color = cv2.applyColorMap(heatmap_norm, cv2.COLORMAP_JET)
        blended_image = cv2.addWeighted(bg_image, 0.6, heatmap_color, 0.4, 0)
        cv2.imwrite(str(GRAPH_HEATMAP_PATH), blended_image)
        print(f"Gráfica de heatmap guardada.")
    except Exception as e:
        print(f"ERROR: No se pudo generar el heatmap. {e}")


# --- 4. FUNCIÓN PRINCIPAL (MAIN) ---
def main():
    metrics, df_count, df_duration = analyze_data()
    create_graphs(df_count, df_duration)

    print("Ensamblando el reporte PDF...")
    # Activar el modo de caché para caracteres especiales en el título
    os.environ['FPDF_CACHE_MODE'] = '1'
    pdf = PDF()

    # ... [El resto de la función main es idéntica, guardando el PDF] ...
    pdf.add_page()
    pdf.chapter_title('METRICAS CLAVE DE AUDIENCIA')
    pdf.chapter_body(metrics)
    pdf.chapter_title('MAPA DE CALOR (HEATMAP)')
    if GRAPH_HEATMAP_PATH.exists():
        pdf.image(str(GRAPH_HEATMAP_PATH), x=10, w=190)
    else:
        pdf.cell(0, 10, "No se pudo generar el mapa de calor.", 0, 1)
    pdf.add_page()
    pdf.chapter_title('GRAFICA - AUDIENCIA POR HORA')
    if GRAPH_COUNT_PATH.exists():
        pdf.image(str(GRAPH_COUNT_PATH), x=10, w=190)
    else:
        pdf.cell(0, 10, "No se pudieron generar los datos de conteo.", 0, 1)
    pdf.add_page()
    pdf.chapter_title('GRAFICA - DISTRIBUCION DE ESTANCIA')
    if GRAPH_DURATION_PATH.exists():
        pdf.image(str(GRAPH_DURATION_PATH), x=10, w=190)
    else:
        pdf.cell(0, 10, "No se pudieron generar los datos de duracion.", 0, 1)

    # Nombre de archivo de salida único
    report_filename = REPORT_OUTPUT_DIR / f"Reporte_Audiencia_{CONF_ID}_{CONF_NAME[:20].replace(' ', '_')}.pdf"
    pdf.output(str(report_filename))

    print("=" * 50)
    print(f"¡Reporte PDF de Audiencia generado exitosamente!")
    print(f"Ubicacion: {report_filename}")
    print("=" * 50)

    # Limpiar gráficas temporales
    for f in [GRAPH_COUNT_PATH, GRAPH_DURATION_PATH, GRAPH_HEATMAP_PATH]:
        if f.exists(): os.remove(f)


if __name__ == "__main__":
    main()