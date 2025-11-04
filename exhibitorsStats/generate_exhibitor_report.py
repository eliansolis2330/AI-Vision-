import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import cv2
import os
from fpdf import FPDF
from pathlib import Path
from datetime import datetime

# --- 1. CONFIGURACIÓN ---
LOGO_PATH = '/Users/admin/PycharmProjects/AI ADS/logo.png'
DATA_DIR = Path.home() / 'Documents' / 'exhibitorStatsReports'
REPORT_OUTPUT_DIR = DATA_DIR

# Archivos de datos
TRAFFIC_LOG_FILE = DATA_DIR / 'exhibitor_traffic_log.csv'
STAND_LOG_FILE = DATA_DIR / 'exhibitor_stand_log.csv'
HEATMAP_DATA_FILE = DATA_DIR / 'exhibitor_heatmap_data.npy'
BACKGROUND_IMAGE_PATH = DATA_DIR / 'exhibitor_background.jpg'  # <-- Necesitarás esta imagen

# Archivos temporales
GRAPH_TRAFFIC_PATH = DATA_DIR / 'temp_exhibitor_traffic.png'
GRAPH_HEATMAP_PATH = DATA_DIR / 'temp_exhibitor_heatmap.png'
GRAPH_STAND_VISITORS_PATH = DATA_DIR / 'temp_stand_visitors.png'
GRAPH_STAND_DWELL_PATH = DATA_DIR / 'temp_stand_dwell.png'


# --- 2. CLASE PDF (Reutilizada) ---
class PDF(FPDF):
    def header(self):
        self.image(LOGO_PATH, 10, 8, 33)
        self.set_font('Arial', 'B', 15)
        self.cell(80);
        self.cell(30, 10, 'REPORTE DE EXPOSITORES', 0, 0, 'C')
        self.ln(5);
        self.set_font('Arial', '', 10)
        self.cell(80);
        self.cell(30, 10, 'Analisis de Pasillo y Stands', 0, 0, 'C')
        self.ln(5);
        self.set_font('Arial', 'I', 8)
        self.cell(80);
        timestamp = datetime.now().strftime("%d/%m/%Y a las %H:%M:%S")
        self.cell(30, 10, f'Generado: {timestamp}', 0, 0, 'C');
        self.ln(20)

    def footer(self):
        self.set_y(-15);
        self.set_font('Arial', 'I', 8)
        self.cell(0, 10, f'Pagina {self.page_no()}', 0, 0, 'C')

    def chapter_title(self, title):
        self.set_font('Arial', 'B', 12);
        self.cell(0, 10, title, 0, 1, 'L');
        self.ln(4)

    def chapter_body(self, content_dict):
        self.set_font('Arial', '', 11)
        for key, value in content_dict.items():
            self.set_font('Arial', 'B', 11);
            self.cell(80, 10, f'{key}:', 0, 0, 'L')
            self.set_font('Arial', '', 11);
            self.cell(0, 10, str(value), 0, 1, 'L')
        self.ln(5)


# --- 3. FUNCIONES DE ANÁLISIS Y GRÁFICAS ---
def analyze_data():
    print("Iniciando análisis de datos de expositores...")
    metrics = {}
    df_traffic, df_stand = None, None
    visitors_per_stand, dwell_per_stand = None, None

    # --- Métricas de Tráfico General ---
    try:
        df_traffic = pd.read_csv(TRAFFIC_LOG_FILE)
        df_traffic['timestamp'] = pd.to_datetime(df_traffic['timestamp'])
        metrics["Tráfico Promedio (Pasillo)"] = f"{df_traffic['total_people_in_pasillo'].mean():.1f} personas"
        peak_traffic = df_traffic['total_people_in_pasillo'].max()
        peak_time_row = df_traffic.loc[df_traffic['total_people_in_pasillo'].idxmax()]
        metrics[
            "Hora Pico de Tráfico (Pasillo)"] = f"{peak_traffic} personas a las {peak_time_row['timestamp'].strftime('%H:%M')}"
    except Exception as e:
        print(f"WARN: No se pudieron procesar los datos de tráfico. {e}")

    # --- Métricas de Stands (Visitas y Duración) ---
    try:
        df_stand = pd.read_csv(STAND_LOG_FILE)
        df_stand['timestamp'] = pd.to_datetime(df_stand['timestamp'])

        # 1. Total de Visitantes (entradas únicas) por stand
        df_entries = df_stand[df_stand['event_type'] == 'enter']
        # Contar cuántas veces cada 'track_id' único entró a cada 'stand_name'
        visitors_per_stand = df_entries.groupby('stand_name')['track_id'].nunique().sort_values(ascending=False)

        metrics["Stand con Más Visitantes"] = f"{visitors_per_stand.index[0]} ({visitors_per_stand.iloc[0]} visitas)"
        metrics[
            "Stand con Menos Visitantes"] = f"{visitors_per_stand.index[-1]} ({visitors_per_stand.iloc[-1]} visitas)"

        # 2. Tiempo de Estancia (Dwell Time)
        df_exits = df_stand[df_stand['event_type'] == 'exit']
        durations = []
        # Calcular duración para cada par (track_id, stand_name)
        for name, group in df_stand.groupby(['track_id', 'stand_name']):
            track_id, stand_name = name
            entries = group[group['event_type'] == 'enter']['timestamp'].min()
            exits = group[group['event_type'] == 'exit']['timestamp'].max()

            if pd.notna(entries) and pd.notna(exits) and exits > entries:
                duration = (exits - entries).total_seconds()
                durations.append({"stand_name": stand_name, "duration_seconds": duration})

        df_durations = pd.DataFrame(durations)
        dwell_per_stand = df_durations.groupby('stand_name')['duration_seconds'].mean().sort_values(ascending=False)

        metrics["Stand con Mayor Retención"] = f"{dwell_per_stand.index[0]} ({dwell_per_stand.iloc[0] / 60.0:.1f} min)"
        metrics[
            "Stand con Menor Retención"] = f"{dwell_per_stand.index[-1]} ({dwell_per_stand.iloc[-1] / 60.0:.1f} min)"

    except Exception as e:
        print(f"WARN: No se pudieron procesar los datos de stands. {e}")

    print("Análisis completado.")
    return metrics, df_traffic, visitors_per_stand, dwell_per_stand


def create_graphs(df_traffic, visitors_per_stand, dwell_per_stand):
    print("Generando gráficas...")

    # Gráfica 1: Tráfico del Pasillo a lo largo del tiempo
    if df_traffic is not None:
        plt.figure(figsize=(10, 5))
        plt.plot(df_traffic['timestamp'], df_traffic['total_people_in_pasillo'], color='#17becf')
        plt.title('Tráfico General del Pasillo a lo Largo del Tiempo')
        plt.ylabel('Número de Personas');
        plt.xlabel('Hora')
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
        plt.tight_layout();
        plt.savefig(GRAPH_TRAFFIC_PATH);
        plt.close()
        print("Gráfica de tráfico guardada.")

    # Gráfica 2: Visitantes Totales por Stand
    if visitors_per_stand is not None:
        plt.figure(figsize=(10, 5))
        visitors_per_stand.plot(kind='bar', color='#2ca02c')
        plt.title('Visitantes Totales por Stand (Entradas Únicas)')
        plt.ylabel('Número de Visitantes');
        plt.xlabel('Stand')
        plt.xticks(rotation=45, ha='right')
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.tight_layout();
        plt.savefig(GRAPH_STAND_VISITORS_PATH);
        plt.close()
        print("Gráfica de visitantes por stand guardada.")

    # Gráfica 3: Tiempo Promedio de Estancia por Stand
    if dwell_per_stand is not None:
        (dwell_per_stand / 60.0).plot(kind='bar', color='#d62728')  # Convertir a minutos
        plt.title('Tiempo Promedio de Estancia por Stand')
        plt.ylabel('Tiempo Promedio (Minutos)');
        plt.xlabel('Stand')
        plt.xticks(rotation=45, ha='right')
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.tight_layout();
        plt.savefig(GRAPH_STAND_DWELL_PATH);
        plt.close()
        print("Gráfica de tiempo de estancia guardada.")

    # Gráfica 4: Mapa de Calor (Heatmap)
    try:
        if not BACKGROUND_IMAGE_PATH.exists():
            raise FileNotFoundError(f"No se encontró la imagen de fondo: {BACKGROUND_IMAGE_PATH}")
        bg_image = cv2.imread(str(BACKGROUND_IMAGE_PATH))
        if not HEATMAP_DATA_FILE.exists():
            raise FileNotFoundError(f"No se encontró el archivo de datos: {HEATMAP_DATA_FILE}")
        heatmap_data = np.load(str(HEATMAP_DATA_FILE))
        heatmap_data = cv2.resize(heatmap_data, (bg_image.shape[1], bg_image.shape[0]))
        heatmap_norm = cv2.normalize(heatmap_data, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        heatmap_norm = cv2.GaussianBlur(heatmap_norm, (15, 15), 0)  # Suavizar
        heatmap_color = cv2.applyColorMap(heatmap_norm, cv2.COLORMAP_JET)
        blended_image = cv2.addWeighted(bg_image, 0.6, heatmap_color, 0.4, 0)
        cv2.imwrite(str(GRAPH_HEATMAP_PATH), blended_image)
        print("Gráfica de heatmap guardada.")
    except Exception as e:
        print(f"ERROR: No se pudo generar el heatmap. {e}")


# --- 4. FUNCIÓN PRINCIPAL (MAIN) ---
def main():
    metrics, df_traffic, visitors, dwell = analyze_data()
    create_graphs(df_traffic, visitors, dwell)

    print("Ensamblando el reporte PDF...")
    os.environ['FPDF_CACHE_MODE'] = '1'
    pdf = PDF()

    # Página 1: Métricas Clave y Heatmap
    pdf.add_page()
    pdf.chapter_title('CONCLUSIONES CLAVE DE EXPOSITORES')
    pdf.chapter_body(metrics)
    pdf.chapter_title('MAPA DE CALOR (ZONAS MÁS CONCURRIDAS)')
    if GRAPH_HEATMAP_PATH.exists():
        pdf.image(str(GRAPH_HEATMAP_PATH), x=10, w=190)

    # Página 2: Gráficas de Stands
    pdf.add_page()
    pdf.chapter_title('GRÁFICA - VISITANTES TOTALES POR STAND')
    if GRAPH_STAND_VISITORS_PATH.exists():
        pdf.image(str(GRAPH_STAND_VISITORS_PATH), x=10, w=190)
    pdf.ln(10)
    pdf.chapter_title('GRÁFICA - TIEMPO PROMEDIO DE ESTANCIA (MINUTOS)')
    if GRAPH_STAND_DWELL_PATH.exists():
        pdf.image(str(GRAPH_STAND_DWELL_PATH), x=10, w=190)

    # Página 3: Tráfico General
    pdf.add_page()
    pdf.chapter_title('GRÁFICA - TRÁFICO GENERAL DEL PASILLO')
    if GRAPH_TRAFFIC_PATH.exists():
        pdf.image(str(GRAPH_TRAFFIC_PATH), x=10, w=190)

    # Guardar el PDF
    report_filename = REPORT_OUTPUT_DIR / f"Reporte_Expositores_{datetime.now().strftime('%Y-%m-%d_%H%M')}.pdf"
    pdf.output(str(report_filename))

    print("=" * 50)
    print(f"¡Reporte PDF de Expositores generado exitosamente!")
    print(f"Ubicacion: {report_filename}")
    print("=" * 50)

    # Limpiar
    for f in [GRAPH_TRAFFIC_PATH, GRAPH_HEATMAP_PATH, GRAPH_STAND_VISITORS_PATH, GRAPH_STAND_DWELL_PATH]:
        if f.exists(): os.remove(f)


if __name__ == "__main__":
    main()