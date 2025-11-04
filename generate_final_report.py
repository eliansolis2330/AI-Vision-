import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
from fpdf import FPDF
from pathlib import Path
from datetime import datetime

# --- 1. CONFIGURACIÓN ---
LOGO_PATH = '/Users/admin/PycharmProjects/AI ADS/logo.png'
DATA_DIR = Path.home() / 'Documents' / 'audienceStatsReports'
REPORT_OUTPUT_DIR = DATA_DIR

# Mapear IDs a Nombres (para las gráficas)
CONFERENCE_NAMES = {
    "C01": "Panel: Experiencia Americana",
    "C02": "Panel: Exactitud y Regulación",
    "C03": "Panel: El Poder de los Datos",
    "C04": "Conf: Cumplimiento Fiscal",
    "C05": "Mesa: ASEA CFE PROFECO",
    "C06": "Conf: Electromovilidad",
    "C07": "Conf: Mercados Internacionales",
    "C08": "Conf: Desafíos Legislativos",
    "C09": "Conf: Visión Petróleos Mex.",
}

# Archivos temporales
GRAPH_PEAK_PATH = DATA_DIR / 'temp_final_peak.png'
GRAPH_STAY_PATH = DATA_DIR / 'temp_final_stay.png'


# --- 2. CLASE PDF (Similar a las anteriores) ---
class PDF(FPDF):
    def header(self):
        self.image(LOGO_PATH, 10, 8, 33)
        self.set_font('Arial', 'B', 15)
        self.cell(80)
        self.cell(30, 10, 'REPORTE MAESTRO DE EVENTO', 0, 0, 'C')
        self.ln(5)
        self.set_font('Arial', '', 10)
        self.cell(80)
        self.cell(30, 10, 'Analisis Comparativo de Conferencias', 0, 0, 'C')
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


# --- 3. ANÁLISIS Y GRÁFICAS COMPARATIVAS ---
def analyze_all_data():
    print("Iniciando análisis comparativo final...")

    # Encontrar todos los archivos de datos
    count_files = list(DATA_DIR.glob('count_log_C*.csv'))
    duration_files = list(DATA_DIR.glob('duration_log_C*.csv'))

    if not count_files or not duration_files:
        print("Error: No se encontraron archivos de log. ¿Se ejecutó el scheduler?")
        return None

    # Listas para guardar las métricas
    peak_audiences = []
    avg_stays = []
    conf_labels = []

    for conf_id, conf_name in CONFERENCE_NAMES.items():
        count_file = DATA_DIR / f'count_log_{conf_id}.csv'
        duration_file = DATA_DIR / f'duration_log_{conf_id}.csv'

        if not count_file.exists() or not duration_file.exists():
            print(f"WARN: Faltan datos para {conf_id}, se omitirá.")
            continue

        conf_labels.append(conf_name)

        # Calcular Audiencia Pico
        df_count = pd.read_csv(count_file)
        peak_audiences.append(df_count['person_count'].max())

        # Calcular Estancia Promedio
        df_duration = pd.read_csv(duration_file)
        avg_stays.append((df_duration['duration_seconds'] / 60.0).mean())

    if not conf_labels:
        print("Error: No se pudo procesar ningún dato de conferencia.")
        return None

    # --- Gráfica 1: Audiencia Pico por Conferencia ---
    plt.figure(figsize=(12, 7))
    plt.bar(conf_labels, peak_audiences, color='#17becf')
    plt.ylabel('Número Máximo de Personas')
    plt.title('Audiencia Pico por Conferencia')
    plt.xticks(rotation=45, ha='right')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(GRAPH_PEAK_PATH)
    plt.close()
    print("Gráfica de Audiencia Pico generada.")

    # --- Gráfica 2: Tiempo de Estancia Promedio ---
    plt.figure(figsize=(12, 7))
    plt.bar(conf_labels, avg_stays, color='#2ca02c')
    plt.ylabel('Minutos Promedio')
    plt.title('Tiempo de Estancia Promedio por Conferencia')
    plt.xticks(rotation=45, ha='right')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(GRAPH_STAY_PATH)
    plt.close()
    print("Gráfica de Estancia Promedio generada.")

    # --- Métricas Clave (La más y la menos popular) ---
    metrics = {}
    if peak_audiences:
        max_peak_index = np.argmax(peak_audiences)
        min_peak_index = np.argmin(peak_audiences)
        metrics[
            "Conferencia más Popular (Pico)"] = f"{conf_labels[max_peak_index]} ({peak_audiences[max_peak_index]:.0f} personas)"
        metrics[
            "Conferencia menos Popular (Pico)"] = f"{conf_labels[min_peak_index]} ({peak_audiences[min_peak_index]:.0f} personas)"

    if avg_stays:
        max_stay_index = np.argmax(avg_stays)
        min_stay_index = np.argmin(avg_stays)
        metrics["Mayor Retención de Audiencia"] = f"{conf_labels[max_stay_index]} ({avg_stays[max_stay_index]:.1f} min)"
        metrics["Menor Retención de Audiencia"] = f"{conf_labels[min_stay_index]} ({avg_stays[min_stay_index]:.1f} min)"

    return metrics


# --- 4. FUNCIÓN PRINCIPAL (MAIN) ---
def main():
    metrics = analyze_all_data()
    if metrics is None:
        return

    print("Ensamblando el reporte PDF final...")
    os.environ['FPDF_CACHE_MODE'] = '1'
    pdf = PDF()
    pdf.add_page()

    pdf.chapter_title('CONCLUSIONES CLAVE')
    pdf.set_font('Arial', '', 11)
    for key, value in metrics.items():
        pdf.set_font('Arial', 'B', 11)
        pdf.cell(90, 10, f'{key}:', 0, 0, 'L')
        pdf.set_font('Arial', '', 11)
        pdf.cell(0, 10, str(value), 0, 1, 'L')
    pdf.ln(5)

    pdf.chapter_title('GRÁFICA - AUDIENCIA PICO COMPARATIVA')
    if GRAPH_PEAK_PATH.exists():
        pdf.image(str(GRAPH_PEAK_PATH), x=10, w=190)

    pdf.add_page()
    pdf.chapter_title('GRÁFICA - ESTANCIA PROMEDIO COMPARATIVA')
    if GRAPH_STAY_PATH.exists():
        pdf.image(str(GRAPH_STAY_PATH), x=10, w=190)

    # Guardar el PDF
    report_filename = REPORT_OUTPUT_DIR / f"Reporte_Maestro_Final_{datetime.now().strftime('%Y-%m-%d')}.pdf"
    pdf.output(str(report_filename))

    print("=" * 50)
    print(f"¡Reporte MAESTRO generado exitosamente!")
    print(f"Ubicacion: {report_filename}")
    print("=" * 50)

    # Limpiar gráficas temporales
    for f in [GRAPH_PEAK_PATH, GRAPH_STAY_PATH]:
        if f.exists(): os.remove(f)


if __name__ == "__main__":
    main()