import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from fpdf import FPDF
from pathlib import Path
from datetime import datetime

# --- 1. CONFIGURACIÓN ---
LOGO_PATH = '/AI Cistem Negro.png'
DATA_DIR = Path.home() / 'Documents' / 'doorStatsReports'
LOG_FILE = DATA_DIR / 'flow_log.csv'
REPORT_OUTPUT_DIR = DATA_DIR

# Archivos temporales para las gráficas
GRAPH_FLOW_PATH = DATA_DIR / 'temp_flow_graph.png'
GRAPH_AFLUENCIA_PATH = DATA_DIR / 'temp_afluencia_graph.png'


# --- 2. CLASE PDF PERSONALIZADA (Para replicar el estilo del ejemplo) ---
class PDF(FPDF):
    def header(self):
        # Logo (como en el ejemplo de Nix-Lab) [cite: 2, 32, 45]
        self.image(LOGO_PATH, 10, 8, 33)
        # Títulos (como EPP - WATCHDOG / REPORTE DE SEGURIDAD) [cite: 3, 4]
        self.set_font('Arial', 'B', 15)
        self.cell(80)  # Mover a la derecha
        self.cell(30, 10, 'REPORTE DE FLUJO DE EVENTO', 0, 0, 'C')
        self.ln(5)
        self.set_font('Arial', '', 10)
        self.cell(80)
        self.cell(30, 10, 'Estadisticas de Puerta Principal', 0, 0, 'C')
        self.ln(5)
        self.set_font('Arial', 'I', 8)
        self.cell(80)
        # Fecha de generación (como en el ejemplo) [cite: 5, 35, 48]
        timestamp = datetime.now().strftime("%d/%m/%Y a las %H:%M:%S")
        self.cell(30, 10, f'Generado: {timestamp}', 0, 0, 'C')
        self.ln(20)  # Salto de línea

    def footer(self):
        # Número de página (como en el ejemplo) [cite: 22, 41, 51]
        self.set_y(-15)
        self.set_font('Arial', 'I', 8)
        self.cell(0, 10, f'Pagina {self.page_no()}', 0, 0, 'C')

    def chapter_title(self, title):
        # Título de sección (como METRICAS CLAVE o GRAFICA) [cite: 6, 9]
        self.set_font('Arial', 'B', 12)
        self.cell(0, 10, title, 0, 1, 'L')
        self.ln(4)

    def chapter_body(self, content_dict):
        # Cuerpo para métricas clave (como la tabla del ejemplo) [cite: 8]
        self.set_font('Arial', '', 11)
        for key, value in content_dict.items():
            self.set_font('Arial', 'B', 11)
            self.cell(70, 10, f'{key}:', 0, 0, 'L')
            self.set_font('Arial', '', 11)
            self.cell(0, 10, str(value), 0, 1, 'L')
        self.ln(5)


# --- 3. FUNCIONES DE ANÁLISIS DE DATOS ---
def analyze_data(csv_file):
    print("Iniciando análisis de datos...")
    try:
        df = pd.read_csv(csv_file)
        if df.empty:
            print("El archivo CSV está vacío. No se puede generar el reporte.")
            return None

        df['timestamp'] = pd.to_datetime(df['timestamp'])
    except Exception as e:
        print(f"Error al leer el CSV: {e}")
        return None

    # --- Métricas Clave ---
    total_entries = len(df[df['event_type'] == 'entrada'])
    total_exits = len(df[df['event_type'] == 'salida'])

    # --- Cálculo de Tiempo Promedio de Estancia ---
    # (Esta es la métrica avanzada que solicitaste)

    # 1. Separar entradas y salidas
    entries_df = df[df['event_type'] == 'entrada'].sort_values('timestamp')
    exits_df = df[df['event_type'] == 'salida'].sort_values('timestamp')

    avg_stay = "N/A (No hay suficientes datos de salida)"
    stay_durations = []

    if not exits_df.empty:
        # 2. Para cada 'track_id' único que Salió...
        for track_id in exits_df['track_id'].unique():
            # ...buscar su primera entrada
            first_entry = entries_df[entries_df['track_id'] == track_id].iloc[0] if not entries_df[
                entries_df['track_id'] == track_id].empty else None
            # ...y su última salida
            last_exit = exits_df[exits_df['track_id'] == track_id].iloc[-1]

            if first_entry is not None:
                # Calcular la duración de la estancia
                duration = last_exit['timestamp'] - first_entry['timestamp']
                stay_durations.append(duration)

    if stay_durations:
        # 3. Calcular el promedio
        avg_stay_seconds = pd.Series(stay_durations).mean().total_seconds()
        # Convertir a un formato legible (HH:MM:SS)
        hours, remainder = divmod(avg_stay_seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        avg_stay = f"{int(hours):02}:{int(minutes):02}:{int(seconds):02} (HH:MM:SS)"

    metrics = {
        "Total de Entradas Registradas": total_entries,
        "Total de Salidas Registradas": total_exits,
        "Conteo Actual Dentro (Estimado)": total_entries - total_exits,
        "Tiempo Promedio de Estancia (Estimado)": avg_stay
    }

    print("Análisis completado.")
    return metrics, df


# --- 4. FUNCIONES DE GRÁFICAS (Estilo similar al ejemplo) ---
def create_graphs(df):
    print("Generando gráficas...")
    if df is None or df.empty:
        return

    # Asegurar que el índice es datetime
    df = df.set_index('timestamp')

    # --- Gráfica 1: Flujo por Hora (Similar a la de barras del ejemplo)  ---
    plt.figure(figsize=(10, 5))
    # Agrupar por hora y tipo de evento, y contar
    flow_per_hour = df.resample('H')['event_type'].value_counts().unstack(fill_value=0)

    # Asegurarnos que ambas columnas existan
    if 'entrada' not in flow_per_hour: flow_per_hour['entrada'] = 0
    if 'salida' not in flow_per_hour: flow_per_hour['salida'] = 0

    flow_per_hour.plot(kind='bar', stacked=True, figsize=(10, 5), color=['#2ca02c', '#d62728'])
    plt.title('Flujo de Personas por Hora (Entradas vs Salidas)')
    plt.ylabel('Número de Personas')
    plt.xlabel('Hora del Día')
    plt.xticks(rotation=45)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.legend(['Entradas', 'Salidas'])
    plt.tight_layout()
    plt.savefig(GRAPH_FLOW_PATH)
    plt.close()
    print(f"Gráfica de flujo guardada en {GRAPH_FLOW_PATH}")

    # --- Gráfica 2: Afluencia Total (Similar a la de línea del ejemplo)  ---
    plt.figure(figsize=(10, 5))

    # Calcular conteo de personas dentro a lo largo del tiempo
    entries_ts = df[df['event_type'] == 'entrada'].resample('H').size().cumsum()
    exits_ts = df[df['event_type'] == 'salida'].resample('H').size().cumsum()
    afluencia_ts = entries_ts.subtract(exits_ts, fill_value=0)

    afluencia_ts.plot(kind='line', marker='o', figsize=(10, 5), color='#17becf')

    plt.title('Afluencia Total de Personas (Estimado)')
    plt.ylabel('Número de Personas Dentro')
    plt.xlabel('Fecha y Hora')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(GRAPH_AFLUENCIA_PATH)
    plt.close()
    print(f"Gráfica de afluencia guardada en {GRAPH_AFLUENCIA_PATH}")


# --- 5. FUNCIÓN PRINCIPAL (MAIN) ---
def main():
    # 1. Analizar los datos del CSV
    analysis_results = analyze_data(LOG_FILE)
    if analysis_results is None:
        return

    metrics, df = analysis_results

    # 2. Generar las gráficas
    create_graphs(df)

    # 3. Crear el PDF
    print("Ensamblando el reporte PDF...")
    pdf = PDF()
    pdf.add_page()

    # --- Página 1: Métricas Clave y Gráfica 1 ---
    pdf.chapter_title('METRICAS CLAVE')  # [cite: 6]
    pdf.chapter_body(metrics)

    pdf.chapter_title('GRAFICA - FLUJO POR HORA')  #
    if GRAPH_FLOW_PATH.exists():
        pdf.image(str(GRAPH_FLOW_PATH), x=10, w=190)
    else:
        pdf.cell(0, 10, "No se pudo generar la grafica de flujo.", 0, 1)

    # --- Página 2: Gráfica 2 ---
    pdf.add_page()
    pdf.chapter_title('GRAFICA - AFLUENCIA TOTAL A LO LARGO DEL TIEMPO')  #
    if GRAPH_AFLUENCIA_PATH.exists():
        pdf.image(str(GRAPH_AFLUENCIA_PATH), x=10, w=190)
    else:
        pdf.cell(0, 10, "No se pudo generar la grafica de afluencia.", 0, 1)

    # --- Página 3: Registros Crudos (Opcional, pero bueno para auditoría) ---
    pdf.add_page()
    pdf.chapter_title('REGISTROS DE DETECCIONES')  #
    pdf.set_font('Courier', '', 8)
    # Mostar las últimas 50 detecciones como ejemplo [cite: 49]
    raw_data_str = df.tail(50).to_string()
    pdf.multi_cell(0, 5, raw_data_str)

    # Guardar el PDF
    report_filename = REPORT_OUTPUT_DIR / f"Reporte_Flujo_{datetime.now().strftime('%Y-%m-%d_%H%M')}.pdf"
    pdf.output(str(report_filename))

    print("=" * 50)
    print(f"¡Reporte PDF generado exitosamente!")
    print(f"Ubicacion: {report_filename}")
    print("=" * 50)

    # Limpiar gráficas temporales
    if GRAPH_FLOW_PATH.exists(): os.remove(GRAPH_FLOW_PATH)
    if GRAPH_AFLUENCIA_PATH.exists(): os.remove(GRAPH_AFLUENCIA_PATH)


if __name__ == "__main__":
    main()