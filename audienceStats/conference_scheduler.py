import time
import subprocess
from datetime import datetime, timedelta

# --- 1. ITINERARIO DE CONFERENCIAS ---
# (Extraído de la imagen)
# Usamos formato HH:MM de 24 horas
CONFERENCE_SCHEDULE = [
    {
        "id": "C01", "name": "Panel: La experiencia americana...",
        "start": "09:40", "end": "10:20"
    },
    {
        "id": "C02", "name": "Panel: Exactitud y Regulación...",
        "start": "11:00", "end": "11:40"
    },
    {
        "id": "C03", "name": "Panel: El Poder de los Datos...",
        "start": "11:40", "end": "12:30"
    },
    {
        "id": "C04", "name": "Conferencia: Cumplimiento y Eficiencia Fiscal...",
        "start": "12:30", "end": "13:00"
    },
    {
        "id": "C05", "name": "Mesa de Diálogo: ASEA CFE PROFECO",
        "start": "14:20", "end": "14:50"
    },
    {
        "id": "C06", "name": "Conferencia: Electromovilidad en Marcha...",
        "start": "14:50", "end": "15:20"
    },
    {
        "id": "C07", "name": "Conferencia: Mercados internacionales...",
        "start": "15:20", "end": "15:50"
    },
    {
        "id": "C08", "name": "Conferencia: Desafíos y Oportunidades...",
        "start": "16:30", "end": "17:00"
    },
    {
        "id": "C09", "name": "Conferencia: Visión de Petróleos Mexicanos...",
        "start": "17:00", "end": "17:30"
    },
]

# Buffers de tiempo (10 minutos antes y después)
PRE_BUFFER = timedelta(minutes=10)
POST_BUFFER = timedelta(minutes=10)
# Con qué frecuencia el scheduler revisa la hora
CHECK_INTERVAL_SECONDS = 30


# --- 2. FUNCIÓN DE AYUDA PARA OBTENER HORA ---
def get_time_obj(time_str):
    """Convierte un string 'HH:MM' a un objeto time."""
    return datetime.strptime(time_str, '%H:%M').time()


# --- 3. LÓGICA DEL SCHEDULER ---
def run_scheduler():
    current_state = "SLEEPING"
    active_process = None
    active_conference = None

    print("Iniciando Scheduler de Conferencias. Estado inicial: SLEEPING")
    print("Revisando la hora cada 30 segundos... Presiona Ctrl+C para salir.")

    while True:
        try:
            now = datetime.now()
            current_time = now.time()

            # --- 4. Encontrar si una conferencia debe estar activa ---
            conference_to_run = None
            for conf in CONFERENCE_SCHEDULE:
                start_time = get_time_obj(conf["start"])
                end_time = get_time_obj(conf["end"])

                # Calcular ventanas de tiempo con buffers
                logging_start_time = (datetime.combine(now.date(), start_time) - PRE_BUFFER).time()
                logging_end_time = (datetime.combine(now.date(), end_time) + POST_BUFFER).time()

                # Manejar el caso de medianoche (poco probable aquí, pero buena práctica)
                if logging_start_time > logging_end_time:
                    if current_time >= logging_start_time or current_time <= logging_end_time:
                        conference_to_run = conf
                        break
                else:
                    if logging_start_time <= current_time <= logging_end_time:
                        conference_to_run = conf
                        break

            # --- 5. MÁQUINA DE ESTADOS ---

            # --- ESTADO: SLEEPING ---
            if current_state == "SLEEPING":
                if conference_to_run:
                    # Hora de despertar!
                    print(
                        f"[{current_time}] WAKE: Despertando para '{conference_to_run['name']}' (ID: {conference_to_run['id']})")
                    print("...Iniciando proceso de logging 'audience_logger.py'...")

                    # Iniciar el script de logging en un proceso separado
                    active_process = subprocess.Popen(
                        ["python3", "audience_logger.py", conference_to_run['id']],
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE
                    )

                    active_conference = conference_to_run
                    current_state = "LOGGING"
                    print(f"[{current_time}] STATE: Cambiado a LOGGING")
                else:
                    # Sigue durmiendo
                    pass  # print(f"[{current_time}] SLEEP: No hay conferencias. Durmiendo...")

            # --- ESTADO: LOGGING ---
            elif current_state == "LOGGING":
                if conference_to_run is None or conference_to_run['id'] != active_conference['id']:
                    # Hora de dormir!
                    print(f"[{current_time}] SLEEP: Finalizó la ventana de logging para '{active_conference['name']}'")
                    print("...Terminando proceso 'audience_logger.py'...")

                    # Detener el proceso de logging
                    active_process.terminate()
                    try:
                        # Esperar 5 segundos a que termine
                        active_process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        print("...Proceso no terminó, forzando detención (kill)...")
                        active_process.kill()

                    print(f"[{current_time}] REPORT: Generando reporte PDF para {active_conference['id']}...")

                    # Llamar al script de reporte
                    subprocess.run(
                        ["python3", "generate_single_report.py", active_conference['id'], active_conference['name']]
                    )

                    print(f"[{current_time}] STATE: Reporte generado. Volviendo a SLEEPING.")
                    active_process = None
                    active_conference = None
                    current_state = "SLEEPING"
                else:
                    # Sigue loggeando
                    pass  # print(f"[{current_time}] LOG: Logging en progreso para {active_conference['id']}...")

            # Esperar para el siguiente chequeo
            time.sleep(CHECK_INTERVAL_SECONDS)

        except KeyboardInterrupt:
            print("\nDetención manual detectada. Terminando procesos...")
            if active_process:
                active_process.terminate()
                print("Proceso de logging detenido.")
            break


if __name__ == "__main__":
    run_scheduler()