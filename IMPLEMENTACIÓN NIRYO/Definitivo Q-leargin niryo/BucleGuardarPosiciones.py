"""
Utilidad de calibración guardada en JSON las posiciones articulares del robot.

Script de uso único que debe ejecutarse antes de la primera partida para
registrar las posiciones de:
    - Observación del tablero ("Observacion")
    - Observación de la mesa de fichas ("ObservacionFichas")
    - Nueve casillas del tablero ("casilla0" -"casilla8")

El operador mueve el brazo manualmente a cada posición (modo freemotion)
y pulsa ENTER para registrarla. El resultado se guarda en mis_posiciones.json,
que luego lee robot_control.py al arrancar el juego.

Universidad de La Laguna 
Escuela Superior de Ingeniería y Tecnología (ULL-ESIT)
Trabajo Fin de Grado
Autora: Gabriela Del Valle Perdomo Velázquez

"""

import json
from pyniryo import NiryoRobot, PoseObject

# Dirección IP del robot en la red local del laboratorio (ajustar según corresponda)
ip_robot = "10.10.10.10"
archivo_json = "mis_posiciones.json"

print("Conectando el robot...")
robot = NiryoRobot(ip_robot) # Crea una instancia de NiryoRobot y se conecta al robot
print("Calibrando...")
robot.calibrate_auto() # Calibración automática del robot
robot.update_tool() # Actualiza la herramienta (pinza) para que el robot conozca su posición y orientación

posiciones_guardadas = {} # Diccionario para almacenar las posiciones guardadas

# Nombres de las posiciones de casilla del tablero (orden fila por fila, izquierda a derecha)
posiciones_dejar = [
    "casilla0", "casilla1", "casilla2",
    "casilla3", "casilla4", "casilla5",
    "casilla6", "casilla7", "casilla8",
]

# Nombres de las posiciones de observación (tablero y mesa de fichas)
posiciones_observacion = ["Observacion", "ObservacionFichas"]

print("\n INICIANDO GUARDADO DE POSICIONES")
print("Mueve el brazo con el freemotion a cada posición y pulsa enter cuando estés listo.\n")

# 1. Guardar posiciones de observación cenital
print("\n--- POSICIONES DE OBSERVACIÓN ---")
for nombre in posiciones_observacion:
    input(f"Mueve el robot a la posición {nombre}. Luego, pulsa enter.")
    # get_pose() devuelve un PoseObject, to_list() serializa [x, y, z, roll, pitch, yaw]
    posiciones_guardadas[nombre] = robot.get_pose().to_list()
    print(f"Posición '{nombre}' guardada.")

# 2. Guardar posiciones de cada casilla del tablero
print("\n--- POSICIONES DE LAS CASILLAS ---")
for nombre in posiciones_dejar:
    input(f"Mueve el robot a {nombre}. Luego, pulsa enter.")
    posiciones_guardadas[nombre] = robot.get_pose().to_list()
    print(f"Posición '{nombre}' guardada.")

# Volcar el diccionario a JSON con indentación 
with open(archivo_json, 'w') as archivo:
    json.dump(posiciones_guardadas, archivo, indent=4)

robot.close_connection()
print(f"\nTodas las posiciones se han guardado en '{archivo_json}'.")
