"""
Conexión única al robot Niryo y utilidades de lógica de juego.

Centralizar la conexión aquí evita abrir múltiples sockets TCP simultáneos
al mismo robot, lo cual causaría errores de acceso concurrente, rediseñado de vision_hader.

También expone funciones de lógica de juego independientes del tipo de agente:
    - comprobar_ganador(estado): detecta victoria, derrota o empate.
    - mostrar_tablero(estado): imprime el estado 3x3 en la consola.

Importar desde aquí hace que cualquier agente (Q-Learning, DQN, PPO) use
exactamente las mismas utilidades sin duplicar código.


 Universidad de La Laguna 
    Escuela Superior de Ingeniería y Tecnología (ULL-ESIT)
    Trabajo Fin de Grado
    Autora: Gabriela Del Valle Perdomo Velázquez

"""

import json
from pyniryo import NiryoRobot, PoseObject

# IP del robot en la red local del taller
_IP_ROBOT = "10.10.10.10"

# Conexión, calibración y configuración inicial del robot
robot = NiryoRobot(_IP_ROBOT)
robot.calibrate_auto()          # Calibración automática de los encoders
robot.update_tool()             # Detecta la herramienta montada (pinza electromagnética)
robot.set_arm_max_velocity(50)  # Velocidad máxima al 50% para movimientos seguros en partidas

print("[robot_control] Robot conectado y listo.")

# Workspaces calibrados en el Vision Tool de Niryo Studio
WORKSPACE_TABLERO = "TicTacTeo"  # Workspace del tablero (usado en ObservarTablero)
WORKSPACE_FICHAS = "TicTacTeo"   # Workspace de la mesa de fichas (usado en CogerYColocar)

# Cargar posiciones articulares guardadas durante la calibración previa
with open("mis_posiciones.json", "r") as _f:
    _pos = json.load(_f)

pos_observacion_tablero = PoseObject(*_pos["Observacion"])               # Guarda la posición de observación del tablero
pos_observacion_fichas = PoseObject(*_pos["ObservacionFichas"])          # Guarda la posición de observación de las fichas

# Diccionario {0-8: PoseObject} con la posición de cada casilla del tablero
dejar_casilla = {i: PoseObject(*_pos[f"casilla{i}"]) for i in range(9)}


def comprobar_ganador(estado):
    """Comprueba si hay un ganador, empate o si la partida continúa.

    Argumentos:
        estado (list): Lista plana de 9 elementos con valores '-', 'H' o 'R'.

    Retorna:
        str or None: 'R' (robot gana), 'H' (humano gana), 'Empate', o None si continúa.
    """
    lineas = [
        [0, 1, 2], [3, 4, 5], [6, 7, 8],  # filas
        [0, 3, 6], [1, 4, 7], [2, 5, 8],  # columnas
        [0, 4, 8], [2, 4, 6],             # diagonales
    ]
    for a, b, c in lineas:
        if estado[a] == estado[b] == estado[c] and estado[a] != '-': # Si hay tres iguales y no son '-', hay un ganador
            return estado[a]
    if '-' not in estado:
        return 'Empate'
    return None


def mostrar_tablero(estado):
    """Imprime el tablero en consola en formato 3x3 con separadores.

    Argumentos:
        estado (list): Lista plana de 9 elementos con valores '-', 'H' o 'R'.
    """
    for i in range(0, 9, 3):
        print(f"  {estado[i]} | {estado[i + 1]} | {estado[i + 2]}")
        if i < 6:
            print("  ---------")
