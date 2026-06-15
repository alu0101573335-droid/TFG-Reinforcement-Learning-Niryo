"""
Partida física de Tres en Raya entre el robot Niryo y un humano, usando el agente Q-Learning.

Flujo de la partida:
    1. Cargar la Q-Table serializada en qtable.pkl.
    2. Al inicio, el humano elige con MediaPipe quién mueve primero.
    3. Turno del robot: consultar la Q-Table con el estado actual y elegir la casilla libre con mayor Q-value, luego el brazo coloca la ficha azul.
    4. Turno del humano: coloca ficha verde, cierra el puño y el robot escanea el tablero.
    5. Se repite hasta que hay ganador o empate.

El estado visual ('-'/'H'/'R') se convierte a tupla numérica (0/-1/1) para indexar el diccionario Q-Table que aprendió durante el entrenamiento.


    Universidad de La Laguna 
    Escuela Superior de Ingeniería y Tecnología (ULL-ESIT)
    Trabajo Fin de Grado
    Autora: Gabriela Del Valle Perdomo Velázquez

"""

import pickle
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from robot_control import (robot, pos_observacion_tablero, pos_observacion_fichas, dejar_casilla, comprobar_ganador, mostrar_tablero)
from ObservarTablero import observar_tablero
from CogerYColocar import coger_y_colocar
from mediapipe_privada import esperar_puno_cerrado, elegir_quien_empieza

# Cargar la Q-Table entrenada desde memoria
with open("qtable.pkl", "rb") as f:
    q_table = pickle.load(f)

print("Q-Table cargada correctamente.")


def traducir_estado(estado):
    """Convierte el estado visual a tupla numérica que indexa la Q-Table.

    Argumentos:
        estado (list): Lista de 9 strings ('-', 'H', 'R').

    Retorna:
        tuple: Tupla de 9 enteros (0=vacío, 1=robot, -1=humano).
    """
    tabla = {'R': 1, 'H': -1, '-': 0}
    return tuple(tabla[c] for c in estado)


def elegir_casilla(estado):
    """Consulta la Q-Table y devuelve la casilla libre con mayor Q-value.

    Si el estado no está en la Q-Table (estado no visto durante entrenamiento), elige una casilla libre al azar para evitar errores.

    Argumentos:
        estado (list): Lista de 9 strings con el estado actual.

    Retorna:
        int: Índice de la casilla (0-8) elegida.
    """
    state = traducir_estado(estado)
    casillas_libres = [i for i, c in enumerate(estado) if c == '-']

    if state in q_table and q_table[state]:
        # Argmax de Q-values entre las casillas libres únicamente
        return max(casillas_libres, key=lambda a: q_table[state].get(a, -float('inf')))

    print("(Estado desconocido en Q-Table, eligiendo al azar)")
    return np.random.choice(casillas_libres)


def turno_robot(estado):
    """Ejecuta el turno del robot: consulta la Q-Table y coloca la ficha azul.

    Argumentos:
        estado (list): Estado actual del tablero (9 strings).

    Retorna:
        tuple: (estado actualizado, resultado o None)
    """

    # Si no hay casillas vacías es un empate
    if not any(c == '-' for c in estado):
        return estado, 'Empate'

    # El agente elige la casilla según el estado de la partida
    casilla = elegir_casilla(estado)
    print(f"\n> Robot elige casilla: {casilla}")

    #Según su casilla elegida, busca una pieza con vision_pick y la pone en la casilla en cuestión

    coger_y_colocar(robot, pos_observacion_tablero, pos_observacion_fichas, dejar_casilla, casilla)

    #Guarda en el estado, en la casilla que jugó, el indentificador de robot
    estado[casilla] = 'R'

    # Se imprime el estado del tablero después de la jugada del robot
    print("\n--- Estado tras el turno del robot ---")
    mostrar_tablero(estado)

    return estado, comprobar_ganador(estado)


def turno_humano(estado, landmarker):
    """Espera el puño cerrado del humano, escanea el tablero y actualiza el estado.

    Argumentos:
        estado (list): Estado actual del tablero (9 strings).
        landmarker: Instancia de HandLandmarker de MediaPipe.

    Retorna:
        tuple: (estado actualizado, resultado o None)
    """
    print("\n> Tu turno. Coloca tu ficha verde en el tablero.")
    print("> Cuando termines, cierra el puño 2 segundos frente a la cámara.")

    # Se espera a detectar un puño en la cámara
    esperar_puno_cerrado(landmarker)
    
    # Se observa el tablero y se imprime el estado después del aviso del humano de que ya jugó
    print("\n[ROBOT] Observando el tablero...")
    # sum(..., []) aplana la matriz 3x3 devuelta por observar_tablero a lista plana
    estado = sum(observar_tablero(robot, pos_observacion_tablero), [])
    print("\n--- Estado tras el turno del humano ---")
    mostrar_tablero(estado)

    return estado, comprobar_ganador(estado)


def jugar_partida():

    """Bucle principal de la partida: alterna turnos hasta que hay un resultado."""

    # Inicializa
    estado = ['-'] * 9
    resultado = None

    print("\n-------------------------------------")
    print(" TRES EN RAYA — Agente Q-Learning")
    print("----------------------------------------\n")

    # Crear el HandLandmarker de MediaPipe Tasks para detectar gestos
    landmarker = mp_vision.HandLandmarker.create_from_options(
        mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path="hand_landmarker.task"),
            num_hands=2,
        )
    )

    robot.move(pos_observacion_tablero)
    robot.release_with_tool()  # Asegurar pinza abierta al inicio

    # El humano elige quién mueve primero con un gesto de mano
    quien_empieza = elegir_quien_empieza(landmarker)
    print(f"\n Empieza el {quien_empieza.upper()} \n")
    mostrar_tablero(estado)

    if quien_empieza == 'robot':
        # Robot --> Humano --> Robot --> ...
        while True:
            estado, resultado = turno_robot(estado)
            if resultado:
                break
            estado, resultado = turno_humano(estado, landmarker)
            if resultado:
                break
    else:
        # Humano --> Robot --> Humano --> ...
        while True:
            estado, resultado = turno_humano(estado, landmarker)
            if resultado:
                break
            estado, resultado = turno_robot(estado)
            if resultado:
                break

    mensajes = {'R': "\nGANO EL AGENTE", 'H': "\nGANASTE", 'Empate': "\nEMPATE"}
    print(mensajes.get(resultado, "\nPartida finalizada."))

    robot.move(pos_observacion_tablero)
    print("\nPartida terminada. Desconectando...")


if __name__ == "__main__":
    jugar_partida()
    robot.close_connection()
