"""
Partida física de Tres en Raya entre el robot Niryo y un humano, usando el agente PPO.

Flujo de la partida:
    1. Cargar el checkpoint PPO (Ray RLlib Old Stack).
    2. Al inicio, el humano elige con MediaPipe quién mueve primero.
    3. Turno del robot: PPO infiere los logits --> se filtra la mejor casilla legal --> el brazo coloca la ficha.
    4. Turno del humano: coloca ficha verde --> cierra el puño --> el robot escanea el tablero.
    5. Se repite hasta que hay ganador o empate.

A diferencia del DQN, el PPO usa un espacio de observación Box(9,) sin máscara de acciones.
Los movimientos ilegales se filtran manualmente en pick_action_from_logits() tomando el argmax solo entre las casillas libres (board_rl[i] == 0.0).

    Universidad de La Laguna 
    Escuela Superior de Ingeniería y Tecnología (ULL-ESIT)
    Trabajo Fin de Grado
    Autora: Gabriela Del Valle Perdomo Velázquez

"""

import os

import torch
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

# Desactivar exportación de métricas de Ray para reducir ruido en consola
os.environ["RAY_DISABLE_METRICS_EXPORT"] = "1"

from ray.rllib.algorithms.algorithm import Algorithm
from ray.tune.registry import register_env

from environment import TicTacToe


def env_creator(config):
    """Creador de entorno para el registro de Ray Tune."""
    return TicTacToe(config)


register_env("tictactoe", env_creator)

# Ruta al checkpoint PPO del Old Stack
CHECKPOINT_PATH = r"C:\Users\gaby4\OneDrive\Escritorio\Códigos definitivos TFG\TicTacToe_PPO (OLD STACK)_def\checkpoint_tictactoe_90" # --> se debe ajustar a la propia ruta

print("Cargando modelo PPO (Old Stack)")
algo = Algorithm.from_checkpoint(os.path.abspath(CHECKPOINT_PATH))
# En el Old Stack, get_policy() devuelve la política con su TorchModelV2
policy = algo.get_policy("shared_policy")
print("Modelo PPO cargado correctamente.")

from robot_control import (robot, pos_observacion_tablero, pos_observacion_fichas, dejar_casilla, comprobar_ganador, mostrar_tablero)
from ObservarTablero import observar_tablero
from CogerYColocar import coger_y_colocar
from mediapipe_privada import esperar_puno_cerrado, elegir_quien_empieza


def traducir_estado_vision_a_rl(estado):
    """Convierte el estado visual (lista de strings) a array float32 para el PPO.

    El PPO usa un espacio de observación Box(-1.0, 1.0, (9,)) sin máscara.

    Argumentos:
        estado (list): Lista de 9 strings ('-', 'H', 'R').

    Retorna:
        numpy.ndarray: Array float32 de shape (9,) con 1.0='R', -1.0='H', 0.0='-'.
    """
    tabla = {'R': 1.0, 'H': -1.0, '-': 0.0}
    return np.array([tabla[c] for c in estado], dtype=np.float32)


def pick_action_from_logits(logits, board_rl):
    """Selecciona la mejor acción legal a partir de los logits del PPO.

    El PPO no usa action_mask en el espacio de observación, por lo que los
    logits incluyen las 9 casillas sin penalización. Se filtra manualmente:
    si el argmax global es legal se usa directamente, si no, se toma el
    argmax solo entre las casillas libres (board_rl[i] == 0.0).

    Argumentos:
        logits (numpy.ndarray): Array de shape (9,) con los logits del PPO.
        board_rl (numpy.ndarray): Estado del tablero (1.0, -1.0, 0.0).

    Retorna:
        int: Índice de la casilla (0-8) elegida.
    """
    legal = [i for i in range(9) if board_rl[i] == 0.0]
    best = int(np.argmax(logits))
    if best in legal:
        return best
    return max(legal, key=lambda i: logits[i])


def turno_robot(estado):
    """Ejecuta el turno del robot: infiere con PPO y coloca la ficha azul.

    Argumentos:
        estado (list): Estado actual del tablero (9 strings).

    Retorna:
        tuple: (estado actualizado, resultado o None)
    """
    if not any(c == '-' for c in estado):
        return estado, 'Empate'

    # Convertir estado visual a tensor PyTorch para el modelo PPO
    estado_rl = traducir_estado_vision_a_rl(estado)
    obs_tensor = torch.from_numpy(estado_rl).unsqueeze(0)  # Shape: (1, 9)

    # Sin descenso de gradiente 
    with torch.no_grad():
        # En Old Stack, policy.model() devuelve (logits, state)
        logits, _ = policy.model({"obs": obs_tensor})
        logits = logits.cpu().numpy()[0]  # Shape: (9,)

    # Filtrar casillas ilegales antes de decidir (PPO no tiene action_mask)
    casilla = pick_action_from_logits(logits, estado_rl)
    print(f"\n> Robot (PPO) elige casilla: {casilla}")

    # Se busca la pieza en la mesa y se lleva a la casilla elegida de los logits 
    coger_y_colocar(robot, pos_observacion_tablero, pos_observacion_fichas, dejar_casilla, casilla)

    estado[casilla] = 'R'
    print("\n--- Estado tras el turno del robot ---")
    mostrar_tablero(estado)

    return estado, comprobar_ganador(estado)


def turno_humano(estado, landmarker):
    """Espera el puño cerrado del humano y escanea el tablero actualizado.

    Argumentos:
        estado (list): Estado actual del tablero (9 strings).
        landmarker: Instancia de HandLandmarker de MediaPipe.

    Retorna:
        tuple: (estado actualizado, resultado o None)
    """
    print("\n> Tu turno. Coloca tu ficha verde en el tablero.")
    print("> Cuando termines, cierra el puño 2 segundos frente a la cámara.")

    # Se espera detectar puño frente a la cámara
    esperar_puno_cerrado(landmarker)

    #Se observa el tablero tras el juego del humano
    print("\n[ROBOT] Observando el tablero...")
    # sum(..., []) aplana la matriz 3x3 devuelta por observar_tablero a lista plana
    estado = sum(observar_tablero(robot, pos_observacion_tablero), [])
    print("\n--- Estado tras el turno del humano ---")
    mostrar_tablero(estado)


    return estado, comprobar_ganador(estado)


def jugar_partida():
    """Bucle principal de la partida: alterna turnos hasta que hay resultado."""

    estado = ['-'] * 9
    resultado = None

    print("\n-------------------------------------")
    print(" TRES EN RAYA — Agente PPO (Old Stack)")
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

    # El humano elige quién mueve primero con el gesto de mano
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
    print("\nPartida terminada. Desconectando.")


if __name__ == "__main__":
    jugar_partida()
    robot.close_connection()
