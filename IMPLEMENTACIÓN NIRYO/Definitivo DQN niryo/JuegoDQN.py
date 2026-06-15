"""
Partida física de Tres en Raya entre el robot Niryo y un humano, usando el agente DQN.

Flujo de la partida:
    1. Cargar el checkpoint DQN (Ray RLlib Old Stack) con TorchMaskedActions.
    2. Al inicio, el humano elige con MediaPipe quién mueve primero.
    3. Turno del robot: DQN infiere la mejor casilla --> el brazo coloca la ficha azul.
    4. Turno del humano: coloca ficha verde --> cierra el puño --> el robot escanea el tablero.
    5. Se repite hasta que hay ganador o empate.

El agente DQN siempre representa el tablero desde su perspectiva:
    'R' (robot) → 1.0, 'H' (humano) → -1.0, '-' (vacío) → 0.0
La máscara de acciones pone -1e9 en las casillas ya ocupadas para que el argmax nunca elija una casilla ilegal.

    Universidad de La Laguna 
    Escuela Superior de Ingeniería y Tecnología (ULL-ESIT)
    Trabajo Fin de Grado
    Autora: Gabriela Del Valle Perdomo Velázquez


"""

import os

import torch
import torch.nn as nn
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

# Desactivar exportación de métricas de Ray para reducir ruido en consola
os.environ["RAY_DISABLE_METRICS_EXPORT"] = "1"

from ray.rllib.algorithms.algorithm import Algorithm
from ray.tune.registry import register_env
from ray.rllib.models import ModelCatalog
from ray.rllib.algorithms.dqn.dqn_torch_model import DQNTorchModel

from environment import TicTacToe


class TorchMaskedActions(DQNTorchModel, nn.Module):
    """Red neuronal DQN con action masking para casillas ocupadas.

    Arquitectura: Linear(9→128) → ReLU → Linear(128→128) → ReLU → Linear(128→9).
    En forward() suma -1e9 a los logits de casillas ocupadas para que el argmax nunca elija movimientos ilegales.

    Es idéntica a la definida en train.py para que el checkpoint cargue correctamente.
    """

    def __init__(self, obs_space, action_space, num_outputs, model_config, name, **kw):
        DQNTorchModel.__init__(self, obs_space, action_space, num_outputs, model_config, name, **kw)
        nn.Module.__init__(self)
        self.q_net = nn.Sequential(
            nn.Linear(9, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_space.n),
        )
        self.advantage_module = nn.Identity()
        self.value_module = nn.Identity()
        self._last_batch_size = 1

    def forward(self, input_dict, state, seq_lens):
        """Devuelve los Q-values enmascarados para las casillas disponibles.

        Argumentos:
            input_dict (dict): Contiene 'obs' con 'observation' y 'action_mask'.
            state: Estado recurrente (no usado, DQN es feed-forward).
            seq_lens: Longitudes de secuencia (no usadas).

        Retorna:
            tuple: (logits enmascarados, state)
        """
        action_mask = input_dict["obs"]["action_mask"]
        obs = input_dict["obs"]["observation"]
        self._last_batch_size = obs.shape[0]
        action_logits = self.q_net(obs)
        # Restar 1e9 a casillas ocupadas para que nunca sean el argmax
        inf_mask = (1.0 - action_mask) * -1e9
        return action_logits + inf_mask, state

    def value_function(self):
        """Función de valor requerida por la API de RLlib (devuelve ceros para DQN)."""
        return torch.zeros(self._last_batch_size, device=next(self.parameters()).device)


def env_creator(config):
    """Creador de entorno para el registro de Ray Tune."""
    return TicTacToe(config)


# Registrar el entorno y el modelo personalizado antes de cargar el checkpoint
register_env("tictactoe_v2", env_creator)
ModelCatalog.register_custom_model("pa_model", TorchMaskedActions)

# Ruta al checkpoint DQN entrenado
CHECKPOINT_PATH = r"C:\Users\gaby4\OneDrive\Escritorio\Códigos definitivos TFG\TictacToe_DQN_def\checkpoints" #--> Se debe ajustar a la ruta concreta

print("Cargando modelo DQN.")
algo = Algorithm.from_checkpoint(os.path.abspath(CHECKPOINT_PATH))
policy = algo.get_policy("shared_policy")
print("Modelo DQN cargado correctamente.")

from robot_control import (robot, pos_observacion_tablero, pos_observacion_fichas, dejar_casilla, comprobar_ganador, mostrar_tablero)
from ObservarTablero import observar_tablero
from CogerYColocar import coger_y_colocar
from mediapipe_privada import esperar_puno_cerrado, elegir_quien_empieza


def traducir_estado_vision_a_rl(estado):
    """Convierte el estado visual (lista de strings) a tensores para el DQN.

    Argumentos:
        estado (list): Lista de 9 strings ('-', 'H', 'R').

    Retorna:
        tuple: (obs_array, mask_array) ambos numpy float32 de shape (9,).
    """
    tabla = {'R': 1.0, 'H': -1.0, '-': 0.0}
    obs = np.array([tabla[c] for c in estado], dtype=np.float32)
    # Máscara: 1.0 si la casilla está libre, 0.0 si está ocupada
    mask = (obs == 0.0).astype(np.float32)
    return obs, mask


def turno_robot(estado):
    """Ejecuta el turno del robot: infiere con DQN y coloca la ficha azul.

    Argumentos:
        estado (list): Estado actual del tablero (9 strings).

    Retorna:
        tuple: (estado actualizado, resultado o None)
    """
    if not any(c == '-' for c in estado):
        return estado, 'Empate'

    # Se traduce la información
    obs_array, mask_array = traducir_estado_vision_a_rl(estado)
    device = next(policy.model.parameters()).device

    # Convertir a tensores y construir el dict de entrada del modelo
    obs_tensor = torch.tensor([obs_array], dtype=torch.float32).to(device)
    mask_tensor = torch.tensor([mask_array], dtype=torch.float32).to(device)
    input_dict = {"obs": {"observation": obs_tensor, "action_mask": mask_tensor}}

    # Se desactiva el descenso de gradiente
    with torch.no_grad():
        logits, _ = policy.model(input_dict, None, None)
        q_values = logits.cpu().numpy()[0]  # Shape: (9,)

    # La máscara ya aplicó -1e9 a casillas ocupadas por lo que argmax siempre elige una libre
    casilla = int(np.argmax(q_values))
    print(f"\n> Robot (DQN) elige casilla: {casilla}")

    # Se desplaza con vision_pick a buscar una pieza y la deposita en la posición de la casilla seleccionada
    coger_y_colocar(robot, pos_observacion_tablero, pos_observacion_fichas, dejar_casilla, casilla)

    estado[casilla] = 'R'
    print("\n--- Estado tras el turno del robot ---")
    mostrar_tablero(estado)

    return estado, comprobar_ganador(estado)


def turno_humano(estado, landmarker):
    """Espera el puño cerrado del humano y escanea el tablero actualizado.

    Argumento:
        estado (list): Estado actual del tablero (9 strings).
        landmarker: Instancia de HandLandmarker de MediaPipe.

    Retorna:
        tuple: (estado actualizado, resultado o None)
    """
    print("\n> Tu turno. Coloca tu ficha verde en el tablero.")
    print("> Cuando termines, cierra el puño 2 segundos frente a la cámara.")

    esperar_puno_cerrado(landmarker)

    print("\n[ROBOT] Observando el tablero.")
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
    print(" TRES EN RAYA — Agente DQN")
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

    # El humano elige quién mueve primero con el gesto de la mano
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
