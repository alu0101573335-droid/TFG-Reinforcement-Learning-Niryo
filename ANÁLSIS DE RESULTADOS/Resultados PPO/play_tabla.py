"""
Partida interactiva con visualización de probabilidades de la política PPO.

Variante de play_vs_agent.py que, antes de cada movimiento del agente, extrae
los logits de la red PPO y aplica Softmax para mostrar la distribución de
probabilidades sobre las 9 casillas en formato de cuadrícula 3x3.

Nota: el Softmax incluye casillas ocupadas; sus probabilidades se distribuyen
igualmente pero el agente nunca las elige .



Universidad de La Laguna 
Escuela Superior de Ingeniería y Tecnología (ULL-ESIT)
Trabajo Fin de Grado
Autora: Gabriela Del Valle Perdomo Velázquez


"""

import numpy as np
from ray.rllib.algorithms.algorithm import Algorithm
from ray.tune.registry import register_env

from environment import TicTacToe


def env_creator(config):
    """Creación de entorno requerida por Ray para el registro.

    Argumentos:
        config (dict): Configuración de RLlib (puede estar vacía).

    Retorna:
        TicTacToe: Instancia del entorno multi-agente.
    """
    return TicTacToe(config)


# Registrar el entorno para que Algorithm.from_checkpoint() lo encuentre
register_env("tictactoe", env_creator)

# Ruta al checkpoint guardado por train.py (última iteración = 90)
checkpoint_path = "checkpoint_tictactoe_90"

print(f"Cargando agente desde: {checkpoint_path}...")

try:
    import os
    algo = Algorithm.from_checkpoint(os.path.abspath(checkpoint_path)) # Cargar el agente PPO desde el checkpoint
    print("Agente cargado con éxito.")
except Exception as e:
    print(f"Error al cargar. Asegúrate de que la carpeta '{checkpoint_path}' existe.")
    print(f"Detalle del error: {e}")
    exit()

# Crear el entorno, reiniciar y establecer el jugador humano
env = TicTacToe()
obs, _ = env.reset()
env.current_player = "player1"

print("\n¿Quieres ser player1 (X) o player2 (O)?")
print("1 --> Ser player1 (empiezas tú)")
print("2 --> Ser player2 (empieza el agente)")
choice = input("Elige (1 o 2): ")

human_player = "player1" if choice == "1" else "player2"
agent_player = "player2" if choice == "1" else "player1"


def print_board(board):
    """Imprime el tablero en formato 3x3 con símbolos X/O/.

    Argumentos:
        board (list): Lista de 9 enteros (1=X, -1=O, 0=vacío).
    """
    symbols = {1: "X", -1: "O", 0: "."}
    print()
    for i in range(3):
        row = [symbols[board[j]] for j in range(i * 3, i * 3 + 3)]
        print(f" {row[0]} | {row[1]} | {row[2]} ")
        if i < 2:
            print("---+---+---")
    print()


print("\nComienza la partida.")
print_board(env.board)

current_player = env.current_player

while True:
    if current_player == human_player:
        # Turno humano: pedir casilla válida
        print(f"Tu turno ({'X' if human_player == 'player1' else 'O'}). Elige 0-8:")
        while True:
            try:
                action = int(input("Tu movimiento (0-8): "))
                if 0 <= action <= 8 and env.board[action] == 0: # Validar que la casilla esté vacía y dentro del rango
                    break
                print("Movimiento inválido (casilla ocupada o fuera de rango).")
            except Exception:
                print("Escribe un número válido.")
    else:
        print(f"Pensando el agente ({'X' if agent_player == 'player1' else 'O'})...")
        observation = np.array(env.board, dtype=np.float32)

        # Se llama a compute_single_action() para obtener la acción del agente y los logits de la red

        action, state_outs, info = algo.compute_single_action(observation, policy_id="shared_policy", explore=False, full_fetch=True)

        # Extraer logits crudos de la red para calcular probabilidades
        logits = info.get("action_dist_inputs")

        if logits is not None:
            # Softmax numéricamente estable, restar el máximo antes de exp()
            exp_logits = np.exp(logits - np.max(logits))  
            probabilities = exp_logits / np.sum(exp_logits) # Normalizar para obtener distribución de probabilidad
            percentages = probabilities * 100

            print("\nRazonamiento del agente (probabilidades de acción):")
            for i in range(3):
                row_pct = percentages[i * 3: i * 3 + 3]
                print(f" {row_pct[0]:>6.1f}% | {row_pct[1]:>6.1f}% | {row_pct[2]:>6.1f}% ")
                if i < 2:
                    print("--------+--------+--------")
            print()

        print(f"Agente juega en casilla {action}")

    # Ejecutar el movimiento en el entorno
    action_dict = {current_player: action}
    obs, rewards, terminated, _, _ = env.step(action_dict)

    print_board(env.board)

    if terminated["__all__"]:
        if rewards.get(human_player, 0) > 0:
            print("\nGANASTE")
        elif rewards.get(agent_player, 0) > 0:
            print("\n GANA EL AGENTE.")
        else:
            print("\n EMPATE.")
        break

    # Cambiar turno al otro jugador
    current_player = env.current_player
