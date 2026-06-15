"""
Evaluación del agente DQN contra Minimax (oponente perfecto) en 1000 partidas.

El oponente Minimax calcula el movimiento óptimo en cada turno usando búsqueda
exhaustiva con poda alpha-beta implícita. El rol del agente se sortea al azar.

La implementación de Minimax aquí usa profundidad (depth) en las puntuaciones
para preferir victorias más rápidas: (10 - depth) gana, (depth - 10) pierde.
En el tablero vacío se elige esquina aleatoria para evitar el coste del primer cálculo.

Universidad de La Laguna 
Escuela Superior de Ingeniería y Tecnología (ULL-ESIT)
Trabajo Fin de Grado
Autora: Gabriela Del Valle Perdomo Velázquez


"""

import os
import random
import warnings

import ray
from ray.rllib.algorithms.algorithm import Algorithm
from ray.tune.registry import register_env
from ray.rllib.models import ModelCatalog

from environment import TicTacToe
from train import TorchMaskedActions

warnings.filterwarnings("ignore", category=DeprecationWarning)


def env_creator(config):
    """Creador de entorno para el registro de Ray Tune."""
    return TicTacToe(config)


def check_winner(board):
    """Comprueba si hay un ganador en el tablero.

    Argumentos:
        board (list): Estado del tablero (9 enteros).

    Retorna:
        int, str, or None: La marca del ganador (1 o -1), 'Draw' si empate, None si no terminó.
    """
    lines = [(0,1,2), (3,4,5), (6,7,8), (0,3,6), (1,4,7), (2,5,8), (0,4,8), (2,4,6)]
    for line in lines:
        if board[line[0]] != 0 and board[line[0]] == board[line[1]] == board[line[2]]:
            return board[line[0]]
    if 0 not in board:
        return 'Draw'
    return None


def minimax(board, depth, is_maximizing, opp_mark, agent_mark):
    """Algoritmo Minimax con factor de profundidad para preferir victorias rápidas.

    Argumentos:
        board (list): Estado mutable del tablero.
        depth (int): Profundidad actual de la recursión.
        is_maximizing (bool): True si es el turno del oponente Minimax.
        opp_mark (int): Ficha del oponente (1 o -1).
        agent_mark (int): Ficha del agente DQN (-opp_mark).

    Retorna:
        int: Puntuación del estado (positivo=bueno para oponente, negativo=bueno para agente).
    """
    winner = check_winner(board) # Verifica si hay un ganador o empate
    if winner == opp_mark:
        return 10 - depth    # Victoria del oponente devuelve puntuación positiva menos la profundidad que es el número de movimientos realizados (se incluyo la profundidad para preferir victorias rápidas)
    if winner == agent_mark:
        return depth - 10    # Victoria del agente devuelve puntuación negativa más la profundidad que es el número de movimientos realizados (se incluyo la profundidad para preferir victorias rápidas)
    if winner == 'Draw':
        return 0

    # Si la partida no ha terminado, se evalúan los movimientos posibles
    if is_maximizing:
        best_score = -float('inf')
        for i in range(9):
            if board[i] == 0:
                board[i] = opp_mark # Marcar la casilla con la ficha del oponente
                score = minimax(board, depth + 1, False, opp_mark, agent_mark) # Llamada recursiva para el turno del agente, lo que significa que el oponente ha hecho un movimiento y ahora es el turno del agente
                board[i] = 0
                best_score = max(score, best_score) # Actualiza la mejor puntuación para el oponente, buscando maximizar su puntuación
        return best_score
    else:
        best_score = float('inf')
        for i in range(9):
            if board[i] == 0:
                board[i] = agent_mark # Marcar la casilla con la ficha del agente

                score = minimax(board, depth + 1, True, opp_mark, agent_mark)
                board[i] = 0
                best_score = min(score, best_score) # Actualiza la mejor puntuación para el agente, buscando minimizar la puntuación del oponente
        return best_score


def get_minimax_action(board, opp_player_name):
    """Devuelve el movimiento óptimo para el oponente Minimax.

    En el estado inicial (tablero vacío) elige esquina aleatoria para evitar
    el coste computacional del primer nivel de Minimax.

    Argumentos:
        board (list): Estado actual del tablero.
        opp_player_name (str): 'player1' o 'player2'.

    Retorna:
        int: Índice de la casilla (0-8) óptima para el oponente.
    """
    opp_mark = 1 if opp_player_name == "player1" else -1
    agent_mark = -opp_mark
    available = [i for i in range(9) if board[i] == 0]

    if len(available) == 9:
        return random.choice([0, 2, 4, 6, 8])  # Esquina aleatoria en tablero vacío

    best_score = -float('inf')
    best_move = None
    b_copy = list(board) # Copia del tablero para simular movimientos sin alterar el original

    for i in available: # Itera sobre todas las casillas disponibles
        b_copy[i] = opp_mark # Simula colocar la ficha del oponente en la casilla i
        score = minimax(b_copy, 0, False, opp_mark, agent_mark) # Llama a minimax para evaluar el resultado de este movimiento
        b_copy[i] = 0 # Deshace el movimiento para probar la siguiente casilla
        if score > best_score: # Si la puntuación obtenida es mejor que la mejor encontrada hasta ahora, actualiza la mejor puntuación y el mejor movimiento
            best_score = score
            best_move = i

    return best_move


def main():
    """Carga el agente DQN y ejecuta 1000 partidas contra Minimax."""

    ray.init(ignore_reinit_error=True, log_to_driver=False)
    register_env("tictactoe_v2", env_creator)
    ModelCatalog.register_custom_model("pa_model", TorchMaskedActions) # Registra el modelo personalizado para manejar acciones enmascaradas

    checkpoint_path = os.path.abspath("checkpoints")

    try:
        algo = Algorithm.from_checkpoint(checkpoint_path) # Carga el agente DQN desde el punto de control especificado
    except Exception as e:
        print("Error al cargar:", e)
        return

    env = TicTacToe()
    episodes = 1000 # Número de partidas a evaluar
    # Inicializa contadores de resultados
    agent_wins =0
    draws =0
    agent_losses =0

    print(f"EVALUACIÓN DQN VS MINIMAX ({episodes} Partidas)")

    for ep in range(episodes):
        obs_dict, _ = env.reset()

        # Sortear roles para evaluar en ambas posiciones
        agent_player = "player1" if random.choice([True, False]) else "player2"
        opp_player = "player2" if agent_player == "player1" else "player1"

        while True:
            current_agent = list(obs_dict.keys())[0] # Determina el agente actual (player1 o player2)

            if current_agent == opp_player: # 
                # Turno del Minimax: movimiento óptimo del oponente
                action = get_minimax_action(env.board, opp_player)
            else:
                # Turno del agente DQN
                obs_ia = obs_dict[current_agent] # Obtiene la observación del agente DQN
                action = algo.compute_single_action(observation=obs_ia, policy_id="shared_policy", explore=False) # Calcula la acción del agente DQN sin exploración

            obs_dict, rewards, terminateds, truncateds, _ = env.step({current_agent: action}) # Ejecuta la acción en el entorno y obtiene la nueva observación, recompensas y estados de terminación

            if terminateds.get("__all__", False) or truncateds.get("__all__", False):
                if rewards.get(agent_player, 0) > 5:
                    agent_wins += 1
                elif rewards.get(opp_player, 0) > 5:
                    agent_losses += 1
                else:
                    draws += 1
                break

    print("\nRESULTADOS FINALES DQN VS MINIMAX")
    print(f"Victorias del DQN: {agent_wins} ({(agent_wins / episodes) * 100:.1f}%)")
    print(f"Empates:           {draws} ({(draws / episodes) * 100:.1f}%)")
    print(f"Derrotas del DQN:  {agent_losses} ({(agent_losses / episodes) * 100:.1f}%)")
    ray.shutdown()


if __name__ == "__main__":
    main()
