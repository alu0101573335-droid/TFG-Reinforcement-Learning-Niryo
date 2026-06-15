
"""
Evaluación del agente PPO entrenado contra un oponente Minimax perfecto en el juego Tic Tac Toe.

Este script carga un agente PPO previamente entrenado desde un checkpoint y lo enfrenta a un oponente
que utiliza la estrategia Minimax para tomar decisiones óptimas. Se ejecutan múltiples partidas y se registran 
los resultados para analizar el desempeño del agente PPO frente a un oponente perfecto.

Universidad de La Laguna 
Escuela Superior de Ingeniería y Tecnología (ULL-ESIT)
Trabajo Fin de Grado
Autora: Gabriela Del Valle Perdomo Velázquez


"""


import numpy as np
import random
import warnings
from ray.rllib.algorithms.algorithm import Algorithm
from ray.tune.registry import register_env 
from environment import TicTacToe

# Ocultar el DeprecationWarning
warnings.filterwarnings("ignore", category=DeprecationWarning)

def env_creator(config): 
    """Creación de entorno para el registro de Ray Tune."""
    return TicTacToe(config)


register_env("tictactoe", env_creator)

# Ruta al checkpoint de la última iteración de entrenamiento
checkpoint_path = "checkpoint_tictactoe_90"  

# Cargar el agente PPO desde el checkpoint
algo = Algorithm.from_checkpoint(__import__("os").path.abspath(checkpoint_path))


def check_winner(board):

    """Verifica si hay un ganador en el tablero.

    Argumentos:
        board (list): Estado actual del tablero como lista de 9 enteros.

    Retorna:
        int or str: 1 si gana el jugador 1, -1 si gana el jugador 2, 'Draw' si hay empate, None si no hay ganador.
    
    """
    lines = [(0,1,2), (3,4,5), (6,7,8), (0,3,6), (1,4,7), (2,5,8), (0,4,8), (2,4,6)]
    for line in lines:
        if board[line[0]] != 0 and board[line[0]] == board[line[1]] == board[line[2]]:
            return board[line[0]]
    if 0 not in board: return 'Draw'
    return None



def minimax(board, depth, is_maximizing, opp_mark, agent_mark):

    """Implementación del algoritmo Minimax para evaluar el mejor movimiento posible
    
    El oponente Minimax juega con la ficha opp_mark y maximiza su puntuación.
    El agente PPO juega con la ficha agent_mark y minimiza la puntuación del oponente.

    Argumentos:
        board (list): Estado actual del tablero como lista de 9 enteros.
        depth (int): Profundidad actual de la recursión.
        is_maximizing (bool): True si es el turno del oponente Minimax, False si es el turno del agente PPO.
        opp_mark (int): Valor de la ficha del oponente Minimax (1 o -1).
        agent_mark (int): Valor de la ficha del agente PPO (1 o -1).
    
    Retorna:
        int: Puntuación del tablero desde la perspectiva del oponente Minimax.
    
    """
    winner = check_winner(board) # Verifica si hay un ganador en el tablero actual

    if winner == opp_mark: return 10 - depth # Si gana el oponente, devuelve una puntuación positiva ajustada por la profundidad
    if winner == agent_mark: return depth - 10 # Si gana el agente, devuelve una puntuación negativa ajustada por la profundidad
    if winner == 'Draw': return 0

    # Si no hay ganador ni empate, se evalúa recursivamente el siguiente movimiento
    if is_maximizing:
        best_score = -float('inf') # Puntuación mínima inicial para el oponente Minimax
        for i in range(9):
            if board[i] == 0:
                board[i] = opp_mark
                score = minimax(board, depth + 1, False, opp_mark, agent_mark) # Llama recursivamente a minimax para el turno del agente PPO
                board[i] = 0
                best_score = max(score, best_score) # Actualiza la mejor puntuación para el oponente Minimax
        return best_score
    else:
        best_score = float('inf')
        for i in range(9):
            if board[i] == 0:
                board[i] = agent_mark # Coloca la ficha del agente PPO en la casilla vacía
                score = minimax(board, depth + 1, True, opp_mark, agent_mark) # Llama recursivamente a minimax para el turno del oponente Minimax
                board[i] = 0
                best_score = min(score, best_score) # Actualiza la mejor puntuación para el agente PPO, buscando minimizar la puntuación del oponente
        return best_score

def get_minimax_action(board, opp_player_name):
    """Devuelve el mejor movimiento posible para el oponente Minimax.  
    
    Se evalúa cada casilla vacía del tablero y se selecciona la que maximiza la puntuación del oponente Minimax.

    Argumentos:
        board (list): Estado actual del tablero como lista de 9 enteros.
        opp_player_name (str): Nombre del jugador oponente Minimax ("player1" o "player2").

    Retorna:
        int: Índice de la casilla (0-8) con mayor puntuación Minimax.
    
    """

    # Determinar las fichas del oponente y del agente PPO según el nombre del jugador
    opp_mark = 1 if opp_player_name == "player1" else -1
    agent_mark = -opp_mark # La ficha del agente PPO es la opuesta a la del oponente Minimax
    available = [i for i in range(9) if board[i] == 0] # Lista de casillas vacías en el tablero
    if len(available) == 9: return random.choice([0,2,4,6,8]) # Si el tablero está vacío, devuelve una casilla aleatoria entre las esquinas y el centro para mayor variabilidad
    best_score = -float('inf')
    best_move = None
    b_copy = list(board) # Crea una copia del tablero para evaluar los movimientos sin modificar el original
    for i in available:
        b_copy[i] = opp_mark # Coloca la ficha del oponente Minimax en la casilla vacía
        score = minimax(b_copy, 0, False, opp_mark, agent_mark) # Llama a minimax para evaluar el movimiento
        b_copy[i] = 0 # Restablece la casilla a vacía después de la evaluación

        # Actualiza la mejor puntuación y el mejor movimiento si se encuentra una puntuación mayor
        if score > best_score: 
            best_score = score
            best_move = i
    return best_move


env = TicTacToe()
episodes = 1000 # Número de partidas a evaluar
agent_wins=0
draws=0
agent_losses=0

print("--- EVALUACIÓN PPO VS OPONENTE PERFECTO (1000 Partidas) ---")

for ep in range(episodes):
    obs, _ = env.reset()
    agent_player = "player1" if random.choice([True, False]) else "player2"
    opp_player = "player2" if agent_player == "player1" else "player1"

    while True:
        current_agent = list(obs.keys())[0]
        
        if current_agent == opp_player:
            # TURNO OPONENTE MINIMAX : se asume que el oponente juega de manera óptima
            action = get_minimax_action(env.board, opp_player)
        else:
            # TURNO AGENTE PPO: se obtiene la acción del agente PPO entrenado 
            action = algo.compute_single_action(obs[current_agent], policy_id="shared_policy", explore=False)

        next_obs, rewards, terminated, truncated, _ = env.step({current_agent: action})
        if terminated.get("__all__", False) or truncated.get("__all__", False):
            if rewards.get(agent_player, 0) > 0: agent_wins += 1 # Si el agente PPO gana, se incrementa el contador de victorias
            elif rewards.get(opp_player, 0) > 0: agent_losses += 1 # Si el oponente Minimax gana, se incrementa el contador de derrotas
            else: draws += 1
            break
        obs = next_obs

print("\n--- RESULTADOS FINALES ---")
print(f"Victorias del PPO: {agent_wins} ({(agent_wins/episodes)*100:.1f}%)")
print(f"Empates:           {draws} ({(draws/episodes)*100:.1f}%)")
print(f"Derrotas del PPO:  {agent_losses} ({(agent_losses/episodes)*100:.1f}%)")