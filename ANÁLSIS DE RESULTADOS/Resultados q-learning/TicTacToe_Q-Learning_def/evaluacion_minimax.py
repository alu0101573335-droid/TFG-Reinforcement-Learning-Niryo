"""
Evaluación del agente Q-Learning contra Minimax (oponente perfecto) en 1000 partidas.

Minimax es un oponente que juega de forma óptima: nunca comete errores.
Contra Minimax, el mejor resultado posible para el agente es empatar todas las
partidas (si el agente también juega perfectamente).


Universidad de La Laguna 
Escuela Superior de Ingeniería y Tecnología (ULL-ESIT)
Trabajo Fin de Grado
Autora: Gabriela Del Valle Perdomo Velázquez


"""

import math

from environment import TicTacToeEnvironment
from train import QLearningAgent


def minimax(env_state, is_maximizing):
    """Calcula recursivamente el valor óptimo del estado para el oponente Minimax.

    El oponente Minimax juega con la ficha -1 y maximiza su puntuación.
    El agente Q-Learning juega con 1 y es el minimizador.

    Argumentos:
        env_state (list): Estado actual del tablero como lista de 9 enteros.
        is_maximizing (bool): True si es el turno del oponente Minimax.

    Retorna:
        int: +10 si gana el oponente, -10 si gana el agente, 0 si es empate.
    """
    win_conditions = [(0,1,2), (3,4,5), (6,7,8), (0,3,6), (1,4,7), (2,5,8), (0,4,8), (2,4,6)]

    for w in win_conditions:
        if env_state[w[0]] == env_state[w[1]] == env_state[w[2]] != 0:
            if env_state[w[0]] == -1:
                return 10   # Gana el oponente Minimax
            else:
                return -10  # Gana el agente

    if all(x != 0 for x in env_state):
        return 0  # Empate: tablero lleno sin ganador

    # Si no hay ganador ni empate, se evalúa recursivamente el siguiente movimiento
    # Si es el turno del oponente Minimax, busca maximizar su puntuación usando la función recursiva minimax.

    if is_maximizing:
        # Turno del oponente: busca el movimiento que maximiza su puntuación
        best_score = -math.inf # Puntuación mínima inicial
        for i in range(9):                                           # Recorre todas las casillas del tablero
            if env_state[i] == 0:                                    # Si la casilla está vacía
                env_state_copy = list(env_state)                     # Crea una copia del estado del tablero
                env_state_copy[i] = -1                               # Coloca la ficha del oponente Minimax
                score = minimax(env_state_copy, False)               # Llama recursivamente a minimax para el caso del agente.
                best_score = max(score, best_score)                  # Actualiza la mejor puntuación encontrada
        return best_score
    else:
        # Turno del agente: se asume que minimiza la puntuación del oponente
        best_score = math.inf 
        for i in range(9): 
            if env_state[i] == 0:
                env_state_copy = list(env_state)
                env_state_copy[i] = 1  # Ficha del agente
                score = minimax(env_state_copy, True)
                best_score = min(score, best_score)
        return best_score


def mejor_movimiento_perfecto(estado):
    """Devuelve el movimiento óptimo para el oponente Minimax.

    Argumentos:
        estado (tuple): Estado actual del tablero.

    Retorna:
        best_move (int): Índice de la casilla (0-8) con mayor puntuación Minimax.
    """
    best_score = -math.inf                          # Puntuación mínima inicial
    best_move = None                                # Índice de la mejor casilla encontrada
    for i in range(9):                              # Recorre todas las casillas del tablero
        if estado[i] == 0:                          # Si la casilla está vacía
            estado_copy = list(estado)              # Crea una copia del estado del tablero
            estado_copy[i] = -1                     # El oponente perfecto juega como -1
            score = minimax(estado_copy, False)     # Llama a minimax para evaluar el movimiento
            if score > best_score:                  # Si la puntuación obtenida es mejor que la mejor encontrada hasta ahora
                best_score = score                  # Actualiza la mejor puntuación
                best_move = i                       # Actualiza el índice de la mejor casilla encontrada
    return best_move


def evaluar_contra_perfecto(episodes=1000, q_table_path='qtable.pkl'):
    """Evalúa el agente Q-Learning contra el oponente Minimax.

    El agente siempre empieza (player1, X) y usa explotación pura.
    El oponente Minimax responde siempre con el movimiento óptimo.

    Argumentos:
        episodes (int): Número de partidas. Por defecto 1000.
        q_table_path (str): Ruta al archivo pkl. Por defecto 'qtable.pkl'.
    """
    env = TicTacToeEnvironment()
    agent = QLearningAgent(env)
    agent.load(q_table_path)

    victorias, empates, derrotas = 0, 0, 0
    print(f"Evaluando contra oponente perfecto (Minimax) durante {episodes} episodios...")

    for _ in range(episodes):
        obs, _ = env.reset()
        state = tuple(obs)
        done = False
        env.current_player = 1  # El agente empieza

        while not done:
            available = [i for i in range(9) if state[i] == 0]

            if env.current_player == 1:
                # Turno del agente: explotación pura (epsilon=0.0)
                action = agent.choose_action(state, available, epsilon=0.0)
            else:
                # Turno del oponente perfecto: movimiento Minimax
                action = mejor_movimiento_perfecto(state)

            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            state = tuple(obs)

        winner = env.get_winner()
        if winner == 'X':
            victorias += 1
        elif winner == '0':
            derrotas += 1
        else:
            empates += 1

    print("\n--- RESULTADOS CONTRA OPONENTE PERFECTO ---")
    print(f"Victorias del Agente: {victorias} ({(victorias / episodes) * 100:.1f}%)")
    print(f"Empates:              {empates} ({(empates / episodes) * 100:.1f}%)")
    print(f"Derrotas del Agente:  {derrotas} ({(derrotas / episodes) * 100:.1f}%)")


if __name__ == '__main__':
    evaluar_contra_perfecto(1000)
