"""
Evaluación del agente Q-Learning contra un oponente heurístico (1000 partidas).

El oponente heurístico aplica tres reglas en orden de prioridad:
    1. Ganar si puede en este turno.
    2. Bloquear al agente si tiene dos en línea.
    3. Tomar el centro si está libre.
    4. Movimiento aleatorio en otro caso.

Sirve para medir si el agente ha aprendido a superar a un rival con conocimiento de estrategias.


Universidad de La Laguna 
Escuela Superior de Ingeniería y Tecnología (ULL-ESIT)
Trabajo Fin de Grado
Autora: Gabriela Del Valle Perdomo Velázquez

"""

import random

from environment import TicTacToeEnvironment
from train import QLearningAgent


def oponente_heuristico(estado):
    """Creación del oponente heurístico.

    Se selecciona la mejor acción para el oponente usando las reglas.

    Aplica las reglas de victoria, bloqueo, centro y azar en orden de prioridad.
    El oponente es el jugador O (-1) y el agente es X (1).

    Argumentos:
        estado (tuple): Estado actual del tablero como tupla de 9 enteros.

    Retorna:
        int: Índice de la casilla (0-8) elegida por el oponente.
    """
    lineas_ganadoras = [
        (0, 1, 2), (3, 4, 5), (6, 7, 8),  # filas
        (0, 3, 6), (1, 4, 7), (2, 5, 8),  # columnas
        (0, 4, 8), (2, 4, 6),              # diagonales
    ]

    casillas_vacias = [i for i in range(9) if estado[i] == 0]

    # 1. Ganar si hay dos fichas propias (-1) y un hueco en alguna línea
    for linea in lineas_ganadoras:
        valores = [estado[linea[0]], estado[linea[1]], estado[linea[2]]]
        if valores.count(-1) == 2 and valores.count(0) == 1:
            return linea[valores.index(0)]

    # 2. Bloquear al agente si tiene dos fichas (1) y un hueco en alguna línea
    for linea in lineas_ganadoras:
        valores = [estado[linea[0]], estado[linea[1]], estado[linea[2]]]
        if valores.count(1) == 2 and valores.count(0) == 1:
            return linea[valores.index(0)]

    # 3. Centro si está libre (posición estratégicamente más fuerte)
    if 4 in casillas_vacias:
        return 4

    # 4. Movimiento aleatorio entre las casillas disponibles
    return random.choice(casillas_vacias)


def evaluar_contra_heuristico(episodes=1000, q_table_path='qtable.pkl'):
    """Evalúa el agente Q-Learning contra el oponente heurístico.

    El agente siempre empieza como X (player1).

    Argumentos:
        episodes (int): Número de partidas. Por defecto 1000.
        q_table_path (str): Ruta al archivo pkl. Por defecto 'qtable.pkl'.
    """
    env = TicTacToeEnvironment()
    agent = QLearningAgent(env)

    try:
        agent.load(q_table_path)
    except FileNotFoundError:
        print("Error: No se encontró qtable.pkl.")
        return

    victorias, empates, derrotas = 0, 0, 0
    print(f"Evaluando contra oponente heurístico durante {episodes} episodios.")

    for _ in range(episodes):
        obs, _ = env.reset()
        state = tuple(obs)
        done = False
        env.current_player = 1  # El agente empieza

        while not done:
            available = [i for i in range(9) if state[i] == 0] # Casillas disponibles

            if env.current_player == 1:
                # Turno del agente: explotación pura
                action = agent.choose_action(state, available, epsilon=0.0)
            else:
                # Turno del oponente heurístico
                action = oponente_heuristico(state)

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

    print("\n--- RESULTADOS CONTRA OPONENTE HEURÍSTICO ---")
    print(f"Victorias del agente: {victorias} ({(victorias / episodes) * 100:.1f}%)")
    print(f"Empates:              {empates} ({(empates / episodes) * 100:.1f}%)")
    print(f"Derrotas del agente:  {derrotas} ({(derrotas / episodes) * 100:.1f}%)")


if __name__ == '__main__':
    evaluar_contra_heuristico(1000)
