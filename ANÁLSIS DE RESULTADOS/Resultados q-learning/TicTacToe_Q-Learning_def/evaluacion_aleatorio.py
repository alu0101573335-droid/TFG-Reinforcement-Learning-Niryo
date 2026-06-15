"""
Evaluación del agente Q-Learning contra un oponente aleatorio (1000 partidas).

El agente siempre empieza como player1 (X) y usa explotación pura (epsilon=0.0).
El oponente elige sus movimientos de forma completamente aleatoria.
Muestra el porcentaje de victorias, empates y derrotas al final.


Universidad de La Laguna 
Escuela Superior de Ingeniería y Tecnología (ULL-ESIT)
Trabajo Fin de Grado
Autora: Gabriela Del Valle Perdomo Velázquez


"""

import random

from environment import TicTacToeEnvironment
from train import QLearningAgent


def evaluar_agente_qlearning(episodes=1000, q_table_path='qtable.pkl'):
    """Evalúa el agente Q-Learning contra un oponente aleatorio.

    El agente juega como player1 (X) en todas las partidas y utiliza explotación pura (epsilon=0.0) para probar el nivel aprendido.
    El oponente player2 (O) elige sus movimientos al azar.

    Argumentos:
        episodes (int): Número de partidas a simular. Por defecto 1000.
        q_table_path (str): Ruta al archivo pkl con la tabla Q. Por defecto "qtable.pkl".
    """
    env = TicTacToeEnvironment() # Inicializa el entorno del juego 
    agent = QLearningAgent(env) # Inicializa el agente Q-Learning con el entorno

    try:
        agent.load(q_table_path)
        print(f"Modelo cargado desde {q_table_path} con {len(agent.q)} estados.")
    except FileNotFoundError:
        print("Error: No se encontró el archivo qtable.pkl.")
        return

    victorias=0
    derrotas=0
    empates=0

    print(f"Iniciando evaluación de {episodes} partidas (epsilon=0.0, oponente aleatorio)")

    for _ in range(episodes):
        obs, _ = env.reset()
        state = tuple(obs)
        done = False

        # El agente (player 1) siempre empieza para esta evaluación
        env.current_player = 1

        while not done:
            available = [i for i in range(9) if state[i] == 0]

            if env.current_player == 1:
                # Turno del agente: explotación pura sin exploración
                action = agent.choose_action(state, available, epsilon=0.0)
                obs, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                state = tuple(obs)
            else:
                # Turno del oponente: movimiento completamente aleatorio
                action = random.choice(available)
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

    print("\n--- RESULTADOS CONTRA OPONENTE ALEATORIO ---")
    print(f"Victorias del agente: {victorias} ({(victorias / episodes) * 100:.1f}%)")
    print(f"Empates:              {empates} ({(empates / episodes) * 100:.1f}%)")
    print(f"Derrotas del agente:  {derrotas} ({(derrotas / episodes) * 100:.1f}%)")


if __name__ == '__main__':
    evaluar_agente_qlearning(1000)
