"""
Partida interactiva con visualización de la tabla Q del agente.

Igual que play.py, pero antes de cada movimiento del agente imprime
los valores Q de todas las casillas en formato de cuadrícula 3x3,
permitiendo entender por qué el agente elige cada movimiento.
"""

import os

from environment import TicTacToeEnvironment
from train import QLearningAgent


def play_human(agent):
    """Bucle de partida humano vs agente Q-Learning con visualización de Q-values.

    Antes de cada turno del agente muestra una cuadrícula con los valores Q
    estimados para cada casilla libre (las ocupadas muestran '---').
    El agente siempre juega con epsilon=0.0 (explotación pura).

    Args:
        agent (QLearningAgent): Agente con la tabla Q cargada.
    """
    env = agent.env
    print("--- TRES EN RAYA VS IA ---")
    choice = input("¿Quieres jugar como X (empiezas) o O (segundo)? ").strip().upper()

    human_mark = 'X' if choice == 'X' else 'O'
    agent_mark = 'O' if choice == 'X' else 'X'

    obs, _ = env.reset()
    # X siempre empieza (jugador 1 = +1 en el tablero interno)
    env.current_player = 1
    state = tuple(obs)
    done = False

    while not done:
        env.render()

        # 1 es X, -1 es O en el tablero base
        is_agent_turn = (env.current_player == (1 if agent_mark == 'X' else -1))
        available = [i for i in range(9) if obs[i] == 0]

        if is_agent_turn:
            print("\nTurno del ordenador...")
            # Si el agente es O, invertir el estado para que sus fichas sean +1
            agent_state = state if agent_mark == 'X' else tuple(-x for x in state)

            # Mostrar los valores Q de este estado como cuadrícula
            print("Razonamiento del agente (Valores Q para este tablero):")
            if agent_state in agent.q:
                q_values = agent.q[agent_state]
                v = []
                for i in range(9):
                    if i in q_values:
                        v.append(f"{q_values[i]:>6.3f}")  # Valor numérico alineado
                    else:
                        v.append("  ---  ")  # Casilla ocupada: sin valor Q
                print(f"[{v[0]}] [{v[1]}] [{v[2]}]")
                print(f"[{v[3]}] [{v[4]}] [{v[5]}]")
                print(f"[{v[6]}] [{v[7]}] [{v[8]}]")
            else:
                print("El agente no ha visto este estado durante el entrenamiento.")
            print("-" * 50)

            # Explotación pura: elegir la casilla con mayor Q-value
            action = agent.choose_action(agent_state, available, epsilon=0.0)
            print(f"El ordenador decide jugar en la posición: {action}")
            obs, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            state = tuple(obs)
        else:
            print("\nTus movimientos disponibles:", available)
            while True:
                try:
                    pos = int(input("Elige tu posición (0-8): "))
                    if pos in available:
                        obs, _, terminated, truncated, _ = env.step(pos)
                        done = terminated or truncated
                        state = tuple(obs)
                        break
                    else:
                        print("Movimiento inválido o casilla ocupada.")
                except ValueError:
                    print("Por favor, introduce un número válido.")

    env.render()
    winner = env.get_winner()
    if winner == 'Draw':
        print("¡Es un empate!")
    elif winner == human_mark:
        print("¡Enhorabuena, has ganado!")
    else:
        print("¡Ha ganado el agente!")


if __name__ == '__main__':
    q_table_file = 'qtable.pkl'
    env = TicTacToeEnvironment()
    agent = QLearningAgent(env)

    if os.path.exists(q_table_file):
        agent.load(q_table_file)
        print("Modelo cargado correctamente.")
        play_human(agent)
    else:
        print(
            f"No se encontró '{q_table_file}'. "
            "Por favor, ejecuta 'python train.py' primero para entrenar al agente."
        )
