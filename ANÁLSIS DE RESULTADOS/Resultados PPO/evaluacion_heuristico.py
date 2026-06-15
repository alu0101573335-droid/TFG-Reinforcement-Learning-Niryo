"""
Evaluación del agente PPO contra un oponente heurístico (1000 partidas).

El oponente heurístico prioriza:
    1. Ganar si puede.
    2. Bloquear al agente si tiene dos en línea.
    3. Tomar el centro.
    4. Movimiento aleatorio.

El rol del agente se sortea en cada partida. Permite comparar el rendimiento
del PPO contra una estrategia con sentido común básico.


Universidad de La Laguna 
Escuela Superior de Ingeniería y Tecnología (ULL-ESIT)
Trabajo Fin de Grado
Autora: Gabriela Del Valle Perdomo Velázquez

"""

import random
import warnings
import os

from ray.rllib.algorithms.algorithm import Algorithm
from ray.tune.registry import register_env

from environment import TicTacToe

warnings.filterwarnings("ignore", category=DeprecationWarning)


def env_creator(config):
    """Creación de entorno para el registro de Ray Tune."""
    return TicTacToe(config)


register_env("tictactoe", env_creator)
checkpoint_path = "checkpoint_tictactoe_90" 
algo = Algorithm.from_checkpoint(os.path.abspath(checkpoint_path)) # Cargar el agente PPO entrenado desde el checkpoint


def get_heuristic_action(board, opp_player_name):
    """Selecciona la mejor acción para el oponente heurístico.

    El oponente heurístico conoce su propio rol (player1=1, player2=-1)
    y aplica las reglas de victoria, bloqueo, centro y azar en ese orden.

    Argumentos:
        board (list): Estado actual del tablero (9 enteros).
        opp_player_name (str): player1 o player2 (rol del oponente).

    Retorna:
        int: Índice de la casilla (0-8) elegida.
    """
    opp_mark = 1 if opp_player_name == "player1" else -1 # Determina la marca del oponente según su rol

    agent_mark = -opp_mark # Determina la marca del agente según el rol del oponente

    lines = [(0,1,2), (3,4,5), (6,7,8), (0,3,6), (1,4,7), (2,5,8), (0,4,8), (2,4,6)]
    available = [i for i in range(9) if board[i] == 0] # Lista de casillas libres

    # 1. Ganar si hay dos propias y un hueco
    for line in lines:
        vals = [board[i] for i in line]
        if vals.count(opp_mark) == 2 and vals.count(0) == 1:
            return line[vals.index(0)]

    # 2. Bloquear al agente si tiene dos y un hueco
    for line in lines:
        vals = [board[i] for i in line]
        if vals.count(agent_mark) == 2 and vals.count(0) == 1:
            return line[vals.index(0)]

    # 3. Centro si está disponible
    if 4 in available:
        return 4

    # 4. Aleatorio entre las casillas libres
    return random.choice(available)


env = TicTacToe()
episodes = 1000 # Número de partidas a evaluar

# Inicialización de contadores de resultados
agent_wins=0
draws=0
agent_losses=0

print("--- EVALUACIÓN PPO VS HEURÍSTICO (1000 Partidas) ---")

for ep in range(episodes):
    obs, _ = env.reset()

    # Asignar roles aleatoriamente
    agent_player = "player1" if random.choice([True, False]) else "player2"
    opp_player = "player2" if agent_player == "player1" else "player1"

    while True:
        current_agent = list(obs.keys())[0] # Determina el jugador actual

        if current_agent == opp_player:
            # Turno del oponente heurístico
            action = get_heuristic_action(env.board, opp_player)
        else:
            # Turno del agente PPO: explotación pura
            action = algo.compute_single_action(obs[current_agent], policy_id="shared_policy", explore=False)

        # Ejecutar acción y obtener resultados
        next_obs, rewards, terminated, truncated, _ = env.step({current_agent: action})

       
        if terminated.get("__all__", False) or truncated.get("__all__", False):
            if rewards.get(agent_player, 0) > 0:
                agent_wins += 1
            elif rewards.get(opp_player, 0) > 0:
                agent_losses += 1
            else:
                draws += 1
            break
        
        # Actualizar el estado de observación para el siguiente turno
        obs = next_obs

print("\n--- RESULTADOS FINALES ---")
print(f"Victorias del PPO: {agent_wins} ({(agent_wins / episodes) * 100:.1f}%)")
print(f"Empates:           {draws} ({(draws / episodes) * 100:.1f}%)")
print(f"Derrotas del PPO:  {agent_losses} ({(agent_losses / episodes) * 100:.1f}%)")
