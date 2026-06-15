"""
Evaluación del agente PPO contra un oponente aleatorio (1000 partidas).

El rol del agente (player1/player2) se sortea al azar en cada partida para
medir el rendimiento desde ambas posiciones. El oponente elige sus movimientos
aleatoriamente entre las casillas libres.

Usa compute_single_action con explore=False (explotación pura).
La victoria se detecta por recompensa >0 al final de la partida.


Universidad de La Laguna 
Escuela Superior de Ingeniería y Tecnología (ULL-ESIT)
Trabajo Fin de Grado
Autora: Gabriela Del Valle Perdomo Velázquez


"""

import random
import warnings
import os

import numpy as np
from ray.rllib.algorithms.algorithm import Algorithm
from ray.tune.registry import register_env

from environment import TicTacToe

# Suprimir advertencias de deprecación de RLlib para limpiar la terminal
warnings.filterwarnings("ignore", category=DeprecationWarning)


def env_creator(config):
    """Creación de entorno para el registro de Ray Tune."""
    return TicTacToe(config)


register_env("tictactoe", env_creator)

# Ruta al checkpoint de la última iteración de entrenamiento
checkpoint_path = "checkpoint_tictactoe_90"

print(f"Cargando agente PPO desde: {checkpoint_path}...")
try:
    algo = Algorithm.from_checkpoint(os.path.abspath(checkpoint_path))
    print("Agente cargado con éxito.\n")
except Exception as e:
    print(f"Error al cargar. Asegúrate de que la carpeta '{checkpoint_path}' existe.")
    exit()

env = TicTacToe()
episodes = 1000 # Número de partidas a simular

# Inicializar contadores de resultados 
agent_wins = 0
draws = 0
agent_losses = 0

print(f"--- EVALUACIÓN PPO VS ALEATORIO ({episodes} partidas) ---")
print("Simulando, por favor espera.")

for ep in range(episodes):
    obs, _ = env.reset()

    # Asignar roles aleatoriamente para evaluar en ambas posiciones
    agent_player = "player1" if random.choice([True, False]) else "player2"
    opp_player = "player2" if agent_player == "player1" else "player1"

    while True:
        # RLlib indica de quién es el turno mediante las claves del diccionario obs
        current_agent = list(obs.keys())[0]

        if current_agent == opp_player:
            # Turno del oponente: movimiento completamente aleatorio
            available = [i for i in range(9) if env.board[i] == 0]
            action = random.choice(available)
        else:
            # Turno del agente PPO: pasa la observación tal cual preparó el entorno
            agent_obs = obs[current_agent]
            action = algo.compute_single_action(agent_obs, policy_id="shared_policy", explore=False,)

        # Ejecutar la acción y obtener la transición
        action_dict = {current_agent: action}
        next_obs, rewards, terminated, truncated, _ = env.step(action_dict)

        if terminated.get("__all__", False) or truncated.get("__all__", False):
            # Detectar ganador por recompensa (PPO: >0 indica victoria)
            if rewards.get(agent_player, 0) > 0:
                agent_wins += 1
            elif rewards.get(opp_player, 0) > 0:
                agent_losses += 1
            else:
                draws += 1
            break

        obs = next_obs

print("\n--- RESULTADOS FINALES ---")
print(f"Victorias del PPO: {agent_wins} ({(agent_wins / episodes) * 100:.1f}%)")
print(f"Empates:           {draws} ({(draws / episodes) * 100:.1f}%)")
print(f"Derrotas del PPO:  {agent_losses} ({(agent_losses / episodes) * 100:.1f}%)")
