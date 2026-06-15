"""
Evaluación del agente DQN contra un oponente heurístico (1000 partidas).

El oponente heurístico prioriza:
    1. Ganar si puede.
    2. Bloquear al agente si tiene dos en línea.
    3. Tomar el centro.
    4. Movimiento aleatorio.

El rol del agente se sortea al azar en cada partida.
La victoria se detecta por recompensa >5 (DQN: +30 victoria, -10 derrota).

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


def get_heuristic_action(board, opp_player_name):
    """Selecciona la mejor acción para el oponente heurístico.

    Aplica reglas de victoria, bloqueo, centro y azar en ese orden de prioridad.

    Argumentos:
        board (list): Estado actual del tablero (9 enteros).
        opp_player_name (str): 'player1' o 'player2' (rol del oponente).

    Retorna:
        int: Índice de la casilla (0-8) elegida.
    """
    opp_mark = 1 if opp_player_name == "player1" else -1 # El oponente heurístico tiene el signo opuesto al del agente DQN
    agent_mark = -opp_mark # El agente DQN tiene el signo opuesto al del oponente heurístico
    lines = [(0,1,2), (3,4,5), (6,7,8), (0,3,6), (1,4,7), (2,5,8), (0,4,8), (2,4,6)]
    available = [i for i in range(9) if board[i] == 0] # Casillas libres del tablero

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

    # 4. Aleatorio
    return random.choice(available)


def main():
    """Carga el agente DQN y ejecuta 1000 partidas contra el oponente heurístico."""


    ray.init(ignore_reinit_error=True, log_to_driver=False)
    register_env("tictactoe_v2", env_creator)
    ModelCatalog.register_custom_model("pa_model", TorchMaskedActions) # Registrar el modelo personalizado para manejar máscaras de acción

    checkpoint_path = os.path.abspath("checkpoints")

    try:
        algo = Algorithm.from_checkpoint(checkpoint_path) # Cargar el agente DQN desde el checkpoint especificado
    except Exception as e:
        print("Error al cargar:", e)
        return

    env = TicTacToe()
    episodes = 1000

    # Inicializar contadores de resultados
    agent_wins=0
    draws=0
    agent_losses=0

    print(f"EVALUACIÓN DQN VS HEURÍSTICO ({episodes} Partidas) ")

    for ep in range(episodes):
        obs_dict, _ = env.reset()

        # Sortear roles para evaluar en ambas posiciones
        agent_player = "player1" if random.choice([True, False]) else "player2"
        opp_player = "player2" if agent_player == "player1" else "player1"

        while True:
            current_agent = list(obs_dict.keys())[0] # Obtener el jugador actual (DQN o heurístico)

            if current_agent == opp_player:
                # Turno del oponente heurístico
                action = get_heuristic_action(env.board, opp_player) # Obtener la acción heurística basada en el estado actual del tablero
            else:
                # Turno del agente DQN
                obs_ia = obs_dict[current_agent]
                action = algo.compute_single_action(observation=obs_ia, policy_id="shared_policy", explore=False) # Obtenemos la acción del agente DQN 

            obs_dict, rewards, terminateds, truncateds, _ = env.step({current_agent: action}) # Ejecutar la acción en el entorno y obtener la transición

            if terminateds.get("__all__", False) or truncateds.get("__all__", False):
                if rewards.get(agent_player, 0) > 5:
                    agent_wins += 1
                elif rewards.get(opp_player, 0) > 5:
                    agent_losses += 1
                else:
                    draws += 1
                break

    print("\n-RESULTADOS FINALES DQN VS HEURÍSTICO-")
    print(f"Victorias del DQN: {agent_wins} ({(agent_wins / episodes) * 100:.1f}%)")
    print(f"Empates:           {draws} ({(draws / episodes) * 100:.1f}%)")
    print(f"Derrotas del DQN:  {agent_losses} ({(agent_losses / episodes) * 100:.1f}%)")
    ray.shutdown()


if __name__ == "__main__":
    main()
