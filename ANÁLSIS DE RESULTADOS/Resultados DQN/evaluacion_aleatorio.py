"""
Evaluación del agente DQN contra un oponente aleatorio (1000 partidas).

El rol del agente (player1/player2) se sortea al azar en cada partida.
El oponente elige movimientos aleatorios entre casillas libres.
La victoria se detecta por recompensa >5 al final (DQN: +30 victoria, -10 derrota).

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


def main():
    """Carga el agente DQN y ejecuta 1000 partidas contra oponente aleatorio."""

    ray.init(ignore_reinit_error=True, log_to_driver=False)

    register_env("tictactoe_v2", env_creator) # Registrar el entorno TicTacToe para Ray 

    ModelCatalog.register_custom_model("pa_model", TorchMaskedActions) # Registrar el modelo personalizado para manejar máscaras de acción

    checkpoint_path = os.path.abspath("checkpoints")
    print(f"Cargando agente DQN desde: {checkpoint_path}...")
    try:
        algo = Algorithm.from_checkpoint(checkpoint_path) # Cargar el agente DQN desde el checkpoint especificado
        print("Agente cargado con éxito.\n")
    except Exception as e:
        print("Error al cargar:", e)
        return

    env = TicTacToe()
    episodes = 1000 # Número de partidas a evaluar

    # Inicializar contadores de resultados
    agent_wins=0
    draws=0
    agent_losses=0

    print(f" EVALUACIÓN DQN VS ALEATORIO ({episodes} Partidas)")

    for ep in range(episodes):
        obs_dict, _ = env.reset()

        # Asignar roles aleatoriamente para evaluar en ambas posiciones
        agent_player = "player1" if random.choice([True, False]) else "player2"
        opp_player = "player2" if agent_player == "player1" else "player1"

        while True:
            current_agent = list(obs_dict.keys())[0]

            if current_agent == opp_player:
                # Turno del oponente: movimiento aleatorio entre casillas libres
                available = [i for i in range(9) if env.board[i] == 0]
                action = random.choice(available)
            else:
                # Turno del agente DQN: observación incluye "observation" y "action_mask"
                obs_ia = obs_dict[current_agent]
                action = algo.compute_single_action(observation=obs_ia, policy_id="shared_policy", explore=False,) # Obtenemos la acción del agente DQN

            obs_dict, rewards, terminateds, truncateds, _ = env.step({current_agent: action}) # Ejecutar la acción en el entorno y obtener la transición

            if terminateds.get("__all__", False) or truncateds.get("__all__", False):
                # Victoria DQN: recompensa +30; derrota: -10; umbral >5 para distinguirlas
                if rewards.get(agent_player, 0) > 5:
                    agent_wins += 1
                elif rewards.get(opp_player, 0) > 5:
                    agent_losses += 1
                else:
                    draws += 1
                break

    print("\n-RESULTADOS FINALES DQN VS ALEATORIO-")
    print(f"Victorias del DQN: {agent_wins} ({(agent_wins / episodes) * 100:.1f}%)")
    print(f"Empates:           {draws} ({(draws / episodes) * 100:.1f}%)")
    print(f"Derrotas del DQN:  {agent_losses} ({(agent_losses / episodes) * 100:.1f}%)")
    ray.shutdown()


if __name__ == "__main__":
    main()
