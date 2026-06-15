"""
Entrenamiento del agente PPO (Old Stack de Ray RLlib) para Tres en Raya.

Usa política compartida (shared_policy) y MultiAgentEnv para entrenar un único
modelo PPO que juega como cualquiera de los dos jugadores.
Se desactiva la nueva API (rl_module_and_learner) para compatibilidad con el stack antiguo de RLlib.

Hiperparámetros principales:
    lr=0.0005, train_batch_size_per_learner=2000, num_sgd_iter=10, 90 iteraciones.
Guarda checkpoints cada 30 iteraciones y exporta la curva de aprendizaje a PNG.


Universidad de La Laguna 
Escuela Superior de Ingeniería y Tecnología (ULL-ESIT)
Trabajo Fin de Grado
Autora: Gabriela Del Valle Perdomo Velázquez

"""

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from ray.rllib.algorithms.ppo import PPOConfig
from ray.tune.registry import register_env

from environment import TicTacToe


def env_creator(config):
    """Creador de entornos requerida por Ray para registrar el env.

    Argumentos:
        config (dict): Configuración pasada por RLlib (puede estar vacía).

    Retorna:
        TicTacToe: Nueva instancia del entorno multi-agente.
    """
    return TicTacToe(config)


# Registrar el entorno bajo el nombre "tictactoe" para que RLlib lo localice
register_env("tictactoe", env_creator)

# Definir explícitamente los espacios para la política compartida, ya que RLlib Old Stack necesita conocerlos en la configuración multi-agente
obs_space = gym.spaces.Box(low=-1, high=1, shape=(9,), dtype=np.float32)
act_space = gym.spaces.Discrete(9)

config = (
    PPOConfig()
    .environment("tictactoe")
    .env_runners(num_env_runners=2)   # 2 workers recogen experiencias en paralelo
    .learners(num_learners=0)          # El proceso principal realiza la actualización
    .resources(num_gpus=0)

    # Desactivar la nueva API RLModule/Learner para usar el stack antiguo
    .api_stack(
        enable_rl_module_and_learner=False,
        enable_env_runner_and_connector_v2=False,
    )

    .multi_agent(
        policies={
            # Una sola política compartida por ambos jugadores
            "shared_policy": (None, obs_space, act_space, {})
        },
        # Mapear ambos agentes a la misma política compartida
        policy_mapping_fn=lambda agent_id, *args, **kwargs: "shared_policy"
    )
    .training(
        lr=0.0005,                          # Tasa de aprendizaje 
        train_batch_size_per_learner=2000,  # Pasos por iteración de actualización
        num_sgd_iter=10,                    # Pasadas SGD sobre cada lote
    )
)

algo = config.build()

print("Empezando entrenamiento.")

# Historial para la gráfica de curva de aprendizaje
historial_iteraciones = []
historial_recompensas = []

for i in range(90):
    result = algo.train()

    # RLlib puede devolver la recompensa en rutas distintas según la versión
    reward = result.get('episode_reward_mean', "N/A")
    if reward == "N/A" and "env_runners" in result:
        reward = result["env_runners"].get("episode_reward_mean", "N/A")

    print(f"Iteración {i + 1} | Recompensa media: {reward}")

    # Solo acumular si el dato es numérico (los primeros episodios pueden ser "N/A")
    if isinstance(reward, (int, float)):
        historial_iteraciones.append(i + 1)
        historial_recompensas.append(reward)

    # Guardar checkpoint cada 30 iteraciones (en 30, 60 y 90)
    if (i + 1) % 30 == 0:
        checkpoint = algo.save(checkpoint_dir=f"checkpoint_tictactoe_{i + 1}")
        print(f"Checkpoint guardado en iteración {i + 1}")

print("Entrenamiento terminado.")
algo.stop()

# --- Generación y guardado de la curva de aprendizaje ---
plt.figure(figsize=(10, 6))
plt.plot(
    historial_iteraciones,
    historial_recompensas,
    marker='o',
    linestyle='-',
    color='b',
)
plt.title('Curva de Aprendizaje - Agente PPO en TicTacToe')
plt.xlabel('Iteración de Entrenamiento')
plt.ylabel('Recompensa media por episodio')
plt.grid(True)
plt.tight_layout()
plt.savefig('curva_aprendizaje.png')
print("Gráfico guardado como curva_aprendizaje.png")
