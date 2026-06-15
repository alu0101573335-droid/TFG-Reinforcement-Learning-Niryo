"""
Entrenamiento del agente DQN con máscaras de acción (Old Stack de Ray RLlib).

Define TorchMaskedActions (red neuronal personalizada que aplica la máscara
antes de devolver los Q-values) y MaskedEpsilonGreedy (exploración que evita
seleccionar acciones ilegales durante la fase aleatoria).

Arquitectura de la red: 9 → 128 → ReLU → 128 → ReLU → 9 (Q-values por casilla).
La máscara se aplica sumando -1e9 a las casillas ocupadas antes de devolver logits, de modo que el argmax nunca elige una posición ilegal.

Hiperparámetros principales:
    lr=1e-3, gamma=0.99, double_q=True, replay_capacity=50000,
    train_batch_size=512, target_update_freq=500, 900 iteraciones.


Universidad de La Laguna 
Escuela Superior de Ingeniería y Tecnología (ULL-ESIT)
Trabajo Fin de Grado
Autora: Gabriela Del Valle Perdomo Velázquez

"""

import os

import torch
import torch.nn as nn
import ray
import numpy as np
import matplotlib.pyplot as plt
from ray.tune.registry import register_env
from ray.rllib.algorithms.dqn import DQNConfig
from ray.rllib.algorithms.dqn.dqn_torch_model import DQNTorchModel
from ray.rllib.models import ModelCatalog
from ray.rllib.utils.exploration.epsilon_greedy import EpsilonGreedy

from environment import TicTacToe


class TorchMaskedActions(DQNTorchModel, nn.Module):
    """Red DQN con enmascaramiento de acciones ilegales.

    Se extiende DQNTorchModel del stack antiguo de RLlib para incorporar la máscara
    de acciones directamente en el forward pass. Las casillas ocupadas reciben
    un valor de -1e9, garantizando que el argmax nunca las seleccione.

    Atributos:
        q_net (nn.Sequential): Red fully-connected que genera los Q-values brutos.
    """

    def __init__(self, obs_space, action_space, num_outputs, model_config, name, **kw):
        """Inicializa la red Q con dos capas ocultas de 128 neuronas."""
        DQNTorchModel.__init__(self, obs_space, action_space, num_outputs, model_config, name, **kw)
        nn.Module.__init__(self)

        # Red Q: entrada=9 (tablero), dos capas ocultas de 128, salida=9 (casillas)
        self.q_net = nn.Sequential(
            nn.Linear(9, 128), # Capa de entrada: 9 casillas del tablero
            nn.ReLU(), # Capa oculta 1: 128 neuronas
            nn.Linear(128, 128), # Capa oculta 2: 128 neuronas
            nn.ReLU(), # Capa de salida: 9 Q-values, uno por casilla
            nn.Linear(128, action_space.n), 
        )
        # Módulos de ventaja requeridos por la API de DQNTorchModel (no usados)
        self.advantage_module = nn.Identity() # 
        self.value_module = nn.Identity()
        self._last_batch_size = 1

    def forward(self, input_dict, state, seq_lens):
        """Aplica la máscara de acciones a los Q-values antes de devolverlos.

        Argumentos:
            input_dict (dict): Contiene "obs" con claves "observation" y "action_mask".
            state: Estado recurrente (no usado, red feed-forward).
            seq_lens: Longitudes de secuencia (no usado).

        Returna:
            tuple: (logits_enmascarados, state)
        """
        action_mask = input_dict["obs"]["action_mask"]
        obs = input_dict["obs"]["observation"]
        self._last_batch_size = obs.shape[0] # Ultima dimensión del batch para value_function()

        action_logits = self.q_net(obs)
        # Penalizar con -1e9 las casillas ocupadas (mask=0) por lo que nunca serán elegidas
        inf_mask = (1.0 - action_mask) * -1e9
        return action_logits + inf_mask, state

    def value_function(self):
        """Devuelve ceros como valor de estado (DQN no usa función de valor separada).

        Returna:
            Tensor: Tensor de ceros con shape (batch_size,).
        """
        return torch.zeros(self._last_batch_size, device=next(self.parameters()).device)


class MaskedEpsilonGreedy(EpsilonGreedy):
    """Exploración epsilon-greedy que evita acciones ilegales en la fase aleatoria.

    Hereda de EpsilonGreedy y sobreescribe el método torch para que, cuando
    el agente explora, solo muestree entre casillas libres (mask > -1e8).
    """

    def _get_torch_exploration_action(self, action_distribution, explore, timestep):
        """Sustituye la acción aleatoria ilegal por una acción aleatoria válida.

        Argumentos:
            action_distribution: Distribución de acciones de la política.
            explore (bool): True si estamos en modo exploración.
            timestep (int): Paso actual de entrenamiento.

        Returna:
            tuple: (accion_corregida, log_prob)
        """
        action, logp = super()._get_torch_exploration_action(action_distribution, explore, timestep) # Se obtiene la acción original y su log-probabilidad

        if not explore: # Si no estamos explorando, devolvemos la acción original sin cambios
            return action, logp

        q_values = action_distribution.inputs # Obtener los Q-values brutos (logits) de la política
        # Considerar válidas solo las casillas cuyo Q-value no fue enmascarado (-1e9)
        valid_mask = q_values > -1e8
        uniform_logits = torch.where(valid_mask, torch.zeros_like(q_values), torch.full_like(q_values, -float('inf')),)

        # Muestrear uniformemente entre las acciones válidas
        valid_random_actions = torch.distributions.Categorical(logits=uniform_logits).sample()

        # Reemplazar solo las acciones ilegales por una acción válida aleatoria
        action_is_invalid = ~valid_mask.gather(1, action.view(-1, 1)).squeeze(1)
        action_corrected = torch.where(action_is_invalid, valid_random_actions, action.view(-1))
        return action_corrected.view_as(action), logp


def play_match(algo, num_matches=1):
    """Ejecuta partidas de supervisión para mostrar los Q-values en tiempo real.

    Imprime el tablero en cada turno junto con los Q-values de la política
    para facilitar la inspección visual del comportamiento aprendido.

    Argumentos:
        algo: Algoritmo RLlib con la política entrenada.
        num_matches (int): Número de partidas a supervisar.
    """
    print("\n" + "-" * 40)
    print(" SUPERVISIÓN (Evaluando política)")
    print("-" * 40)

    env = TicTacToe()
    symbols = {1.0: "X", -1.0: "O", 0.0: "."}

    def print_board(board):
        print(f" {symbols[board[0]]} | {symbols[board[1]]} | {symbols[board[2]]} ")
        print("---+---+---")
        print(f" {symbols[board[3]]} | {symbols[board[4]]} | {symbols[board[5]]} ")
        print("---+---+---")
        print(f" {symbols[board[6]]} | {symbols[board[7]]} | {symbols[board[8]]} \n")

    def formatear_q(val):
        return f"{val:6.2f}" if val > -1e5 else "  -INF"

    for match in range(1, num_matches + 1):
        obs_dict, _ = env.reset()
        terminado = False
        cumulative_rewards = {"player1": 0.0, "player2": 0.0}
        print("Tablero Inicial:")
        print_board(env.board)

        while not terminado:
            current_agent = list(obs_dict.keys())[0]
            obs = obs_dict[current_agent]

            # Acción de la política sin exploración (greedy pura)
            action = algo.compute_single_action(observation=obs, policy_id="shared_policy", explore=False)

            # Obtener Q-values para mostrarlos en el tablero
            policy = algo.get_policy("shared_policy")
            device = next(policy.model.parameters()).device
            obs_tensor = torch.tensor([obs["observation"]], dtype=torch.float32).to(device)
            mask_tensor = torch.tensor([obs["action_mask"]], dtype=torch.float32).to(device)
            input_dict = {"obs": {"observation": obs_tensor, "action_mask": mask_tensor}}

            with torch.no_grad():
                logits, _ = policy.model(input_dict, None, None)
            q_values = logits.cpu().numpy()[0]

            print(f"--- {current_agent} ESTÁ PENSANDO ---")
            print(f" {formatear_q(q_values[0])} | {formatear_q(q_values[1])} | {formatear_q(q_values[2])}")
            print(f" {formatear_q(q_values[3])} | {formatear_q(q_values[4])} | {formatear_q(q_values[5])}")
            print(f" {formatear_q(q_values[6])} | {formatear_q(q_values[7])} | {formatear_q(q_values[8])}")
            print(f"> {current_agent} elige la casilla {action}\n")

            if env.board[action] != 0:
                break  # Por seguridad: no debería ocurrir con la máscara activa

            obs_dict, rewards, terminateds, truncateds, infos = env.step({current_agent: action})
            print_board(env.board)

            for agent, reward in rewards.items(): # Actualizar recompensas acumuladas
                cumulative_rewards[agent] += reward
            if terminateds["__all__"]:
                terminado = True


def main():
    """Configura Ray, construye el algoritmo y entrena 900 iteraciones."""
    os.environ["RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO"] = "0" # Desactivar aceleración en entornos con GPU
    ray.init(ignore_reinit_error=True)

    register_env("tictactoe_v2", lambda cfg: TicTacToe(cfg)) 
    ModelCatalog.register_custom_model("pa_model", TorchMaskedActions)

    # Extraer espacios del entorno para la política compartida
    dummy_env = TicTacToe() 
    obs_space = dummy_env.observation_spaces["player1"]
    act_space = dummy_env.action_spaces["player1"]

    config = (
        DQNConfig()
        .environment(env="tictactoe_v2", disable_env_checking=True)
        .framework("torch")
        .training(
            train_batch_size=512,              # Muestras del replay buffer por actualización
            dueling=False,                     # Sin arquitectura dueling 
            hiddens=[],                        # Capas ocultas gestionadas por TorchMaskedActions
            double_q=True,                     # Double DQN: reduce sobreestimación de Q-values
            lr=1e-3,
            gamma=0.99,
            target_network_update_freq=500,    # Pasos entre sincronizaciones de la red objetivo
            replay_buffer_config={
                "type": "MultiAgentPrioritizedReplayBuffer",
                "capacity": 50000,             # Máximo de transiciones almacenadas
            },
            model={"custom_model": "pa_model"},
        )
        .rollouts(num_rollout_workers=0, rollout_fragment_length=200,)   # Entrenamiento en el proceso principal (sin workers adicionales)

        .exploration(
            exploration_config={
                "type": MaskedEpsilonGreedy,
                "initial_epsilon": 1.0,        # Exploración total al inicio
                "final_epsilon": 0.05,          # Mínimo de exploración residual
                "epsilon_timesteps": 50000,     # Pasos hasta alcanzar el mínimo
            }
        )
        .multi_agent( # Política compartida para ambos jugadores
            policies={"shared_policy": (None, obs_space, act_space, {})},
            policy_mapping_fn=lambda agent_id, *args, **kwargs: "shared_policy", 
        )
        .resources(num_gpus=0)
    )

    algo = config.build() # Construir el algoritmo DQN con la configuración especificada
    checkpoint_base_path = "checkpoints"

    # Historial para la gráfica de curva de aprendizaje
    iterations = []
    mean_rewards = []

    for i in range(1, 901):
        result = algo.train() 
        reward = result.get('episode_reward_mean')

        iterations.append(i)
        # RLlib puede devolver NaN si aún no ha terminado ningún episodio completo
        if reward is None or np.isnan(reward): # Si no hay recompensa media disponible, repetir la última o usar 0 si es la primera iteración
            mean_rewards.append(mean_rewards[-1] if mean_rewards else 0)
        else:
            mean_rewards.append(reward)

        if i % 10 == 0:
            print(f"Iteración {i:03d} | Recompensa Media: {reward}")

        # Guardar checkpoint cada 20 iteraciones
        if i % 20 == 0:
            algo.save(checkpoint_base_path)

        # Supervisión visual cada 100 iteraciones para ver el comportamiento aprendido
        if i % 100 == 0:
            play_match(algo, num_matches=1)

    algo.stop()
    ray.shutdown()

    # --- Curva de aprendizaje final ---
    print("\nGenerando gráfica de aprendizaje...")
    plt.figure(figsize=(10, 6))
    plt.plot(iterations, mean_rewards, label='Recompensa media por episodio', color='b')
    plt.title('Curva de Aprendizaje - Tic Tac Toe DQN')
    plt.xlabel('Iteraciones de entrenamiento')
    plt.ylabel('Recompensa media')
    plt.grid(True)
    plt.legend()

    plot_filename = "curva_aprendizaje.png"
    plt.savefig(plot_filename)
    plt.close()
    print(f"Gráfica guardada como: {plot_filename}")


if __name__ == "__main__":
    main()
