"""
Partida interactiva con selección de rol para el agente DQN.

Aquí el humano puede elegir ser player1 o player2.
El agente obtiene la observación de su propio rol mediante env._get_obs(agent_player),
garantizando que la perspectiva relativa sea correcta independientemente del rol.


Universidad de La Laguna 
Escuela Superior de Ingeniería y Tecnología (ULL-ESIT)
Trabajo Fin de Grado
Autora: Gabriela Del Valle Perdomo Velázquez

"""

import os

import torch
import ray
from ray.rllib.algorithms.algorithm import Algorithm
from ray.tune.registry import register_env
from ray.rllib.models import ModelCatalog

from environment import TicTacToe
from train import TorchMaskedActions


def imprimir_tablero(board):
    """Imprime el tablero 3x3 con símbolos X/O/espacio.

    Argumentos:
        board (list): Lista de 9 enteros (1=X, -1=O, 0=vacío).
    """
    simbolos = {1: "X", -1: "O", 0: " "}
    print()
    for i in range(3):
        fila = [simbolos[board[i * 3 + j]] for j in range(3)]
        print(f"  {fila[0]} | {fila[1]} | {fila[2]} ")
        if i < 2:
            print(" ---+---+---")
    print()


def main():
    """Bucle principal: permite elegir rol y gestiona la partida con Q-values visibles."""

    ray.init(ignore_reinit_error=True, log_to_driver=False)

    # Registrar entorno y modelo para que Algorithm.from_checkpoint() los encuentre
    register_env("tictactoe_v2", lambda cfg: TicTacToe(cfg))
    ModelCatalog.register_custom_model("pa_model", TorchMaskedActions) # Registrar el modelo personalizado

    path = os.path.abspath("checkpoints")
    print(f"\nCargando cerebro del agente desde: {path}")

    try:
        algo = Algorithm.from_checkpoint(path) # Cargar el agente desde el checkpoint
    except Exception as e:
        print(f"\nError al cargar el checkpoint {path}")
        print(f"Detalle del error: {e}")
        ray.shutdown()
        return

    env = TicTacToe()
    env.reset()
    done = False
    recompensas_finales = {}

    # Permitir al usuario elegir su rol
    print("\n¿Quieres ser player1 (X) o player2 (O)?")
    print("1 --> Ser player1 (empiezas tú)")
    print("2 --> Ser player2 (empieza el agente)")
    choice = input("Elige (1 o 2): ")

    human_player = "player1" if choice == "1" else "player2"
    agent_player = "player2" if choice == "1" else "player1"

    print("\n" + "=" * 40)
    print(
        f" HUMANO ({'X' if human_player == 'player1' else 'O'}) "
        f"vs AGENTE ({'X' if agent_player == 'player1' else 'O'})"
    )
    print("=" * 40)

    while not done:
        jugador = env.current_player # Determinar el jugador actual (1 o -1)
        imprimir_tablero(env.board) # Se imprime el tablero antes de cada turno

        if jugador == human_player: # Si es el turno del humano, pedir acción válida
            # Turno humano: pedir casilla válida
            valido = False
            while not valido: # Hasta que el humano elija una casilla válida
                try:
                    accion = int(input(
                        f"Tu turno ({'X' if human_player == 'player1' else 'O'}) [Elegir 0-8]: "
                    ))
                    if 0 <= accion <= 8 and env.board[accion] == 0:
                        valido = True
                    else:
                        print("Casilla ocupada o inválida.")
                except ValueError:
                    print("Introduce un número del 0 al 8.")
        else:
            print(f"\nEL AGENTE ({'X' if agent_player == 'player1' else 'O'}) ESTÁ PENSANDO ")

            # Obtener observación desde la perspectiva del rol del agente
            obs_ia = env._get_obs(agent_player)

            # Extraer Q-values directamente de la red para mostrarlos
            policy = algo.get_policy("shared_policy")

            # Preparar la observación para el modelo (tensor con batch size 1)
            input_dict = {
                "obs": {
                    "observation": torch.from_numpy(obs_ia["observation"]).unsqueeze(0),
                    "action_mask": torch.from_numpy(obs_ia["action_mask"]).unsqueeze(0),
                }
            }

            # Evaluar la red sin gradientes para obtener los Q-values
            with torch.no_grad():
                logits, _ = policy.model(input_dict, None, None)
                q_values = logits[0].numpy() # Extraer los Q-values del tensor resultante

            print("Puntuaciones del agente por casilla (Q-Values):")
            for i in range(3):
                row = q_values[i * 3:(i + 1) * 3]
                print(f"  {row[0]:8.2f} | {row[1]:8.2f} | {row[2]:8.2f}")

            # Acción de explotación usando la observación con perspectiva correcta
            accion = algo.compute_single_action(
                observation=obs_ia, policy_id="shared_policy", explore=False
            )
            print(f"> El agente elige la casilla {accion} (valor más alto)")

        _, rewards, terminateds, _, _ = env.step({jugador: accion})
        done = terminateds.get("__all__", False)
        recompensas_finales = rewards

    imprimir_tablero(env.board)

    if recompensas_finales.get(human_player, 0) > 5:
        print("GANASTE")
    elif recompensas_finales.get(agent_player, 0) > 5:
        print("GANO EL AGENTE")
    else:
        print("EMPATE.")

    ray.shutdown()


if __name__ == "__main__":
    main()
