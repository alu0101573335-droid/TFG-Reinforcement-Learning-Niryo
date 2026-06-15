"""
Entorno multi-agente de Tres en Raya para Ray RLlib (Old Stack).

Implementa la interfaz MultiAgentEnv de RLlib, en la que dos agentes
comparten una única política (shared_policy) y se turnan para colocar fichas en el tablero.

El tablero se codifica como un array de 9 floats:
    +1.0  → ficha de player1
    -1.0  → ficha de player2
     0.0  → casilla vacía

Esquema de recompensas:
    Victoria:          +5.0 / -5.0
    Movimiento ilegal: -5.0
    Empate:             0.0

    
Universidad de La Laguna 
Escuela Superior de Ingeniería y Tecnología (ULL-ESIT)
Trabajo Fin de Grado
Autora: Gabriela Del Valle Perdomo Velázquez

"""

import gymnasium as gym
import numpy as np
from ray.rllib.env.multi_agent_env import MultiAgentEnv


class TicTacToe(MultiAgentEnv):
    """Entorno de Tres en Raya multi-agente para Ray RLlib (Old Stack).

    Dos agentes (player1 y player2) comparten política y se alternan.
    Las observaciones son arrays de 9 floats en el rango [-1, 1].
    """

    def __init__(self, config=None):
        """Inicializa los espacios de observación y acción de ambos jugadores."""
        super().__init__()

        # Ambos roles son posibles, lo que es requerido por la interfaz MultiAgentEnv
        self.agents = self.possible_agents = ["player1", "player2"]

        # Espacio de observación: 9 valores en [-1, 1], uno por casilla
        self.observation_spaces = {
            "player1": gym.spaces.Box(-1.0, 1.0, (9,), np.float32),
            "player2": gym.spaces.Box(-1.0, 1.0, (9,), np.float32),
        }

        # Espacio de acciones: 9 casillas posibles (0-8)
        self.action_spaces = {
            "player1": gym.spaces.Discrete(9),
            "player2": gym.spaces.Discrete(9),
        }

        self.board = None
        self.current_player = None

    def reset(self, *, seed=None, options=None):
        """Reinicia el tablero y sortea el jugador inicial.

        Retorna:
            tupla: ({jugador_activo: observación}, {})
        """
        self.board = [0] * 9
        # El jugador inicial se elige al azar para mayor variedad de entrenamiento
        self.current_player = np.random.choice(["player1", "player2"])

        return {
            self.current_player: np.array(self.board, dtype=np.float32)
        }, {}

    def step(self, action_dict):
        """Ejecuta el movimiento del jugador actual y devuelve la transición.

        Argumentos:
            action_dict (dict): {jugador_actual: índice_casilla (0-8)}.

        Retorna:
            tupla: (observaciones, recompensas, terminados, truncados, info)
        """
        action = action_dict[self.current_player]
        rewards = {self.current_player: 0.0}
        terminateds = {"__all__": False}
        opponent = "player2" if self.current_player == "player1" else "player1"

        if self.board[action] != 0:
            # Penalización por intentar colocar en casilla ocupada
            rewards[self.current_player] = -5.0
        else:
            # Colocar ficha: +1 para player1, -1 para player2
            self.board[action] = 1 if self.current_player == "player1" else -1

            if self._check_win(self.current_player):
                # Victoria: recompensa al ganador, penalización al perdedor
                rewards[self.current_player] = 5.0
                rewards[opponent] = -5.0
                terminateds["__all__"] = True
            elif 0 not in self.board:
                # Tablero completo sin ganador: empate
                terminateds["__all__"] = True

        # Pasar el turno al oponente
        self.current_player = opponent

        return (
            {self.current_player: np.array(self.board, dtype=np.float32)},
            rewards,
            terminateds,
            {"__all__": False},
            {},
        )

    def _check_win(self, player):
        """Comprueba si el jugador ha completado una línea ganadora.

        Argumentos:
            player (str): player1 o player2.

        Retorna:
            bool: True si el jugador ha ganado.
        """
        mark = 1 if player == "player1" else -1
        win_conditions = [
            [0, 1, 2], [3, 4, 5], [6, 7, 8],  # filas
            [0, 3, 6], [1, 4, 7], [2, 5, 8],  # columnas
            [0, 4, 8], [2, 4, 6],             # diagonales
        ]
        for condition in win_conditions:
            if all(self.board[i] == mark for i in condition):
                return True
        return False
