"""
Entorno multi-agente de Tres en Raya con enmascaramiento de acciones (DQN).

Se implementa MultiAgentEnv de Ray RLlib. Cada observación es un Dict con:
    - "observation": array de 9 floats (perspectiva relativa del jugador activo)
    - "action_mask": array binario de 9 floats (1 libre, 0 ocupada)

Esquema de recompensas con recompensas intermedias:
    Victoria:            +30.0 / -10.0
    Bloqueo rival:       +2.0
    Amenaza creada:      +1.0 
    Paso sin evento:     -0.1
    Movimiento ilegal:   -5.0


    Universidad de La Laguna 
    Escuela Superior de Ingeniería y Tecnología (ULL-ESIT)
    Trabajo Fin de Grado
    Autora: Gabriela Del Valle Perdomo Velázquez

"""

import gymnasium as gym
import numpy as np
from ray.rllib.env.multi_agent_env import MultiAgentEnv


class TicTacToe(MultiAgentEnv):
    """Entorno DQN de Tres en Raya con máscaras de acción para Ray RLlib.

    La observación siempre muestra las fichas propias como +1 y las del rival
    como -1, independientemente del rol. La máscara impide evaluar casillas
    ocupadas y se aplica dentro de la red neuronal (TorchMaskedActions).
    """

    def __init__(self, config=None):
        """Inicializa los espacios Dict (observation + action_mask) y Discrete."""
        super().__init__()
        self.agents = ["player1", "player2"]
        self._agent_ids = {"player1", "player2"}

        # Espacio de observación: estado + máscara de acciones legales
        obs_space = gym.spaces.Dict({
            "observation": gym.spaces.Box(-1.0, 1.0, (9,), np.float32),
            "action_mask": gym.spaces.Box(0.0, 1.0, (9,), np.float32),
        })

        self.observation_spaces = {"player1": obs_space, "player2": obs_space}
        # Espacio de acciones: 9 casillas (0-8)
        self.action_spaces = {
            "player1": gym.spaces.Discrete(9),
            "player2": gym.spaces.Discrete(9),
        }
        self.board = [0] * 9
        self.current_player = None

    def _get_obs(self, player_id):
        """Construye la observación relativa al jugador indicado.

        Invierte el tablero para player2 de modo que siempre vea sus propias
        fichas como +1, lo que permite el uso de la política compartida.

        Argumentos:
            player_id (str): player1 o player2.

        Retorna:
            dict: {"observation": array(9,), "action_mask": array(9,)}
        """
        obs = np.array(self.board, dtype=np.float32)
        if player_id == "player2":
            obs = -obs  # Perspectiva relativa donde sus fichas siempre son +1
        mask = (obs == 0).astype(np.float32)  # 1 = casilla libre, 0 = ocupada
        return {"observation": obs, "action_mask": mask}

    def reset(self, *, seed=None, options=None):
        """Reinicia el tablero y sortea el jugador que empieza.

        Retorna:
            tuple: ({jugador_activo: obs}, {})
        """
        self.board = [0] * 9
        self.current_player = np.random.choice(["player1", "player2"])
        return {self.current_player: self._get_obs(self.current_player)}, {}

    def step(self, action_dict):
        """Ejecuta el turno del jugador activo y calcula recompensas.

        Aplica recompensas intermedias (bloqueo y amenaza) para guiar el aprendizaje hacia comportamientos estratégicos.

        Argumentos:
            action_dict (dict): {jugador_activo: casilla (0-8)}.

        Retorna:
            tuple: (observaciones, recompensas, terminados, truncados, info)
        """
        acting_player = self.current_player
        action = action_dict[acting_player]
        opponent = "player2" if acting_player == "player1" else "player1"

        if self.board[action] != 0:
            # Movimiento ilegal: la máscara debería prevenirlo, pero se penaliza aún así
            rewards = {acting_player: -5.0}
            observations = {acting_player: self._get_obs(acting_player)}
            terminateds = {"__all__": False}
            truncateds = {"__all__": False}
            infos = {acting_player: {}}
            return observations, rewards, terminateds, truncateds, infos

        mark = 1 if acting_player == "player1" else -1
        opponent_mark = -mark

        # Simular si esa casilla hubiera permitido ganar al rival (para bonificar bloqueo)
        self.board[action] = opponent_mark
        blocked_win = self._check_win(opponent) # Verificar si el oponente habría ganado con esta jugada
        self.board[action] = 0  # Revertir la simulación

        # Colocar la ficha real del jugador activo
        self.board[action] = mark

        if self._check_win(acting_player):
            # Victoria: alta recompensa al ganador, penalización al perdedor
            rewards = {acting_player: 30.0, opponent: -10.0}
            terminateds = {"__all__": True, "player1": True, "player2": True}
            truncateds = {"__all__": False, "player1": False, "player2": False}
            observations = {
                "player1": self._get_obs("player1"),
                "player2": self._get_obs("player2"),
            }
            infos = {"player1": {}, "player2": {}}
            return observations, rewards, terminateds, truncateds, infos

        if 0 not in self.board:
            # Tablero lleno sin ganador, lo que equivale a empate
            rewards = {acting_player: 0.0, opponent: 0.0}
            terminateds = {"__all__": True, "player1": True, "player2": True}
            truncateds = {"__all__": False, "player1": False, "player2": False}
            observations = {
                "player1": self._get_obs("player1"),
                "player2": self._get_obs("player2"),
            }
            infos = {"player1": {}, "player2": {}}
            return observations, rewards, terminateds, truncateds, infos

        # Paso intermedio para bonificaciones estratégicas
        step_reward = -0.1  # Pequeña penalización por alargar la partida
        if blocked_win:
            step_reward += 2.0  # Bonificación por haber bloqueado al rival
        if self._created_threat(acting_player, action):
            step_reward += 1.0  # Bonificación por crear una amenaza de victoria

        # Pasar el turno al oponente
        self.current_player = opponent
        rewards = {acting_player: step_reward}
        observations = {self.current_player: self._get_obs(self.current_player)}
        terminateds = {"__all__": False}
        truncateds = {"__all__": False}
        infos = {self.current_player: {}}

        return observations, rewards, terminateds, truncateds, infos

    def _check_win(self, player):
        """Devuelve True si el jugador indicado ha completado una línea.

        Argumentos:
            player (str): 'player1' o 'player2'.

        Retorna:
            bool: True si el jugador ha ganado.
        """
        mark = 1 if player == "player1" else -1
        win_conditions = [
            [0, 1, 2], [3, 4, 5], [6, 7, 8],  # filas
            [0, 3, 6], [1, 4, 7], [2, 5, 8],  # columnas
            [0, 4, 8], [2, 4, 6],              # diagonales
        ]
        return any(all(self.board[i] == mark for i in cond) for cond in win_conditions)

    def _created_threat(self, player, action):
        """Comprueba si la jugada creó una amenaza de victoria (dos en línea + hueco).

        Argumentos:
            player (str): Jugador que acaba de mover.
            action (int): Casilla donde se colocó la ficha.

        Retorna:
            bool: True si hay exactamente 2 fichas propias y 1 hueco en alguna línea.
        """
        mark = 1 if player == "player1" else -1
        win_conditions = [
            [0, 1, 2], [3, 4, 5], [6, 7, 8],
            [0, 3, 6], [1, 4, 7], [2, 5, 8],
            [0, 4, 8], [2, 4, 6],
        ]
        for cond in win_conditions:
            if action in cond:
                marks_count = sum(1 for i in cond if self.board[i] == mark) # Contar cuántas fichas propias hay en la línea
                empty_count = sum(1 for i in cond if self.board[i] == 0) # Contar cuántas casillas vacías hay en la línea
                if marks_count == 2 and empty_count == 1:  # Si hay exactamente 2 fichas propias y 1 hueco, se ha creado una amenaza
                    return True
        return False
