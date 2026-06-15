"""
Entorno de Tres en Raya compatible con la interfaz estándar de Gymnasium.

Este módulo implementa el núcleo de simulación del juego sobre el que el agente
de aprendizaje por refuerzo observa el estado, ejecuta acciones y recibe
recompensas durante el entrenamiento y la evaluación.


Universidad de La Laguna 
Escuela Superior de Ingeniería y Tecnología (ULL-ESIT)
Trabajo Fin de Grado
Autora: Gabriela Del Valle Perdomo Velázquez

"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces


class TicTacToeEnvironment(gym.Env):
    """Entorno de Tres en Raya (Tic-Tac-Toe) compatible con Gymnasium.

    Encapsula la lógica completa del juego: estado del tablero, gestión de
    turnos, validación de movimientos, detección de victoria y renderizado.

    El tablero se representa como un array de 9 posiciones donde:
        - 1  representa las fichas del jugador principal (X).
        - -1 representa las fichas del oponente (O).
        - 0  representa una casilla vacía.
    """

    def __init__(self):
        """Inicializa el tablero, el espacio de observación y el de acciones."""
        super().__init__()
        self.board = np.zeros(9, dtype=int)
        self.current_player = 1  # El jugador 1 (X) siempre empieza
        self.observation_space = spaces.Box(low=-1, high=1, shape=(9,), dtype=np.int32)
        self.action_space = spaces.Discrete(9)

    def reset(self, seed=None, options=None):
        """Reinicia el entorno al estado inicial.

        Argumentos:
            seed: Semilla opcional para el generador de números aleatorios.
            options: Opciones adicionales (no utilizadas).

        Retorna:
            tuple: Copia del tablero vacío y un diccionario de información vacío.
        """
        super().reset(seed=seed)
        self.board = np.zeros(9, dtype=int)
        self.current_player = 1  # X siempre comienza tras el reinicio
        return self.board.copy(), {}

    def step(self, action):
        """Ejecuta una acción en el entorno y devuelve la transición.

        Coloca la ficha del jugador actual en la posición indicada, comprueba
        si hay victoria o empate, y cambia el turno si la partida continúa.

        Argumentos:
            action (int): Índice de la casilla (0-8) donde se coloca la ficha.

        Retorna:
            tuple: (observación, recompensa, terminado, truncado, info)
                - observación (np.ndarray): Estado del tablero tras la acción.
                - recompensa (float): 1 si gana X, -1 si gana O, 0 en otro caso, -10 si la acción es ilegal.
                - terminado (bool): True si la partida ha finalizado.
                - truncado (bool): Siempre False en este entorno.
                - info (dict): Diccionario auxiliar vacío.
        """
        # Penalizar movimientos ilegales: acción fuera de rango o casilla ocupada
        if not self.action_space.contains(action) or self.board[action] != 0:
            return self.board.copy(), -10, True, False, {}

        self.board[action] = self.current_player
        reward = 0
        terminated = False
        truncated = False
        info = {}

        if self._check_win(self.current_player):
            # Recompensa positiva para X (1) y negativa para O (-1)
            reward = 1 if self.current_player == 1 else -1
            terminated = True
        elif np.all(self.board != 0):
            # Tablero lleno sin ganador es decir, empate
            reward = 0
            terminated = True
        else:
            # Si la partida continúa, cambiar turno al otro jugador
            self.current_player = -self.current_player

        return self.board.copy(), reward, terminated, truncated, info

    def _check_win(self, player):
        """Comprueba si el jugador indicado ha ganado la partida.

        Argumentos:
            player (int): Valor del jugador a comprobar (1 o -1).

        Retorna:
            bool: True si el jugador ha completado una línea ganadora.
        """
        # Todas las combinaciones ganadoras: filas, columnas y diagonales
        wins = [
            (0, 1, 2), (3, 4, 5), (6, 7, 8),  # filas
            (0, 3, 6), (1, 4, 7), (2, 5, 8),  # columnas
            (0, 4, 8), (2, 4, 6),              # diagonales
        ]
        for a, b, c in wins:
            if self.board[a] == self.board[b] == self.board[c] == player:
                return True
        return False

    def get_winner(self):
        """Determina el resultado actual de la partida.

        Retorna:
            str or None: 'X' si ganó X, 'O' si ganó O, 'Draw' si hay empate,
            o None si la partida aún no ha terminado.
        """
        if self._check_win(1):
            return 'X'
        if self._check_win(-1):
            return 'O'
        if np.all(self.board != 0):
            return 'Draw'
        return None

    def render(self):
        """Imprime el estado actual del tablero en la consola."""
        symbols = {1: 'X', -1: 'O', 0: ' '}
        for i in range(3):
            print(' | '.join(symbols[self.board[i * 3 + j]] for j in range(3)))
            if i < 2:
                print('-' * 9)
        print()
