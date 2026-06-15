"""
Entrenamiento del agente Q-Learning para el juego Tres en Raya.

Define la clase QLearningAgent con su tabla Q y la lógica de actualización,
y la función de entrenamiento que ejecuta los episodios y genera las gráficas
de seguimiento del aprendizaje.

Universidad de La Laguna 
Escuela Superior de Ingeniería y Tecnología (ULL-ESIT)
Trabajo Fin de Grado
Autora: Gabriela Del Valle Perdomo Velázquez

"""

import random
import pickle
import os
import time

import numpy as np
import matplotlib.pyplot as plt

from environment import TicTacToeEnvironment


class QLearningAgent:
    """Agente de aprendizaje por refuerzo basado en Q-Learning tabular.

    Almacena los valores Q en un diccionario anidado {estado: {acción: valor}}
    y aplica la política epsilon-greedy para equilibrar exploración y explotación.

    Atributos:
        env: Instancia del entorno de juego.
        learning_rate (float): Tasa de aprendizaje (alpha) para la actualización Q.
        discount_factor (float): Factor de descuento (gamma) para recompensas futuras.
        mark (str): Símbolo del agente en el tablero ('X' u 'O').
        q (dict): Tabla Q que mapea estados a diccionarios de valores por acción.
    """

    def __init__(self, env, learning_rate=0.1, discount_factor=0.9, mark='X'):
        """Inicializa el agente con sus hiperparámetros y una tabla Q vacía.

        Argumentos:
            env: Entorno de juego compatible con Gymnasium.
            learning_rate (float): Tasa de aprendizaje alpha. Por defecto 0.1.
            discount_factor (float): Factor de descuento gamma. Por defecto 0.9.
            mark (str): Símbolo con el que juega el agente. Por defecto 'X'.
        """
        self.env = env
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.mark = mark
        self.q = {}  # Tabla Q: {estado: {acción: valor_q}}

    def get_q(self, state, action):
        """Devuelve el valor Q de un par (estado, acción), o 0.0 si es desconocido.

        Argumentos:
            state (tuple): Representación del tablero como tupla de 9 enteros.
            action (int): Índice de la casilla (0-8).

        Retorna:
            float: Valor Q almacenado o 0.0 si el par no existe en la tabla.
        """
        return self.q.get(state, {}).get(action, 0.0)

    def choose_action(self, state, available_actions, epsilon):
        """Selecciona una acción usando la política epsilon-greedy.

        Con probabilidad epsilon elige una acción aleatoria (exploración),
        en caso contrario elige la acción con mayor valor Q (explotación).
        Si varias acciones comparten el valor Q máximo, se escoge al azar entre ellas.

        Argumentos:
            state (tuple): Estado actual del tablero.
            available_actions (list): Lista de casillas libres (índices 0-8).
            epsilon (float): Probabilidad de exploración, en [0, 1].

        Retorna:
            int or None: Acción elegida, o None si no hay acciones disponibles.
        """
        if not available_actions:
            return None

        # Exploración: acción aleatoria
        if random.random() < epsilon:
            return random.choice(available_actions)

        # Explotación: acción con el valor Q más alto
        q_values = {a: self.get_q(state, a) for a in available_actions}
        max_q = max(q_values.values())
        best_actions = [a for a, q in q_values.items() if q == max_q]
        return random.choice(best_actions)  # Desempate aleatorio

    def update(self, state, action, reward, next_state, next_available):
        """Actualiza el valor Q usando la ecuación de Bellman.

        La regla de actualización es:
            Q(s, a) ← Q(s, a) + α * (r + γ * max Q(s', a') − Q(s, a))

        Argumentos:
            state (tuple): Estado en el que se tomó la acción.
            action (int): Acción ejecutada en ese estado.
            reward (float): Recompensa recibida tras la acción.
            next_state (tuple): Estado resultante tras la acción.
            next_available (list): Acciones disponibles en el estado siguiente.
        """
        current_q = self.get_q(state, action)

        max_next_q = max(self.get_q(next_state, a) for a in next_available) if next_available else 0.0

        new_q = current_q + self.learning_rate * (reward + self.discount_factor * max_next_q - current_q)

        if state not in self.q:
            self.q[state] = {}
        self.q[state][action] = new_q

    def save(self, path):
        """Guarda la tabla Q en disco usando pickle.

        Argumentos:
            path (str): Ruta del archivo de destino.
        """
        with open(path, 'wb') as f:
            pickle.dump(self.q, f)

    def load(self, path):
        """Carga una tabla Q previamente guardada.

        Argumentos:
            path (str): Ruta del archivo a cargar.
        """
        with open(path, 'rb') as f:
            self.q = pickle.load(f)


def train_and_plot(agent, episodes=100000, save_path='qtable.pkl'):
    """Entrena el agente mediante Q-Learning y muestra gráficas de progreso.

    En cada episodio, el agente (jugador 1) se enfrenta a un oponente aleatorio
    (jugador -1). El turno inicial se asigna al azar para mayor diversidad.
    La exploración se reduce progresivamente mediante decaimiento exponencial de epsilon.

    Al finalizar, guarda la tabla Q y presenta dos gráficas:
        1. Tamaño de la tabla Q (estados descubiertos) a lo largo del tiempo.
        2. Convergencia del valor Q del primer movimiento desde el tablero vacío.

    Argumentos:
        agent (QLearningAgent): Agente a entrenar.
        episodes (int): Número total de episodios. Por defecto 100 000.
        save_path (str): Ruta donde se guardará la tabla Q. Por defecto 'qtable.pkl'.
    """
    env = agent.env

    # Hiperparámetros de la política epsilon-greedy con decaimiento exponencial
    epsilon = 1.0
    epsilon_min = 0.05
    epsilon_decay = 0.99995

    # Métricas de seguimiento registradas cada batch_size episodios
    q_table_sizes = []
    initial_q_values = []

    batch_size = max(1, episodes // 100)
    empty_board = tuple([0] * 9)  # Estado inicial del tablero (referencia fija)

    print(f"Iniciando entrenamiento de {episodes} episodios...")
    start_time = time.time()  # Cronómetro de inicio

    for ep in range(1, episodes + 1):
        obs, _ = env.reset()
        state = tuple(obs)
        done = False
        last_state, last_action = None, None

        # El turno inicial varía aleatoriamente para que el agente aprenda tanto en posición de apertura como de respuesta
        env.current_player = random.choice([1, -1])

        while not done:
            available = [i for i in range(9) if state[i] == 0]

            if env.current_player == 1:
                # Turno del agente: seleccionar y ejecutar acción
                action = agent.choose_action(state, available, epsilon)
                obs, reward, terminated, truncated, _ = env.step(action)
                next_state = tuple(obs)
                done = terminated or truncated

                if done:
                    # Actualización terminal: no hay estados futuros
                    agent.update(state, action, reward, next_state, [])
                else:
                    # Guardar transición pendiente que se actualizará tras el turno rival
                    last_state, last_action = state, action
                    state = next_state

            else:
                # Turno del oponente: movimiento aleatorio
                opp_action = random.choice(available)
                obs, reward, terminated, truncated, _ = env.step(opp_action)
                next_state = tuple(obs)
                done = terminated or truncated

                if done:
                    # El oponente terminó la partida por lo que se otorga recompensa al agente
                    if last_state is not None:
                        agent.update(last_state, last_action, reward, next_state, [])
                else:
                    # Actualizar la transición pendiente del agente con recompensa 0
                    if last_state is not None:
                        next_available = [i for i in range(9) if next_state[i] == 0]
                        agent.update(last_state, last_action, 0.0, next_state, next_available)
                    state = next_state
                    last_state, last_action = None, None

        # Aplicar decaimiento de epsilon tras cada episodio
        epsilon = max(epsilon_min, epsilon * epsilon_decay)

        # Registrar métricas al final de cada bloque de episodios
        if ep % batch_size == 0:
            q_table_sizes.append(len(agent.q))

            # Valor Q de la mejor acción posible desde el tablero vacío
            if empty_board in agent.q and agent.q[empty_board]:
                best_initial_value = max(agent.q[empty_board].values())
            else:
                best_initial_value = 0.0

            initial_q_values.append(best_initial_value)

            if ep % (batch_size * 10) == 0:
                print(
                    f"Ep {ep}/{episodes} | "
                    f"Epsilon: {epsilon:.2f} | "
                    f"Estados conocidos: {len(agent.q)} | "
                    f"Valor Inicio: {best_initial_value:.3f}"
                )

    end_time = time.time()
    training_duration = end_time - start_time  # Tiempo total en segundos

    agent.save(save_path)

    # Medir el tamaño del archivo pkl en kilobytes
    file_size_kb = os.path.getsize(save_path) / 1024

    print("\n" + "=" * 50)
    print("--- RESULTADOS DE EFICIENCIA COMPUTACIONAL ---")
    print(f"Tiempo total de entrenamiento: {training_duration:.2f} segundos")
    print(f"Memoria del modelo:  {file_size_kb:.2f} KB")
    print("=" * 50 + "\n")
    print(f"Modelo guardado en {save_path}.")

    # --- Gráficas de progreso ---
    episodios_eje_x = range(batch_size, episodes + 1, batch_size)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(episodios_eje_x, q_table_sizes, color='purple', linewidth=2)
    ax1.set_title('Conocimiento acumulado (Tamaño Q-Table)')
    ax1.set_xlabel('Episodios')
    ax1.set_ylabel('Nº de estados descubiertos')
    ax1.grid(True)

    ax2.plot(episodios_eje_x, initial_q_values, color='teal', linewidth=2)
    ax2.set_title('Convergencia: Valor Q del primer movimiento')
    ax2.set_xlabel('Episodios')
    ax2.set_ylabel('Valor Estimado (Recompensa esperada)')
    ax2.grid(True)

    plt.tight_layout()
    plt.show()



if __name__ == '__main__':
    env = TicTacToeEnvironment()
    agent = QLearningAgent(env)
    train_and_plot(agent, episodes=100000, save_path='qtable.pkl')
