
# Tres en Raya con Aprendizaje por Refuerzo y Robot Niryo

**Trabajo Fin de Grado — Universidad de La Laguna**
**Escuela Superior de Ingeniería y Tecnología**
**Autora:** Gabriela Del Valle Perdomo Velázquez

---

## Descripción general

Este repositorio contiene el código fuente completo del TFG, cuyo objetivo es entrenar y comparar tres agentes de aprendizaje por refuerzo —**Q-Learning**, **DQN** y **PPO**— para jugar al Tres en Raya, e implementar los agentes entrenados en un entorno físico real usando el brazo robótico **Niryo Ned2**.

El proyecto se divide en tres etapas claramente separadas:

1. **Entrenamiento** de los agentes en entornos simulados.
2. **Análisis y evaluación** del rendimiento entrenado frente a distintos oponentes.
3. **Implementación física** con el robot Niryo, visión por computador y detección de gestos.

---

## Algoritmos implementados

### Q-Learning tabular
Agente clásico basado en una tabla Q implementada como diccionario Python `{tupla_estado: {acción: q_valor}}`. Utiliza política épsilon-greedy con decaimiento exponencial y actualiza los valores Q mediante la ecuación de Bellman:

```
Q(s,a) ← Q(s,a) + α · (r + γ · max_a' Q(s',a') − Q(s,a))
```

Hiperparámetros principales: 100 000 episodios, α = 0.1, γ = 0.99, ε inicial = 1.0 con decaimiento 0.99995.

### DQN (Deep Q-Network)
Red neuronal feedforward con **action masking**: arquitectura `Linear(9→128) → ReLU → Linear(128→128) → ReLU → Linear(128→9)`. Las casillas ya ocupadas reciben una penalización de −10⁹ en los logits para que el argmax nunca elija movimientos ilegales. Usa **replay buffer priorizado** y la API **Old Stack de Ray RLlib** con política compartida (`shared_policy`).

### PPO (Proximal Policy Optimization)
Implementado con el **Old Stack de Ray RLlib** (`enable_rl_module_and_learner=False`). Usa un entorno multi-agente con política compartida (`shared_policy`) y 2 workers de rollout. Los movimientos ilegales se filtran manualmente aplicando argmax solo sobre las casillas libres en la implementación en el robot.

---

## Entorno de simulación

Los tres agentes usan entornos Gymnasium: 

DQN y PPO utilizan `TicTacToe(MultiAgentEnv)` con dos jugadores (`player1` / `player2`). 

Q-Learning usa `TicTacToeEnvironment` como entorno single-agent. El tablero se representa como un vector de 9 enteros: `1` = jugador propio, `−1` = rival, `0` = vacío.


## Estructura del repositorio

```
Códigos definitivos TFG/
│
├── requirementsQ_learning.txt          # Dependencias del entorno conda (Q-Learning)
│── requirementsDQN.txt                 # Dependencias del entorno conda (DQN)
├── requirementsPPO.txt                 # Dependencias del entorno conda (PPO)
├── ENTRENAMIENTO DE ALGOTIMOS/         # Código de entrenamiento de los tres agentes
│   │
│   ├── TicTacToe_Q-Learning_def/
│   │   ├── environment.py              # Entorno Gymnasium single-agent para Q-Learning
│   │   ├── train.py                    # Clase QLearningAgent + bucle de 100 000 episodios
│   │   └── play.py                     # Juego interactivo humano vs agente entrenado
│   │
│   ├── TicTacToe_PPO (OLD STACK)_def/
│   │   ├── environment.py              # TicTacToe(MultiAgentEnv) con obs Box(9,)
│   │   ├── train.py                    # PPOConfig Old Stack, 90 iteraciones, checkpoint cada 30
│   │   ├── play_vs_agent.py            # Juego interactivo vs agente PPO
│   │
│   └── TictacToe_DQN_def/
│       ├── environment.py              # TicTacToe(MultiAgentEnv) con obs Dict (obs + mask)
│       ├── train.py                    # TorchMaskedActions + DQNConfig Old Stack, 900 iters
│       └── play.py                     # Juego interactivo vs agente DQN con Q-values visibles
│
├── ANÁLSIS DE RESULTADOS/             # Evaluación cuantitativa y herramientas de análisis
│   │
│   ├── Resultados q-learning/
│   │   └── TicTacToe_Q-Learning_def/
│   │       ├── environment.py
│   │       ├── train.py
│   │       ├── play_tabla.py           # Muestra cuadrícula de Q-values antes de cada turno
│   │       ├── evaluacion_aleatorio.py # 1000 partidas vs oponente aleatorio
│   │       ├── evaluacion_perfecto.py  # 1000 partidas vs oponente heurístico
│   │       ├── evaluacion_minimax.py   # 1000 partidas vs Minimax (perfecto)
│   │
│   ├── Resultados PPO/
│   │   └── TicTacToe_PPO (OLD STACK)_def/
│   │       ├── environment.py
│   │       ├── train.py
│   │       ├── play_tabla.py              # Muestra distribución Softmax de probabilidades
│   │       ├── evaluacion_aleatorio.py    # 1000 partidas vs oponente aleatorio
│   │       ├── evaluacion_heuristico.py   # 1000 partidas vs oponente heurístico
│   │       └── evaluacion_minimax.py      # 1000 partidas vs Minimax (perfecto)
│   │
│   └── Resultados DQN/
│       └── TictacToe_DQN_def/
│           ├── environment.py
│           ├── train.py
│           ├── play_tabla.py            # Juego interactivo con agente
│           ├── evaluacion_aleatorio.py  # 1000 partidas vs oponente aleatorio
│           ├── evaluacion_heuristica.py # 1000 partidas vs oponente heurístico
│           └──evaluacion_minimax.py     # 1000 partidas vs Minimax
│
└── IMPLEMENTACIÓN NIRYO/              # Despliegue físico con el robot Niryo Ned2
    │
    ├── Definitivo Q-leargin niryo/    # Juego físico con agente Q-Learning
    │   ├── environment.py             # Entorno de entrenamiento
    │   ├── train.py                   # Script de entrenamiento 
    │   ├── JuegoQLearning.py          # Bucle principal de partida física
    │   ├── robot_control.py           # Conexión única al robot + utilidades de juego
    │   ├── ObservarTablero.py         # Visión HSV para leer el estado del tablero físico
    │   ├── CogerYColocar.py           # Pick-and-place con vision_pick de Niryo
    │   ├── mediapipe_privada.py       # Detección de gestos con MediaPipe Tasks
    │   ├── config.py                  # Constantes compartidas (MediaPipe, temporización)
    │   ├── vision_header.py           # Punto de conexión alternativo al robot
    │   ├── BucleGuardarPosiciones.py  # Calibración: guarda posiciones del brazo en JSON
    │   ├── mis_posiciones.json        # Posiciones articulares calibradas
    │   └── qtable.pkl                 # Q-Table entrenada lista para usar
    │
    ├── Definitivo DQN niryo/          # Juego físico con agente DQN (misma estructura)
    │   ├── JuegoDQN.py                # Carga checkpoint DQN + bucle de partida física
    │   └── [resto de módulos idénticos a Q-Learning niryo]
    │
    └── Definitivo PPO old niryo/      # Juego físico con agente PPO (misma estructura)
        ├── JuegoPPO.py                # Carga checkpoint PPO + filtrado manual de logits
        └── [resto de módulos idénticos a Q-Learning niryo]
```

---
## Procesamiento de imagen

Para obtener el estado del tablero mediante visión en la implementación física, se deben ajustar los valores de HSV correspondientes a las condiciones de iluminación y a las fichas especificas con las que se realice el experimento. También se debe ajustar el umbral de detección de ficha en casilla según se requiera.

---

## Dependencias y entornos

Se adjuntas tres archivos que contienen el entorno conda completo necesario para ejecutar las carpetas correspondientes a Q-Learning, DQN y PPO. 
Las carpetas han sido diseñadas para ser ejecutables de forma independiente. Para ello, cada una de ellas, para ser ejcutadas correctamente, necesita de un entorno con distintas dependencias según el método empleado dentro de la carpeta en cuestión, ya sea Q-Learning, DQN y PPO.


Para instalar todas las dependencias necesarias según el caso, se debe ejecutar el siguiente comando:

```bash
pip install -r requirementsQ_learning.txt
```

```bash
pip install -r requirementsDQN.txt
```

```bash
pip install -r requirementsPPO.txt
```

> **Nota sobre Ray RLlib Old Stack:** los scripts de entrenamiento y evaluación de DQN y PPO usan la API Old Stack de Ray (`enable_rl_module_and_learner=False`, `enable_env_runner_and_connector_v2=False`). Esta configuración es obligatoria para compatibilidad con el modelo personalizado `TorchMaskedActions` y con `Algorithm.from_checkpoint()`.

---

## Flujo de trabajo

### 1. Entrenar un agente

```bash
# Q-Learning
cd "ENTRENAMIENTO DE ALGOTIMOS/TicTacToe_Q-Learning_def"
python train.py

# DQN
cd "ENTRENAMIENTO DE ALGOTIMOS/TictacToe_DQN_def"
python train.py

# PPO
cd "ENTRENAMIENTO DE ALGOTIMOS/TicTacToe_PPO (OLD STACK)_def"
python train.py
```

### 2. Jugar contra el agente entrenado (simulación)

```bash
# Ejemplo con Q-Learning
cd "ANÁLSIS DE RESULTADOS/Resultados q-learning/TicTacToe_Q-Learning_def"

# Con visualización de Q-values / probabilidades
python play_tabla.py
```

### 3. Evaluar el rendimiento

```bash
# Ejemplo: PPO vs oponente heurístico
cd "ANÁLSIS DE RESULTADOS/Resultados DQN/TictacToe_PPO_def"
python evaluacion_heuristica.py
```

### 4. Jugar con el robot Niryo

Antes de la primera partida, calibrar las posiciones del brazo:
```bash
cd "IMPLEMENTACIÓN NIRYO/Definitivo Q-leargin niryo"
python BucleGuardarPosiciones.py
```

Iniciar la partida física:
```bash
python JuegoQLearning.py   # Q-Learning
python JuegoDQN.py         # DQN
python JuegoPPO.py         # PPO
```

---

## Representación del tablero

El estado del tablero se codifica como un vector de 9 posiciones en orden de fila:

```
0 | 1 | 2
---------
3 | 4 | 5
---------
6 | 7 | 8
```

- En **simulación**: `1` = jugador propio, `−1` = rival, `0` = vacío.
- En el **robot**: `'R'` = robot, `'H'` = humano, `'-'` = vacío.

---

## Hardware requerido (implementación física)

- **Robot:** Niryo Ned2 conectado en red local (IP por defecto: `10.10.10.10`)
- **Herramienta:** Pinza electromagnética montada y calibrada
- **Cámara:** Cámara integrada del Niryo para visión del tablero y detección de gestos
- **Fichas:** Fichas azules para el robot y verdes para el humano (detectadas por color HSV)
- **Workspace:** Dos workspaces calibrados en Niryo Studio: tablero de juego y mesa de fichas
