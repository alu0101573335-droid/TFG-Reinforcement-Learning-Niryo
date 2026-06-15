"""
Visión por computador para leer el estado del tablero físico.

Mueve el robot a la posición de observación, captura una imagen
y segmenta cada una de las 9 casillas en el espacio HSV para clasificarlas como:
    '-'  → casilla vacía
    'H'  → ficha verde del humano
    'R'  → ficha azul del robot

    
    Universidad de La Laguna 
    Escuela Superior de Ingeniería y Tecnología (ULL-ESIT)
    Trabajo Fin de Grado
    Autora: Gabriela Del Valle Perdomo Velázquez

"""

import numpy as np
import cv2
from pyniryo import extract_img_workspace, image_functions

# Rangos HSV para detectar la ficha azul del robot
_AZUL_BAJO = [95, 80, 50] 
_AZUL_ALTO = [140, 255, 255]

# Rangos HSV para detectar la ficha verde del humano
_VERDE_BAJO = [35, 50, 50]
_VERDE_ALTO = [95, 255, 255]

# Fracción mínima del área de una casilla que debe tener el color para clasificarla
_UMBRAL_RATIO = 0.25


def observar_tablero(robot, pos_observacion_tablero):
    """Mueve el robot, toma foto del tablero y devuelve su estado como matriz 3x3.

    Pasos:
        1. Mover el brazo a pos_observacion_tablero (vista del tablero).
        2. Capturar imagen comprimida con get_img_compressed().
        3. Descomprimir manualmente con np.frombuffer + cv2.imdecode (evita bug de np.fromstring eliminado en NumPy >= 1.24).
        4. Recortar el workspace con extract_img_workspace (perspectiva rectificada).
        5. Dividir en 9 subceldas y umbralizar en HSV.

    Argumentos:
        robot: Objeto NiryoRobot conectado.
        pos_observacion_tablero (PoseObject): Posición observación del tablero.

    Retorna:
        list[list[str]]: Matriz 3x3 con '-', 'H' o 'R' por casilla.
    """
    print("Moviendo a posición de observación del tablero")
    robot.move(pos_observacion_tablero)

    print("Tomando foto del tablero")
    img_compressed = robot.get_img_compressed()

    # Descomprimir manualmente: np.fromstring fue eliminado en NumPy moderno
    img_array = np.frombuffer(img_compressed, dtype=np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)  # pylint: disable=no-member

    # Rectificar perspectiva al workspace calibrado
    tablero_img = extract_img_workspace(img, workspace_ratio=1.0)

    estado_partida = [['-', '-', '-'], 
                      ['-', '-', '-'],
                      ['-', '-', '-']]

    alto_img, ancho_img = tablero_img.shape[:2]  # Obtener dimensiones de la imagen
    alto_casilla = alto_img // 3                 # Dividir en 3 filas
    ancho_casilla = ancho_img // 3               # Dividir en 3 columnas

    # Umbral absoluto en píxeles
    umbral_deteccion = alto_casilla * ancho_casilla * _UMBRAL_RATIO

    print("Analizando las casillas del tablero")

    for fila in range(3): # Por cada fila del tablero
        for col in range(3): # Por cada columna del tablero

            # Recortar la región de interés de cada casilla
            casilla_img = tablero_img[
                fila * alto_casilla:(fila + 1) * alto_casilla, # Recorte vertical
                col * ancho_casilla:(col + 1) * ancho_casilla, # Recorte horizontal
            ]

            # Contar cuantos píxeles de cada color hay en la casilla
            pixeles_azules = np.sum(
                image_functions.threshold_hsv(casilla_img, _AZUL_BAJO, _AZUL_ALTO) == 255
            )
            pixeles_verdes = np.sum(
                image_functions.threshold_hsv(casilla_img, _VERDE_BAJO, _VERDE_ALTO) == 255
            )

            # Verde tiene prioridad porque el humano coloca su ficha sobre la casillas vacías

            if pixeles_verdes > umbral_deteccion:  # Si hay suficientes píxeles verdes, es ficha del humano
                estado_partida[fila][col] = 'H'
            elif pixeles_azules > umbral_deteccion: # Si hay suficientes píxeles azules, es ficha del robot
                estado_partida[fila][col] = 'R'

    print("\n--- ESTADO DEL TABLERO ---")
    for fila in estado_partida:
        print(fila)
    print("--------------------------\n")

    return estado_partida
