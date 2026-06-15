"""
Constantes compartidas por todos los módulos del juego con el robot Niryo.

Este módulo centraliza la configuración de MediaPipe y los parámetros de
detección de gestos para evitar duplicar valores en cada módulo.

Universidad de La Laguna 
Escuela Superior de Ingeniería y Tecnología (ULL-ESIT)
Trabajo Fin de Grado
Autora: Gabriela Del Valle Perdomo Velázquez


"""

import mediapipe as mp

# Alias cortos a las sublibrías de MediaPipe usadas en el proyecto
mp_hands = mp.tasks.vision.HandLandmarksConnections
mp_drawing = mp.tasks.vision.drawing_utils
mp_drawing_styles = mp.tasks.vision.drawing_styles

# Parámetros de anotación visual sobre la imagen de la cámara
MARGIN = 10               # Margen en píxeles para el texto sobre la mano
FONT_SIZE = 1             # Escala de la fuente de OpenCV
FONT_THICKNESS = 1        # Grosor del trazo de la fuente
HANDEDNESS_TEXT_COLOR = (88, 205, 54)  # Color verde para el texto de lateralidad

# Tiempo mínimo que debe mantenerse un gesto para darlo por confirmado
STABLE_SECONDS = 2.0

# Índices de landmarks de los dedos (MediaPipe Hand Landmarks)
FINGER_TIPS = [8, 12, 16, 20]   # Puntas de índice, medio, anular y meñique
FINGER_PIPS = [6, 10, 14, 18]   # Articulaciones medias (PIP) de los mismos dedos

# Mano izquierda: número de dedos levantados → forma de ficha seleccionada
LEFT_HAND_SHAPES = {
    1: "Triangulo",
    2: "Circulo",
    3: "Cuadrado",
    4: "Rectangulo",
}

# Mano derecha: número de dedos levantados → color de ficha seleccionado
RIGHT_HAND_COLORS = {
    0: "Amarillo",
    1: "Rojo",
    2: "Azul",
    3: "Fucsia",
    4: "Verde",
    5: "Naranja",
}
