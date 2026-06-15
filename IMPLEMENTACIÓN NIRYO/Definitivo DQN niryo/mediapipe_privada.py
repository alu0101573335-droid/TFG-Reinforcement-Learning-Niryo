"""
Detección de gestos con MediaPipe usando la cámara integrada del robot Niryo.

Captura imágenes a través de robot.get_img_compressed() y las analiza con el
HandLandmarker de MediaPipe Tasks para contar dedos levantados y clasificar gestos.

Funciones propias:
    esperar_puno_cerrado(landmarker)  --> bool
        Bloquea hasta que el humano cierre el puño (0 dedos) durante 2 s.
        Señal de "he terminado mi turno".

    elegir_quien_empieza(landmarker)  --> "robot" | "humano"
        Muestra la cámara y espera el gesto de la mano izquierda:
            1 dedo --> empieza el robot
            2 dedos --> empieza el humano

            
    Universidad de La Laguna 
    Escuela Superior de Ingeniería y Tecnología (ULL-ESIT)
    Trabajo Fin de Grado
    Autora: Gabriela Del Valle Perdomo Velázquez
            
"""

import time

import mediapipe as mp
import numpy as np
import cv2

from robot_control import robot
from config import (
    FINGER_TIPS, FINGER_PIPS,
    mp_hands, mp_drawing, mp_drawing_styles,
    MARGIN, FONT_SIZE, FONT_THICKNESS, HANDEDNESS_TEXT_COLOR,
)

# Duración mínima que debe mantenerse cada gesto para confirmarlo
FIST_SECONDS = 2.0      # Segundos para confirmar el puño de fin de turno
GESTURE_SECONDS = 2.0   # Segundos para confirmar la elección de quién empieza
FIST_TIMEOUT = 120.0    # Tiempo máximo de espera antes de continuar automáticamente


def _descomprimir_imagen(img_compressed):
    """Convierte bytes JPEG comprimidos a un array BGR de OpenCV.

    np.fromstring fue eliminado en NumPy >= 1.24 por lo que se usa frombuffer en su lugar.

    Argumentos:
        img_compressed (bytes): Imagen comprimida devuelta por robot.get_img_compressed().

    Retorna:
        numpy.ndarray: Imagen en formato BGR (H, W, 3).
    """
    img_array = np.frombuffer(img_compressed, dtype=np.uint8)
    return cv2.imdecode(img_array, cv2.IMREAD_COLOR)  # pylint: disable=no-member


def count_fingers(hand_landmarks, label):
    """Cuenta los dedos levantados de una mano detectada.

    El pulgar usa el eje X para determinar si está extendido (difiere entre manos).
    Los otros cuatro dedos comparan la punta (TIP) con la articulación media (PIP)
    en el eje Y según la vista seleccionada.

    Argumentos:
        hand_landmarks (list): Lista de 21 NormalizedLandmark de MediaPipe.
        label (str): "Left" o "Right" .

    Retorna:
        int: Número de dedos levantados (0-5).
    """
    lm = hand_landmarks # Guarda los landmarks de la mano detectada
    count = 0           # Inicializa el contador de dedos levantados

    # Pulgar: extendido si la punta está a la derecha del nudillo (mano derecha) o a la izquierda (izquierda)
    if label == "Right":
        if lm[4].x > lm[3].x: # Si la punta del pulgar (landmark 4) está a la derecha del nudillo (landmark 3), el pulgar está levantado
            count += 1
    else:
        if lm[4].x < lm[3].x: # Si la punta del pulgar (landmark 4) está a la izquierda del nudillo (landmark 3), el pulgar está levantado (caso de la mano izquierda)
            count += 1

    # Dedos índice, medio, anular y meñique: punta más arriba que la articulación PIP
    for tip, pip in zip(FINGER_TIPS, FINGER_PIPS):
        if lm[tip].y > lm[pip].y:
            count += 1

    return count


def capturar_y_detectar(landmarker):
    """Captura una imagen de la cámara del robot y detecta manos con MediaPipe.

    Argumentos:
        landmarker: Instancia de HandLandmarker de MediaPipe Tasks.

    Retorna:
        tuple: (img_anotada, detection_result)
            img_anotada (numpy.ndarray): Imagen RGB con los landmarks dibujados.
            detection_result: Resultado de HandLandmarker (None si no hay manos).
    """
    img_compressed = robot.get_img_compressed()
    img = _descomprimir_imagen(img_compressed)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # pylint: disable=no-member

    # MediaPipe Tasks requiere su propio tipo de imagen
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
    detection_result = landmarker.detect(mp_img)                       # Detecta las manos en la imagen y devuelve los landmarks y la clasificación de la mano (izquierda/derecha)
    
    # Si se detectaron manos, dibuja los landmarks sobre la imagen

    if detection_result is not None: 
        img_anotada = draw_landmarks_on_image(mp_img.numpy_view(), detection_result) 
    else:
        img_anotada = mp_img.numpy_view().copy()

    return img_anotada, detection_result


def draw_landmarks_on_image(rgb_image, detection_result):
    """Dibuja los landmarks de las manos detectadas sobre la imagen.

    Argumentos:
        rgb_image (numpy.ndarray): Imagen original en formato RGB.
        detection_result: Resultado de HandLandmarker con hand_landmarks y handedness.

    Retorna:
        numpy.ndarray: Imagen anotada con esqueleto de la mano y conteo de dedos.
    """
    annotated_image = np.copy(rgb_image)
    for hand_landmarks, handedness in zip(detection_result.hand_landmarks,
                                          detection_result.handedness):
        mp_drawing.draw_landmarks(
            annotated_image, hand_landmarks, mp_hands.HAND_CONNECTIONS,
            mp_drawing_styles.get_default_hand_landmarks_style(),
            mp_drawing_styles.get_default_hand_connections_style(),
        )

        height, width, _ = annotated_image.shape
        x_coords = [lm.x for lm in hand_landmarks]
        y_coords = [lm.y for lm in hand_landmarks]
        text_x = int(min(x_coords) * width)
        text_y = int(min(y_coords) * height) - MARGIN
        label = handedness[0].category_name
        dedos = count_fingers(hand_landmarks, label)

        cv2.putText(annotated_image, f"{label}: {dedos}",            # pylint: disable=no-member
                    (text_x, text_y), cv2.FONT_HERSHEY_DUPLEX,       # pylint: disable=no-member
                    FONT_SIZE, HANDEDNESS_TEXT_COLOR, FONT_THICKNESS,
                    cv2.LINE_AA)                                      # pylint: disable=no-member

    return annotated_image


def _draw_progress_bar(image, elapsed, total_seconds):
    """Dibuja una barra de progreso en la parte inferior de la imagen.

    Argumentos:
        image (numpy.ndarray): Imagen sobre la que dibujar.
        elapsed (float): Tiempo transcurrido en segundos.
        total_seconds (float): Tiempo total requerido.
    """
    h, w = image.shape[:2] # Obtener las dimensiones actuales de la imagen (alto y ancho)

    # Calcular el ancho de la barra de progreso en píxeles.
    # Usamos min() para limitar el progreso al 100% (1.0).
    # Multiplicamos por (w - 20) para dejar un margen de 10px a cada lado.

    bar = int(min(elapsed / total_seconds, 1.0) * (w - 20))

    # Dibujar el fondo de la barra (color gris oscuro)
    # Coordenadas: desde x=10 hasta x=(w-10), en la parte inferior (h-22 a h-8)
    cv2.rectangle(image, (10, h - 22), (w - 10, h - 8), (60, 60, 60), -1)   # pylint: disable=no-member

    # Dibujar la porción completada de la barra (color verde)
    # Se dibuja encima del fondo gris, usando la variable 'bar' calculada
    cv2.rectangle(image, (10, h - 22), (10 + bar, h - 8), (0, 210, 0), -1)  # pylint: disable=no-member

    # Calcular el tiempo restante
    # Usamos max() para evitar que el tiempo muestre números negativos
    restante = max(0.0, total_seconds - elapsed)

    # Escribir el texto con el tiempo restante a la derecha de la barra
    cv2.putText(image, f"{restante:.1f}s", (w - 45, h - 10),           # pylint: disable=no-member
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)    # pylint: disable=no-member


def esperar_puno_cerrado(landmarker):
    """Espera hasta que el humano mantenga el puño cerrado durante FIST_SECONDS.

    Muestra la cámara en tiempo real con una barra de progreso. El humano usa
    esta señal para indicar que ha terminado de colocar su ficha en el tablero.

    Argumentos:
        landmarker: Instancia de HandLandmarker de MediaPipe Tasks.

    Retorna:
        bool: True si el puño fue confirmado, False si se superó FIST_TIMEOUT.
    """
    print("[MEDIAPIPE] Esperando señal de fin de turno (puño cerrado 2s)")

    # Variables de estado para el control del tiempo
    tiempo_inicio_puno = None                       # Registrará cuándo el usuario empieza a cerrar el puño
    tiempo_inicio_espera = time.time()              # Controla el timeout global de la función


    # Bucle principal de captura y detección
    while True:

        # Si el usuario tarda demasiado en hacer el gesto, abortamos para no bloquear el programa
        if time.time() - tiempo_inicio_espera > FIST_TIMEOUT:
            print("[MEDIAPIPE] Tiempo agotado. Continuando sin confirmación.")
            return False

        #Capturar frame de la cámara y procesar los landmarks de la mano
        img_anotada, detection_result = capturar_y_detectar(landmarker)

        #Evaluar si hay un puño en el frame actual
        puno_detectado = False

        if detection_result and detection_result.hand_landmarks:

            # Iteramos sobre todas las manos detectadas en la imagen
            for hand_lm, handedness in zip(detection_result.hand_landmarks, detection_result.handedness):
                # Si la función count_fingers devuelve 0, significa que la mano está cerrada
                if count_fingers(hand_lm, handedness[0].category_name) == 0:
                    puno_detectado = True
                    break

        # Lógica de acumulación de tiempo
        if puno_detectado:

            # Si es el primer frame donde detectamos el puño, iniciamos el cronómetro
            if tiempo_inicio_puno is None:
                tiempo_inicio_puno = time.time()

            #Calculamos cuánto tiempo lleva el puño cerrado de forma continua
            elapsed = time.time() - tiempo_inicio_puno

            h, w = img_anotada.shape[:2]
            cv2.rectangle(img_anotada, (0, 0), (w, 70), (30, 30, 30), -1)            # pylint: disable=no-member
            cv2.putText(img_anotada, "Cierra la mano para confirmar",                 # pylint: disable=no-member
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2) # pylint: disable=no-member
            cv2.putText(img_anotada, f"Mantenlo {FIST_SECONDS:.0f}s",                # pylint: disable=no-member
                        (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 220), 2)   # pylint: disable=no-member
            
            # Llamamos a la función auxiliar para dibujar la barra de progreso inferior
            _draw_progress_bar(img_anotada, elapsed, FIST_SECONDS)

            #Comprobar si se ha alcanzado el tiempo objetivo 
            if elapsed >= FIST_SECONDS:
                print("[MEDIAPIPE] Puño confirmado. Fin de turno del humano.")
                cv2.destroyAllWindows()   # pylint: disable=no-member
                print("[MEDIAPIPE] Retira la mano del tablero.")

                # Pausa breve para dar tiempo al usuario a retirar la mano antes de que se analice la imagen
                time.sleep(1.5)
                return True
        else:
            # Si en algún frame se deja de detectar el puño, reseteamos el cronómetro.
            # Esto obliga al usuario a mantenerlo cerrado de forma continua.
            tiempo_inicio_puno = None  

        cv2.imshow("Fin de turno - cierra la mano para confirmar", img_anotada)  # pylint: disable=no-member

        # Si el usuario presiona la tecla 'q', se fuerza la salida del bucle
        if cv2.waitKey(1) & 0xFF == ord('q'):  # pylint: disable=no-member
            cv2.destroyAllWindows()             # pylint: disable=no-member
            return False


def elegir_quien_empieza(landmarker):
    """Detecta el gesto de elección de turno con la mano izquierda.

    El humano muestra la mano izquierda con:
        1 dedo  --> empieza el robot
        2 dedos --> empieza el humano

    El gesto debe mantenerse GESTURE_SECONDS segundos para confirmarse.
    Si se supera FIST_TIMEOUT sin gesto, el robot empieza por defecto.

    Argumentos:
        landmarker: Instancia de HandLandmarker de MediaPipe Tasks.

    Retorna:
        str: "robot" o "humano".
    """
    print("[MEDIAPIPE] Elige quién empieza: 1 dedo = Robot, 2 dedos = Tú (mano izquierda)")

    # Variables de estado para rastrear la decisión y el tiempo
    deteccion_actual = None    # Gesto que se está manteniendo de forma continua ("robot" o "humano")
    tiempo_inicio_gesto = None # Cuándo empezó a mantenerse el gesto actual
    tiempo_inicio_espera = time.time() # Control del timeout global

    # Bucle principal de captura de video
    while True:
        # Comprobar tiempo agotado global
        # Si el usuario no se decide a tiempo, asume que empieza el robot por defecto
        if time.time() - tiempo_inicio_espera > FIST_TIMEOUT:
            print("[MEDIAPIPE] Tiempo agotado. El robot empieza por defecto.")
            cv2.destroyAllWindows()  # pylint: disable=no-member
            return 'robot'

        # Capturar frame y procesar la detección de manos
        img_anotada, detection_result = capturar_y_detectar(landmarker)

        # Evaluar el gesto en el frame actual (independiente del estado guardado)
        gesto_frame = None
        if detection_result and detection_result.hand_landmarks:
            for hand_lm, handedness in zip(detection_result.hand_landmarks,
                                           detection_result.handedness):
                # Solo evaluamos la mano izquierda para esta acción
                if handedness[0].category_name == "Left":
                    dedos = count_fingers(hand_lm, "Left")
                    # Mapear el número de dedos a la decisión correspondiente
                    if dedos == 1:
                        gesto_frame = 'robot'
                    elif dedos == 2:
                        gesto_frame = 'humano'
                    break # Solo nos importa la primera mano izquierda válida encontrada

        #Cambio de decisión
        # Si el gesto detectado ahora es distinto al que estábamos rastreando.
        if gesto_frame != deteccion_actual:
            deteccion_actual = gesto_frame # Actualizamos el estado al nuevo gesto
            # Si hay un gesto válido, empezamos a contar el tiempo pero si no, lo anulamos
            tiempo_inicio_gesto = time.time() if gesto_frame is not None else None

        # Dibujar la Interfaz de Usuario Base
        h, w = img_anotada.shape[:2]
        
        # Fondo oscuro superior para mejorar la legibilidad del texto
        cv2.rectangle(img_anotada, (0, 0), (w, 75), (30, 30, 30), -1)              # pylint: disable=no-member
        
        # Instrucciones estáticas
        cv2.putText(img_anotada, "Mano IZQ: 1 dedo=Robot  2 dedos=Tu",             # pylint: disable=no-member
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)   # pylint: disable=no-member

        # Dibujar UI dinámica y comprobar condición de éxito
        if deteccion_actual:
            # Seleccionamos color: Verde para el humano, Azul claro para el robot
            label_color = (100, 255, 100) if deteccion_actual == 'humano' else (100, 200, 255)
            
            # Mostrar qué decisión se está evaluando actualmente
            cv2.putText(img_anotada,                                               # pylint: disable=no-member
                        f"Detectado: Empieza el {deteccion_actual.upper()}",
                        (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, label_color, 2)
            
            # Calcular tiempo transcurrido con la decisión actual y dibujar la barra
            elapsed = time.time() - tiempo_inicio_gesto
            _draw_progress_bar(img_anotada, elapsed, GESTURE_SECONDS)

            # Si se ha mantenido el tiempo requerido, confirmar y salir
            if elapsed >= GESTURE_SECONDS:
                print(f"[MEDIAPIPE] Confirmado: empieza el {deteccion_actual.upper()}.")
                cv2.destroyAllWindows()  # pylint: disable=no-member
                print("[MEDIAPIPE] Retira la mano del tablero.")
                time.sleep(1.5) # Pausa breve para esperar a que retire la mano del tablero
                return deteccion_actual
        else:
            # Si no se detecta ni 1 ni 2 dedos, mostrar estado de espera
            cv2.putText(img_anotada, "Esperando gesto.",                              # pylint: disable=no-member
                        (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1)  # pylint: disable=no-member

        # Renderizar ventana y control de salida manual
        cv2.imshow("¿Quién empieza? 1 dedo=Robot  2 dedos=Tu", img_anotada)  # pylint: disable=no-member
        
        # Si el usuario cancela con 'q', el sistema asume que el robot empieza por defecto
        if cv2.waitKey(1) & 0xFF == ord('q'):  # pylint: disable=no-member
            cv2.destroyAllWindows()             # pylint: disable=no-member
            return 'robot'