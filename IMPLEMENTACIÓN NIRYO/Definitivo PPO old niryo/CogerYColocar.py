"""
Módulo de pick-and-place para colocar fichas azules en el tablero.

Usa la función vision_pick de Niryo para localizar autónomamente una ficha
azul en la mesa de fichas y depositarla en la casilla elegida por el agente.


    Universidad de La Laguna 
    Escuela Superior de Ingeniería y Tecnología (ULL-ESIT)
    Trabajo Fin de Grado
    Autora: Gabriela Del Valle Perdomo Velázquez

"""

import time
from pyniryo import ObjectColor, ObjectShape

from robot_control import WORKSPACE_FICHAS

# Número máximo de intentos de vision_pick si no detecta ficha en el primer intento
MAX_INTENTOS_PICK = 5


def coger_y_colocar(robot, pos_observacion_tablero, pos_observacion_fichas, dejar_casilla, numero_casilla):
    
    """Coge una ficha azul de la mesa y la deposita en la casilla indicada.

    Secuencia de movimientos:
        1. Ir a pos_observacion_fichas y abrir la pinza.
        2. Usar vision_pick para localizar y coger una ficha azul (hasta MAX_INTENTOS_PICK intentos).
        3. Pasar por pos_observacion_tablero como punto de cruce seguro entre las dos mesas para evitar colisiones.
        4. Depositar la ficha en dejar_casilla[numero_casilla] y soltar.
        5. Volver a pos_observacion_tablero (posición de espera del robot).

    Argumentos:
        robot: Objeto NiryoRobot conectado.
        pos_observacion_tablero (PoseObject): Posición de observación del tablero (cruce seguro).
        pos_observacion_fichas (PoseObject): Posición de observación de la mesa de fichas.
        dejar_casilla (dict): Mapa {0-8: PoseObject} con las posiciones de cada casilla.
        numero_casilla (int): Índice de la casilla destino (0-8).

    """
    print(f"\n[ROBOT] Buscando ficha azul para colocar en casilla {numero_casilla}...")

    robot.move(pos_observacion_fichas)
    robot.release_with_tool()  # Asegurar que la pinza está abierta antes del pick

    # Intentos de coger ficha azul
    ficha_cogida = False
    for intento in range(1, MAX_INTENTOS_PICK + 1):
        robot.move(pos_observacion_fichas)

        # vision_pick detecta, agarra y eleva la ficha en un solo comando
        obj_found, _shape, _color = robot.vision_pick(WORKSPACE_FICHAS, 0.0, ObjectShape.ANY, ObjectColor.BLUE)

        # Si vision_pick devuelve True, significa que se ha cogido la ficha azul
        if obj_found:
            print(f"[ROBOT] Ficha azul cogida (intento {intento}).")
            ficha_cogida = True
            break
        
        # Si no se encuentra ficha azul, esperar un poco y reintenta
        print(f"[ROBOT] Intento {intento}/{MAX_INTENTOS_PICK}: sin ficha. Reintentando...")
        robot.wait(0.3)

    # Si no se ha cogido ficha azul tras los intentos, cancela el turno
    if not ficha_cogida:
        print("[ROBOT] ERROR: No se encontró ficha azul. Cancelando turno.")
        robot.move(pos_observacion_tablero)
        return

    # Posiciones intermedias (evita colisiones con los bordes)
    robot.move(pos_observacion_tablero)
    robot.move(dejar_casilla[numero_casilla])
    robot.release_with_tool()
    time.sleep(1)  # Breve pausa para asegurar que la ficha queda estable sobre la casilla
    robot.move(pos_observacion_tablero)

    print(f"[ROBOT] Ficha azul colocada en casilla {numero_casilla}.")
