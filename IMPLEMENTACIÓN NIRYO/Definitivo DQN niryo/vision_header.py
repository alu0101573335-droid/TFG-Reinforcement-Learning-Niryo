"""
Punto único de conexión con el robot Niryo.

Los módulos del juego importan el objeto "robot" desde este fichero,
lo que garantiza que solo se abre una conexión al robot durante toda la ejecución.
También define los workspaces y constantes de red.


Universidad de La Laguna 
Escuela Superior de Ingeniería y Tecnología (ULL-ESIT)
Trabajo Fin de Grado
Fuente: Adaptación de las práctica de laboratorio de la asignatura "Ampliación de Sistemas Robotizados"


"""

from pyniryo import NiryoRobot, PoseObject

# Dirección IP del robot en la red local del taller
robot_ip_address = '10.10.10.10'

# Workspaces calibrados en el Vision Tool de Niryo Studio
workspace_name = "TicTacToe"    # Workspace del tablero (usado en ObservarTablero)
workspace_fichas = "TicTacTeo"  # Workspace de la mesa de fichas (usado en vision_pick)

# Conexión, calibración y configuración inicial del robot
robot = NiryoRobot(robot_ip_address)
robot.calibrate_auto()         # Calibración automática 
robot.update_tool()            # Detecta la herramienta montada
robot.set_arm_max_velocity(60) # Velocidad máxima al 60% 

print("[vision_header] Robot conectado y listo.")
