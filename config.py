"""Configuração central do projeto TS1 (UR10 + URSim + RTDE)."""
import os
import numpy as np

# IP do URSim. Pode ser trocado sem editar o código:  export UR_IP=192.168.56.101
ROBOT_IP = os.environ.get("UR_IP", "192.168.56.102")

FREQ = 125.0            # Hz: frequência de controle do CB3
DT = 1.0 / FREQ         # s

LOG_DIR = "logs"
FIG_DIR = "figs"

# Pose "home" do UR10 (rad)
Q_HOME = [0.0, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0.0]

# Gravidade (m/s^2) usada na validação de tau = J^T F com payload
G = 9.81
