#!/usr/bin/env python3
"""
Valida o modelo cinemático:
  (a) Jacobiano vs. derivada numérica da cinemática direta (linear e angular) -- offline;
  (b) FK vs. getActualTCPPose() do URSim em várias poses (se --offline não for usado).

Uso:  python teste_cinematica.py [--offline] [--ip IP]
"""
import argparse
import os
import time
import numpy as np
from scipy.spatial.transform import Rotation as R

from config import ROBOT_IP, LOG_DIR
import ur10_kin as K

POSES = [
    [0.0, -1.5708, 1.5708, -1.5708, -1.5708, 0.0],
    [0.3, -1.2, 1.4, -1.5, -1.57, 0.2],
    [-0.6, -1.8, 2.0, -1.2, -1.4, 0.5],
    [1.0, -1.0, 0.8, -1.0, -1.2, -0.7],
]


def jac_numerico(q, eps=1e-6):
    """Jacobiano numérico: linear por diferença de posição; angular por vee(dR R^T)."""
    Jn = np.zeros((6, 6))
    for i in range(6):
        dq = np.zeros(6); dq[i] = eps
        Tp, Tm = K.fk(q + dq), K.fk(q - dq)
        Jn[:3, i] = (Tp[:3, 3] - Tm[:3, 3]) / (2 * eps)
        dR = (Tp[:3, :3] - Tm[:3, :3]) / (2 * eps)
        S = dR @ K.fk(q)[:3, :3].T
        Jn[3:, i] = [S[2, 1], S[0, 2], S[1, 0]]
    return Jn


def teste_jacobiano():
    linhas, pior = [], 0.0
    for q in POSES:
        q = np.array(q)
        e = np.abs(K.jac(q) - jac_numerico(q)).max()
        pior = max(pior, e)
        linhas.append(f"q={np.round(q, 2)}  erro max |J - J_num| = {e:.2e}")
    return linhas, pior


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--ip", default=ROBOT_IP)
    args = ap.parse_args()
    os.makedirs(LOG_DIR, exist_ok=True)
    saida = ["=== (a) Jacobiano analítico vs numérico ==="]
    l, pior = teste_jacobiano()
    saida += l + [f"Pior erro: {pior:.2e}  ->  {'OK' if pior < 1e-6 else 'FALHOU'}"]

    if not args.offline:
        import rtde_control, rtde_receive
        c, r = rtde_control.RTDEControlInterface(args.ip), rtde_receive.RTDEReceiveInterface(args.ip)
        saida.append("\n=== (b) FK vs getActualTCPPose (URSim) ===")
        try:
            for qp in POSES:
                c.moveJ(qp, 0.5, 0.5); time.sleep(1.0)
                q = np.array(r.getActualQ()); pose = np.array(r.getActualTCPPose())
                pm = K.pose_tcp(q)
                e_pos = np.linalg.norm(pm[:3] - pose[:3]) * 1000
                e_ang = np.degrees(np.linalg.norm(
                    (R.from_rotvec(pm[3:]) * R.from_rotvec(pose[3:]).inv()).as_rotvec()))
                saida.append(f"q={np.round(q, 2)}  erro pos = {e_pos:.3f} mm  erro orient = {e_ang:.3f} deg")
                if e_pos > 1.0:
                    saida.append("  -> erro > 1 mm: verifique TCP = 0 no URSim ou tente UR_BASE_FLIP=1")
        finally:
            try:
                c.stopScript()
            except Exception:
                pass
            c.disconnect(); r.disconnect()
    texto = "\n".join(saida)
    print(texto)
    with open(os.path.join(LOG_DIR, "teste_cinematica.txt"), "w") as f:
        f.write(texto + "\n")


if __name__ == "__main__":
    main()
