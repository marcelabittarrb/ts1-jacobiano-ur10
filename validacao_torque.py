#!/usr/bin/env python3
"""
Validação experimental de tau = J^T F no URSim usando payload conhecido.

Em cada pose parada: lê getTargetMoment() com payload 0, aplica setPayload(m, [0,0,0]),
lê de novo e compara  delta_tau = tau1 - tau0  com  J^T [0, 0, m*g, 0, 0, 0]
(o TCP sustenta o peso => força sobre o ambiente = +m*g em z).
Saída: logs/validacao_torque.csv  (e tabela no terminal).
"""
import argparse
import os
import time
import numpy as np
import pandas as pd
import rtde_control
import rtde_receive

from config import ROBOT_IP, LOG_DIR, G
from ur10_kin import jac, torques_estaticos

POSES = [
    [0.0, -1.5708, 1.5708, -1.5708, -1.5708, 0.0],
    [0.0, -1.2, 1.0, -1.37, -1.5708, 0.0],
    [0.3, -1.6, 2.0, -1.97, -1.5708, 0.0],
    [-0.4, -1.4, 1.4, -1.57, -1.5708, 0.0],
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", default=ROBOT_IP)
    ap.add_argument("--massa", type=float, default=5.0, help="payload de teste (kg)")
    ap.add_argument("--espera", type=float, default=2.0, help="tempo de estabilização (s)")
    args = ap.parse_args()
    os.makedirs(LOG_DIR, exist_ok=True)

    rtde_c = rtde_control.RTDEControlInterface(args.ip)
    rtde_r = rtde_receive.RTDEReceiveInterface(args.ip)
    linhas = []
    try:
        for n, qp in enumerate(POSES, 1):
            rtde_c.setPayload(0.0, [0.0, 0.0, 0.0])
            rtde_c.moveJ(qp, 0.5, 0.5)
            time.sleep(args.espera)
            tau0 = np.array(rtde_r.getTargetMoment())
            rtde_c.setPayload(args.massa, [0.0, 0.0, 0.0])
            time.sleep(args.espera)
            tau1 = np.array(rtde_r.getTargetMoment())
            q = np.array(rtde_r.getActualQ())
            prev = torques_estaticos(jac(q), [0, 0, args.massa * G, 0, 0, 0])
            med = tau1 - tau0
            for j in range(6):
                linhas.append(dict(pose=n, junta=j + 1, previsto=prev[j], medido=med[j],
                                   erro=med[j] - prev[j]))
            print(f"\nPose {n}: q={np.round(q, 3)}")
            print("  previsto (J^T F):", np.round(prev, 2))
            print("  medido  (Δτ)    :", np.round(med, 2))
    finally:
        try:
            rtde_c.setPayload(0.0, [0.0, 0.0, 0.0])   # restaura payload zero
            rtde_c.stopScript()
        except Exception:
            pass
        rtde_c.disconnect()
        rtde_r.disconnect()
    df = pd.DataFrame(linhas)
    df.to_csv(os.path.join(LOG_DIR, "validacao_torque.csv"), index=False)
    print("\nErro absoluto máximo (N·m):", df.erro.abs().max().round(3))
    print("Se os sinais vierem opostos, é convenção de sinal das juntas: valide a magnitude.")


if __name__ == "__main__":
    main()
