#!/usr/bin/env python3
"""
Aplicação 1 — Guarda de Singularidade (UR10 + URSim via RTDE)

O robô é conduzido em linha reta (Cartesiano) até uma pose de cotovelo esticado (q3 = 0),
que é uma singularidade. Três modos de converter velocidade cartesiana em velocidade de junta:

  naive : qd = J^-1 v                              (sem proteção)
  dls   : qd = J^T (J J^T + lam^2 I)^-1 v          (pseudo-inversa amortecida)
  guard : DLS + escala s(sigma_min) do comando + parada antes da singularidade

Uso:  python app1_singularidade.py guard|dls|naive [--ip IP] [--vmax 0.08] [--tmax 40]
Saídas: logs/app1_<modo>.csv e linha em logs/resumo_app1.csv
"""
import argparse
import os
import time
import numpy as np
import pandas as pd
import rtde_control
import rtde_receive

from config import ROBOT_IP, DT, LOG_DIR
from ur10_kin import (jac, fk, pose_tcp, metricas, dls, erro_orientacao, limitar_norma)

# ---- parâmetros (calibrar olhando a tabela de sigma_min do relatório) ----
S_WARN, S_STOP = 0.08, 0.01        # limiares de sigma_min: início da redução / parada
QD_MAX = np.full(6, 1.0)           # rad/s, saturação por junta (conservadora para o teste)
KP, KR = 1.5, 1.5                  # ganhos P de posição e orientação
W_MAX = 0.3                        # rad/s, limite da velocidade angular de correção
Q_ALVO = np.array([0.0, -np.pi / 2, 0.0, -np.pi / 2, -np.pi / 2, 0.0])   # cotovelo esticado (q3=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("modo", choices=["naive", "dls", "guard"])
    ap.add_argument("--ip", default=ROBOT_IP)
    ap.add_argument("--q3-ini", type=float, default=1.2, help="q3 inicial (rad)")
    ap.add_argument("--vmax", type=float, default=0.08, help="velocidade cartesiana máx (m/s)")
    ap.add_argument("--tmax", type=float, default=40.0, help="tempo máximo (s)")
    args = ap.parse_args()
    os.makedirs(LOG_DIR, exist_ok=True)

    rtde_c = rtde_control.RTDEControlInterface(args.ip)
    rtde_r = rtde_receive.RTDEReceiveInterface(args.ip)

    q_ini = [0.0, -np.pi / 2, args.q3_ini, -np.pi / 2, -np.pi / 2, 0.0]
    log, motivo = [], "timeout"
    try:
        print(f"[App1] modo={args.modo}  indo para a pose inicial {np.round(q_ini, 3)}")
        rtde_c.moveJ(q_ini, 0.5, 0.5)
        time.sleep(0.5)

        rotvec_alvo = np.array(rtde_r.getActualTCPPose())[3:]     # mantém a orientação inicial
        p_alvo = fk(Q_ALVO)[:3, 3]                                # posição do TCP em q3 = 0
        print(f"[App1] alvo (singular, q3=0): p={np.round(p_alvo, 3)} m")

        t_ini, k = time.time(), 0
        while True:
            t0 = rtde_c.initPeriod()
            q = np.array(rtde_r.getActualQ())
            pose = np.array(rtde_r.getActualTCPPose())
            J = jac(q)
            m = metricas(J)

            # 1) comando cartesiano desejado (referencial da base)
            e_p = p_alvo - pose[:3]
            e_r = erro_orientacao(pose[3:], rotvec_alvo)
            v = np.hstack([limitar_norma(KP * e_p, args.vmax), limitar_norma(KR * e_r, W_MAX)])

            # 2) escala de segurança por sigma_min (apenas no modo guard)
            if args.modo == "guard":
                s = float(np.clip((m["s_min"] - S_STOP) / (S_WARN - S_STOP), 0.0, 1.0))
            else:
                s = 1.0
            v_cmd = s * v

            # 3) inversão: J^-1 (naive) ou DLS
            if args.modo == "naive":
                try:
                    qd_raw, lam2 = np.linalg.solve(J, v_cmd), 0.0
                except np.linalg.LinAlgError:
                    qd_raw, lam2 = np.zeros(6), np.nan
            else:
                qd_raw, lam2 = dls(J, v_cmd, m["s_min"])

            # 4) saturação por junta e envio
            qd = np.clip(qd_raw, -QD_MAX, QD_MAX)
            rtde_c.speedJ(qd.tolist(), 2.0, DT)

            t = time.time() - t_ini
            err_pos = float(np.linalg.norm(e_p))
            log.append(dict(
                t=t, **{f"q{i+1}": q[i] for i in range(6)},
                **{f"qd_raw{i+1}": qd_raw[i] for i in range(6)},
                **{f"qd{i+1}": qd[i] for i in range(6)},
                w=m["w"], s_min=m["s_min"], kappa=m["kappa"], scale=s, lam2=lam2,
                err_pos=err_pos, err_track=float(np.linalg.norm(J @ qd - v_cmd)),
                px=pose[0], py=pose[1], pz=pose[2]))

            if k % 10 == 0:
                print(f"t={t:5.2f}s  σmin={m['s_min']:.4f}  κ={m['kappa']:9.1f}  s={s:4.2f}  "
                      f"λ²={lam2:.4f}  max|q̇_bruto|={np.abs(qd_raw).max():7.2f} rad/s  "
                      f"erro={err_pos:.3f} m")
            k += 1

            # 5) condições de parada
            if rtde_r.isProtectiveStopped():
                motivo = "protective_stop"; break
            if args.modo == "guard" and s <= 0.02:
                motivo = "guard_stop (parada preventiva)"; break
            if err_pos < 1e-3:
                motivo = "alvo_alcancado"; break
            if t > args.tmax:
                motivo = "timeout"; break
            rtde_c.waitPeriod(t0)
    finally:
        try:
            rtde_c.speedStop()
            rtde_c.stopScript()
        except Exception:
            pass
        rtde_c.disconnect()
        rtde_r.disconnect()

    if not log:
        return
    df = pd.DataFrame(log)
    df.to_csv(os.path.join(LOG_DIR, f"app1_{args.modo}.csv"), index=False)
    qd_raw_max = df[[f"qd_raw{i+1}" for i in range(6)]].abs().max().max()
    resumo = dict(modo=args.modo, motivo=motivo, t_final=round(float(df.t.iloc[-1]), 2),
                  sigma_min_minimo=float(df.s_min.min()), kappa_max=float(df.kappa.max()),
                  qd_bruto_max=float(qd_raw_max), erro_final_m=float(df.err_pos.iloc[-1]))
    arq = os.path.join(LOG_DIR, "resumo_app1.csv")
    antigo = pd.read_csv(arq) if os.path.exists(arq) else pd.DataFrame()
    antigo = antigo[antigo.get("modo", pd.Series(dtype=str)) != args.modo] if len(antigo) else antigo
    pd.concat([antigo, pd.DataFrame([resumo])]).to_csv(arq, index=False)
    print("\n[App1] RESUMO:", resumo)


if __name__ == "__main__":
    main()
