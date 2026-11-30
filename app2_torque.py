#!/usr/bin/env python3
"""
Aplicação 2 — Guarda de Torque por Postura (UR10 + URSim via RTDE)

A tarefa exige que o TCP exerça uma força F_REQ (ex.: pressionar 160 N para baixo).
Pela dualidade do Jacobiano, isso exige  tau = J^T F_REQ  nas juntas. O robô percorre uma
linha reta que muda a postura (cotovelo carregando mais braço de alavanca); a velocidade é
reduzida quando a utilização u_i = |tau_i| / (FATOR * TAU_MAX_i) passa de U_WARN e o robô pára
em U_STOP. Depois, opcionalmente, recua pelo mesmo caminho até uma postura com folga.

A força é VIRTUAL (o robô não empurra nada): o algoritmo estima o torque que seria exigido.

Uso:  python app2_torque.py guard|observe [--fz 160] [--ip IP]
  guard   : aplica a proteção (reduz e pára)
  observe : percorre todo o trajeto SEM proteção, só registrando (referência p/ comparação)
Saídas: logs/app2_<modo>.csv
"""
import argparse
import os
import time
import numpy as np
import pandas as pd
import rtde_control
import rtde_receive

from config import ROBOT_IP, DT, LOG_DIR
from ur10_kin import (jac, fk, torques_estaticos, capacidade_direcional,
                      erro_orientacao, limitar_norma)

# ---- parâmetros do modelo de segurança ----
# Valores de referência por tamanho de junta (N·m). CONFIRME no datasheet do seu modelo.
TAU_MAX = np.array([330.0, 330.0, 150.0, 54.0, 54.0, 54.0])
FATOR = 0.8                          # margem sobre o nominal
U_WARN, U_STOP = 0.70, 0.88          # utilização que inicia a redução / pára
KP, KR, W_MAX = 1.5, 1.5, 0.3

# trajeto: ferramenta apontando para baixo; cotovelo recolhido -> estendido
def q_tool_down(q2, q3):
    return np.array([0.0, q2, q3, -np.pi / 2 - q2 - q3, -np.pi / 2, 0.0])


Q_INI = q_tool_down(-1.57, 2.6)
Q_FIM = q_tool_down(-1.57, 1.8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("modo", choices=["guard", "observe"])
    ap.add_argument("--ip", default=ROBOT_IP)
    ap.add_argument("--fz", type=float, default=160.0, help="força exigida p/ baixo (N)")
    ap.add_argument("--vmax", type=float, default=0.08)
    ap.add_argument("--tmax", type=float, default=60.0)
    ap.add_argument("--sem-recuo", action="store_true", help="não executa a fase de recuo")
    args = ap.parse_args()
    os.makedirs(LOG_DIR, exist_ok=True)

    F_REQ = np.array([0.0, 0.0, -args.fz, 0.0, 0.0, 0.0])   # TCP pressiona para baixo
    tau_lim = FATOR * TAU_MAX
    p_ini, p_fim = fk(Q_INI)[:3, 3], fk(Q_FIM)[:3, 3]

    rtde_c = rtde_control.RTDEControlInterface(args.ip)
    rtde_r = rtde_receive.RTDEReceiveInterface(args.ip)
    log, motivo, fase = [], "timeout", "ida"
    try:
        print(f"[App2] modo={args.modo}  F_REQ={args.fz:.0f} N  p_ini={np.round(p_ini, 3)}  p_fim={np.round(p_fim, 3)}")
        rtde_c.moveJ(Q_INI.tolist(), 0.5, 0.5)
        time.sleep(0.5)
        rotvec_alvo = np.array(rtde_r.getActualTCPPose())[3:]

        t_ini, k, alvo = time.time(), 0, p_fim
        while True:
            t0 = rtde_c.initPeriod()
            q = np.array(rtde_r.getActualQ())
            pose = np.array(rtde_r.getActualTCPPose())
            J = jac(q)

            tau = torques_estaticos(J, F_REQ)                   # tau = J^T F
            u = np.abs(tau) / tau_lim                           # utilização por junta
            u_max, j_crit = float(u.max()), int(u.argmax())
            f_baixo, j_lim = capacidade_direcional(J, [0, 0, -1], tau_lim)

            # escala de velocidade: 1 abaixo de U_WARN, 0 em U_STOP (só no modo guard)
            if args.modo == "guard" and fase == "ida":
                s = float(np.clip((U_STOP - u_max) / (U_STOP - U_WARN), 0.0, 1.0))
            else:
                s = 1.0

            e_p = alvo - pose[:3]
            e_r = erro_orientacao(pose[3:], rotvec_alvo)
            v = np.hstack([limitar_norma(KP * e_p, args.vmax), limitar_norma(KR * e_r, W_MAX)])
            rtde_c.speedL((s * v).tolist(), 0.5, DT)

            t = time.time() - t_ini
            log.append(dict(t=t, fase=fase, **{f"q{i+1}": q[i] for i in range(6)},
                            **{f"tau{i+1}": tau[i] for i in range(6)},
                            **{f"u{i+1}": u[i] for i in range(6)},
                            u_max=u_max, junta_critica=j_crit + 1,
                            f_max_baixo=f_baixo, junta_limitante=j_lim + 1, scale=s,
                            px=pose[0], py=pose[1], pz=pose[2],
                            dist_fim=float(np.linalg.norm(p_fim - pose[:3]))))
            if k % 10 == 0:
                print(f"[{fase}] t={t:5.2f}s  u_max={u_max:4.2f} (junta {j_crit+1})  "
                      f"τ_cotovelo={tau[2]:7.1f} N·m  F_max(-z)={f_baixo:6.1f} N  s={s:4.2f}")
            k += 1

            if rtde_r.isProtectiveStopped():
                motivo = "protective_stop"; break
            if t > args.tmax:
                break
            if fase == "ida":
                if args.modo == "guard" and s <= 0.02:
                    motivo = "guard_stop (limite de torque iminente)"
                    if args.sem_recuo:
                        break
                    fase, alvo = "recuo", p_ini
                    print("[App2] parada preventiva; recuando para postura com folga de torque...")
                elif np.linalg.norm(e_p) < 1e-3:
                    motivo = "fim_do_trajeto"; break
            else:  # recuo
                if u_max < U_WARN * 0.95 or np.linalg.norm(e_p) < 1e-3:
                    motivo += " -> recuo concluido"; break
            rtde_c.waitPeriod(t0)
    finally:
        try:
            rtde_c.speedStop()
            rtde_c.stopScript()
        except Exception:
            pass
        rtde_c.disconnect()
        rtde_r.disconnect()

    if log:
        df = pd.DataFrame(log)
        df.to_csv(os.path.join(LOG_DIR, f"app2_{args.modo}.csv"), index=False)
        print(f"\n[App2] RESUMO: motivo={motivo}  u_max máximo={df.u_max.max():.2f}  "
              f"t_final={df.t.iloc[-1]:.1f}s")


if __name__ == "__main__":
    main()
