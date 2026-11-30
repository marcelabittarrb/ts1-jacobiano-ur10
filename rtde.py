import numpy as np
import rtde_control
import rtde_receive

# 1. Definir o IP e conectar às interfaces RTDE do UR10 CB3.15
ROBOT_IP = "192.168.56.102"  # Substitua pelo IP do seu robô

rtde_c = rtde_control.RTDEControlInterface(ROBOT_IP)
rtde_r = rtde_receive.RTDEReceiveInterface(ROBOT_IP)


# =========================
# Cinemática do UR10
# =========================

def matriz_dh(a, alpha, d, theta):
    """
    Matriz homogênea usando a convenção DH clássica.

    a: comprimento do elo
    alpha: torção do elo
    d: deslocamento
    theta: ângulo da junta
    """
    ct = np.cos(theta)
    st = np.sin(theta)
    ca = np.cos(alpha)
    sa = np.sin(alpha)

    return np.array([
        [ct, -st * ca,  st * sa, a * ct],
        [st,  ct * ca, -ct * sa, a * st],
        [0,        sa,       ca,      d],
        [0,         0,        0,      1]
    ], dtype=float)


def parametros_dh_ur10():
    """
    Parâmetros DH aproximados do UR10 clássico (CB3).
    Unidades em metros e radianos.
    """
    d = np.array([
        0.1273,
        0.0,
        0.0,
        0.163941,
        0.1157,
        0.0922
    ])

    a = np.array([
        0.0,
        -0.612,
        -0.5723,
        0.0,
        0.0,
        0.0
    ])

    alpha = np.array([
        np.pi / 2,
        0.0,
        0.0,
        np.pi / 2,
        -np.pi / 2,
        0.0
    ])

    return a, alpha, d


def jacobiano_geometrico_ur10(q):
    """
    Calcula o Jacobiano Geométrico 6x6 do UR10.

    As três primeiras linhas são a parte linear:
        vx, vy, vz

    As três últimas linhas são a parte angular:
        wx, wy, wz

    q deve ter 6 posições articulares, em radianos.
    """
    q = np.asarray(q, dtype=float)
    if q.shape != (6,):
        raise ValueError(f"Esperado vetor q com 6 elementos, recebido {q.shape}")

    a, alpha, d = parametros_dh_ur10()

    T = np.eye(4)

    origens = []
    eixos_z = []

    # Frame base
    origens.append(T[0:3, 3].copy())
    eixos_z.append(T[0:3, 2].copy())

    # Propagação das transformações homogêneas
    for i in range(6):
        A_i = matriz_dh(a[i], alpha[i], d[i], q[i])
        T = T @ A_i

        origens.append(T[0:3, 3].copy())
        eixos_z.append(T[0:3, 2].copy())

    origem_tcp = origens[-1]

    J = np.zeros((6, 6))

    for i in range(6):
        z_i = eixos_z[i]
        o_i = origens[i]

        # Junta revoluta:
        # Jv_i = z_i x (o_tcp - o_i)
        # Jw_i = z_i
        J[0:3, i] = np.cross(z_i, origem_tcp - o_i)
        J[3:6, i] = z_i

    return J


try:
    # 2. (Opcional) Definir posição alvo das juntas em radianos e mover
    # target_q = [0.0, -1.5708, 1.5708, -1.5708, -1.5708, 0.0]
    # print("Movendo o UR10...")
    # rtde_c.moveJ(target_q, speed=0.25, acceleration=0.25)

    # 3. Ler a posição articular atual (q em radianos) via RTDEReceiveInterface
    q_atual = rtde_r.getActualQ()
    tcp_atual = rtde_r.getActualTCPPose()

    print("Posição articular atual q (rad):")
    print(np.round(q_atual, 4))

    print("\nPose atual do TCP [x, y, z, rx, ry, rz] (m, rad):")
    print(np.round(tcp_atual, 4))

    # 4. Calcular o Jacobiano geométrico 6x6 a partir de q_atual
    J = jacobiano_geometrico_ur10(q_atual)

    print("\nMatriz Jacobiana Geométrica 6x6:")
    print(np.round(J, 4))

finally:
    # 5. Encerrar conexões com segurança
    try:
        rtde_c.stopScript()
    except Exception:
        pass
    rtde_c.disconnect()
    rtde_r.disconnect()