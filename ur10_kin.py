"""
Cinemática do UR10 (CB3) e ferramentas baseadas no Jacobiano geométrico.

Convenções
----------
* Jacobiano 6x6 escrito no referencial da BASE:  [v; w] = J(q) @ qd
  (linhas 0-2: velocidade linear do TCP; linhas 3-5: velocidade angular).
* Forças: F = [Fx, Fy, Fz, Mx, My, Mz] é a força/momento que o TCP EXERCE no ambiente.
  Estática: tau = J^T F  (torques que os motores precisam gerar).
* O Jacobiano refere-se ao ponto do FLANGE (tool0). Mantenha TCP = 0 no URSim.
"""
import os
import numpy as np
from scipy.spatial.transform import Rotation as R

# Se, ao validar com teste_cinematica.py, x e y vierem com sinal trocado, use UR_BASE_FLIP=1
BASE_FLIP = os.environ.get("UR_BASE_FLIP", "0") == "1"
_RFLIP = np.diag([-1.0, -1.0, 1.0])


# ------------------------- Parâmetros e DH -------------------------
def matriz_dh(a, alpha, d, theta):
    """Matriz homogênea 4x4 (DH clássica)."""
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([
        [ct, -st * ca,  st * sa, a * ct],
        [st,  ct * ca, -ct * sa, a * st],
        [0.0,      sa,       ca,      d],
        [0.0,     0.0,      0.0,    1.0]])


def parametros_dh_ur10():
    """Parâmetros DH do UR10 CB3 (m, rad)."""
    d = np.array([0.1273, 0.0, 0.0, 0.163941, 0.1157, 0.0922])
    a = np.array([0.0, -0.612, -0.5723, 0.0, 0.0, 0.0])
    alpha = np.array([np.pi / 2, 0.0, 0.0, np.pi / 2, -np.pi / 2, 0.0])
    return a, alpha, d


def _quadros(q):
    """Devolve (origens, eixos_z, T_final) de todos os quadros DH."""
    q = np.asarray(q, dtype=float)
    if q.shape != (6,):
        raise ValueError(f"Esperado q com 6 elementos, recebido {q.shape}")
    a, alpha, d = parametros_dh_ur10()
    T = np.eye(4)
    origens, zs = [T[:3, 3].copy()], [T[:3, 2].copy()]
    for i in range(6):
        T = T @ matriz_dh(a[i], alpha[i], d[i], q[i])
        origens.append(T[:3, 3].copy())
        zs.append(T[:3, 2].copy())
    return origens, zs, T


# ------------------------- Cinemática direta -------------------------
def fk(q):
    """Pose 4x4 do flange na base."""
    _, _, T = _quadros(q)
    if BASE_FLIP:
        T = T.copy()
        T[:3, :] = _RFLIP @ T[:3, :]
    return T


def pose_tcp(q):
    """[x, y, z, rx, ry, rz] (vetor de rotação), mesmo formato de getActualTCPPose."""
    T = fk(q)
    return np.hstack([T[:3, 3], R.from_matrix(T[:3, :3]).as_rotvec()])


# ------------------------- Jacobiano -------------------------
def jacobiano_geometrico_ur10(q):
    """Jacobiano geométrico 6x6 do UR10 na base (colunas: juntas revolutas)."""
    origens, zs, _ = _quadros(q)
    o_tcp = origens[-1]
    J = np.zeros((6, 6))
    for i in range(6):
        J[0:3, i] = np.cross(zs[i], o_tcp - origens[i])   # Jv_i = z_{i-1} x (p_e - p_{i-1})
        J[3:6, i] = zs[i]                                  # Jw_i = z_{i-1}
    if BASE_FLIP:
        J = np.block([[_RFLIP, np.zeros((3, 3))], [np.zeros((3, 3)), _RFLIP]]) @ J
    return J


jac = jacobiano_geometrico_ur10


# ------------------------- Métricas -------------------------
def metricas(J):
    """
    w     = |det J|  (manipulabilidade de Yoshikawa para J quadrada)
    s_min = menor valor singular (distância à singularidade)
    kappa = s_max / s_min  (número de condição)
    Obs.: J mistura unidades (m/rad e rad/rad); use como índice relativo.
    """
    s = np.linalg.svd(J, compute_uv=False)
    return {"w": abs(np.linalg.det(J)), "s_min": s[-1], "s_max": s[0],
            "kappa": s[0] / max(s[-1], 1e-12)}


# ------------------------- Inversão amortecida (DLS) -------------------------
def dls(J, v, s_min, eps=0.05, lam_max=0.10):
    """
    qd = J^T (J J^T + lam^2 I)^-1 v   (minimiza ||J qd - v||^2 + lam^2 ||qd||^2)
    lam^2 = 0 se s_min >= eps; cresce quadraticamente até lam_max^2 em s_min = 0.
    Retorna (qd, lam^2).
    """
    lam2 = 0.0 if s_min >= eps else lam_max ** 2 * (1.0 - (s_min / eps) ** 2)
    qd = J.T @ np.linalg.solve(J @ J.T + lam2 * np.eye(6), v)
    return qd, lam2


# ------------------------- Dualidade força/torque -------------------------
def torques_estaticos(J, F):
    """tau = J^T F  (F exercida pelo TCP no ambiente, na base)."""
    return J.T @ np.asarray(F, dtype=float)


def capacidade_direcional(J, u, tau_max):
    """
    Maior força (N) que o TCP consegue exercer na direção unitária u (3D)
    sem que nenhuma junta ultrapasse tau_max:  min_i tau_max_i / |(Jv^T u)_i|.
    Retorna (forca_max, indice_da_junta_limitante).
    """
    u = np.asarray(u, dtype=float)
    u = u / np.linalg.norm(u)
    g = np.abs(J[:3].T @ u)
    with np.errstate(divide="ignore"):
        lim = np.where(g > 1e-9, np.asarray(tau_max, dtype=float) / g, np.inf)
    return float(lim.min()), int(lim.argmin())


# ------------------------- Utilidades de controle -------------------------
def erro_orientacao(rotvec_atual, rotvec_alvo):
    """Vetor de rotação (base) que leva a orientação atual até a alvo."""
    return (R.from_rotvec(rotvec_alvo) * R.from_rotvec(rotvec_atual).inv()).as_rotvec()


def limitar_norma(v, vmax):
    n = np.linalg.norm(v)
    return v if n <= vmax else v * (vmax / n)
