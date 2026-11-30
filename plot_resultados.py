#!/usr/bin/env python3
"""Gera as figuras do relatório a partir dos .csv em logs/. Saída: figs/*.png (150 dpi)."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import LOG_DIR, FIG_DIR
import ur10_kin as K

os.makedirs(FIG_DIR, exist_ok=True)
CORES = {"naive": "tab:red", "dls": "tab:orange", "guard": "tab:green"}
S_WARN, S_STOP = 0.08, 0.01      # manter iguais a app1_singularidade.py
U_WARN, U_STOP = 0.70, 0.88      # manter iguais a app2_torque.py


def ler(nome):
    p = os.path.join(LOG_DIR, nome)
    return pd.read_csv(p) if os.path.exists(p) else None


def salvar(fig, nome):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, nome), dpi=150)
    plt.close(fig)
    print("salvo:", nome)


app1 = {m: ler(f"app1_{m}.csv") for m in CORES}
app1 = {m: d for m, d in app1.items() if d is not None}

if app1:
    # Fig 1: sigma_min e kappa
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for m, d in app1.items():
        ax[0].semilogy(d.t, d.s_min.clip(lower=1e-8), c=CORES[m], label=m)
        ax[1].semilogy(d.t, d.kappa, c=CORES[m], label=m)
    ax[0].axhline(S_WARN, ls="--", c="gray", label="S_WARN"); ax[0].axhline(S_STOP, ls="--", c="k", label="S_STOP")
    ax[0].set(xlabel="t (s)", ylabel=r"$\sigma_{min}(J)$", title="Distância à singularidade")
    ax[1].set(xlabel="t (s)", ylabel=r"$\kappa(J)$", title="Número de condição")
    for a in ax: a.grid(alpha=.3); a.legend()
    salvar(fig, "fig1_sigma_kappa.png")

    # Fig 2: velocidades de junta (bruto) por modo
    fig, ax = plt.subplots(1, len(app1), figsize=(4.3 * len(app1), 3.8), sharey=False, squeeze=False)
    for a, (m, d) in zip(ax[0], app1.items()):
        for i in range(6):
            a.plot(d.t, d[f"qd_raw{i+1}"].abs(), lw=1, label=f"q{i+1}")
        a.axhline(1.0, ls="--", c="k", lw=.8); a.set_yscale("symlog", linthresh=1)
        a.set(xlabel="t (s)", ylabel=r"|$\dot q_{bruto}$| (rad/s)", title=f"modo {m}"); a.grid(alpha=.3)
    ax[0][0].legend(ncol=2, fontsize=7)
    salvar(fig, "fig2_velocidades_junta.png")

    # Fig 3: erros
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for m, d in app1.items():
        ax[0].plot(d.t, d.err_pos, c=CORES[m], label=m)
        ax[1].semilogy(d.t, d.err_track.clip(lower=1e-9), c=CORES[m], label=m)
    ax[0].set(xlabel="t (s)", ylabel="erro de posição até o alvo (m)")
    ax[1].set(xlabel="t (s)", ylabel=r"$\|J\dot q - v\|$", title="Erro de rastreamento da inversão")
    for a in ax: a.grid(alpha=.3); a.legend()
    salvar(fig, "fig3_erros.png")

    # Fig 4: lógica de proteção (modo guard)
    if "guard" in app1:
        d = app1["guard"]
        fig, ax = plt.subplots(figsize=(7, 3.8)); ax2 = ax.twinx()
        ax.semilogy(d.t, d.s_min, c="tab:blue", label=r"$\sigma_{min}$")
        ax.axhline(S_WARN, ls="--", c="gray"); ax.axhline(S_STOP, ls="--", c="k")
        ax2.plot(d.t, d.scale, c="tab:green", label="escala s"); ax2.plot(d.t, d.lam2 * 100, c="tab:purple", label=r"$100\lambda^2$")
        ax.set(xlabel="t (s)", ylabel=r"$\sigma_{min}$"); ax2.set_ylabel("s  /  100λ²")
        h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="center right"); ax.grid(alpha=.3)
        salvar(fig, "fig4_guard_logica.png")

app2 = {m: ler(f"app2_{m}.csv") for m in ("guard", "observe")}
app2 = {m: d for m, d in app2.items() if d is not None}
if app2:
    d = app2.get("guard", next(iter(app2.values())))
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for i in range(6):
        ax[0].plot(d.t, d[f"tau{i+1}"].abs(), label=f"τ{i+1}")
        ax[1].plot(d.t, d[f"u{i+1}"], label=f"u{i+1}")
    ax[1].axhline(U_WARN, ls="--", c="gray", label="U_WARN"); ax[1].axhline(U_STOP, ls="--", c="k", label="U_STOP")
    ax[0].set(xlabel="t (s)", ylabel=r"|τ| = |Jᵀ F| (N·m)", title="Torques estimados por junta")
    ax[1].set(xlabel="t (s)", ylabel="utilização u", title="Utilização do limite de torque")
    for a in ax: a.grid(alpha=.3); a.legend(ncol=2, fontsize=7)
    salvar(fig, "fig5_torques_utilizacao.png")

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for m, dd in app2.items():
        ax[0].plot(dd.t, dd.u_max, label=m); ax[1].plot(dd.t, dd.f_max_baixo, label=m)
    ax[0].axhline(U_WARN, ls="--", c="gray"); ax[0].axhline(U_STOP, ls="--", c="k")
    ax[0].set(xlabel="t (s)", ylabel="u máx", title="Guard × observe")
    ax[1].set(xlabel="t (s)", ylabel="F máx na direção −z (N)", title="Capacidade de força direcional")
    for a in ax: a.grid(alpha=.3); a.legend()
    salvar(fig, "fig6_capacidade_forca.png")

val = ler("validacao_torque.csv")
if val is not None:
    fig, ax = plt.subplots(figsize=(5.2, 5))
    ax.scatter(val.previsto, val.medido, c=val.pose, cmap="viridis")
    lim = [min(val.previsto.min(), val.medido.min()) - 2, max(val.previsto.max(), val.medido.max()) + 2]
    ax.plot(lim, lim, "k--", lw=.8)
    ax.set(xlabel=r"previsto $J^T F$ (N·m)", ylabel=r"medido $\Delta\tau$ (N·m)", title="Validação da dualidade"); ax.grid(alpha=.3)
    salvar(fig, "fig7_validacao_torque.png")

# Fig 8: elipses de velocidade e de força no plano x–z (não depende de logs)
poses = {"bem condicionada": [0, -1.5708, 1.5708, -1.5708, -1.5708, 0],
         "perto do cotovelo esticado": [0, -1.5708, 0.35, -1.5708, -1.5708, 0]}
fig, ax = plt.subplots(1, 2, figsize=(9, 4))
th = np.linspace(0, 2 * np.pi, 200)
for a, (nome, q) in zip(ax, poses.items()):
    Jxz = K.jac(np.array(q))[[0, 2], :]
    U, s, _ = np.linalg.svd(Jxz @ Jxz.T)
    sv = np.sqrt(s)
    ev = (U * sv) @ np.array([np.cos(th), np.sin(th)])            # elipse de velocidade (m/s)
    ef = (U * (0.25 / sv)) @ np.array([np.cos(th), np.sin(th)])   # elipse de força (escala arbitrária)
    a.plot(ev[0], ev[1], label="velocidade (eixos σ)"); a.plot(ef[0], ef[1], label="força (eixos 1/σ, esc. arb.)")
    a.set(title=nome, xlabel="x", ylabel="z"); a.set_aspect("equal"); a.grid(alpha=.3); a.legend(fontsize=7)
salvar(fig, "fig8_elipses.png")

r = ler("resumo_app1.csv")
if r is not None:
    print("\nResumo App 1:\n", r.to_string(index=False))
