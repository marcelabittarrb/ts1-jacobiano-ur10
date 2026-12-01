**Nome:** Marcela Bittar Rodrigues Borges
# TS1 — Controle e Segurança via Jacobiano no UR10 (URSim + RTDE)

- **Vídeo demonstrativo (YouTube):** https://youtu.be/wJIo6ujOZqI
- **Relatório técnico completo:** [relatorio_Marcela.md](relatorio_Marcela.md)

Duas aplicações em que o Jacobiano geométrico do UR10 é o protagonista:

1. **Guarda de Singularidade** (`app1_singularidade.py`): usa σ_min, κ e a pseudo-inversa amortecida (DLS) para reduzir a velocidade e parar o robô antes de uma singularidade de cotovelo.
2. **Guarda de Torque por Postura** (`app2_torque.py`): usa a dualidade `τ = Jᵀ F` para estimar o torque nas juntas para uma força exigida no TCP e frear/recuar antes do limite do motor. Inclui validação experimental com payload (`validacao_torque.py`).

## Pré-requisitos
- Python 3.9+ e `pip install -r requirements.txt` (ur_rtde, numpy, scipy, matplotlib, pandas)
- URSim UR10 (CB3, 3.15) rodando, por exemplo via Docker:
  ```bash
  docker run --rm -it -e ROBOT_MODEL=UR10 -p 5900:5900 -p 6080:6080 \
    -p 29999:29999 -p 30001-30004:30001-30004 universalrobots/ursim_cb3
  ```
  (confira o nome da imagem no repositório oficial da Universal Robots). Teach pendant virtual: http://localhost:6080/vnc.html

## IP e portas
| Porta | Uso |
|---|---|
| 30004 | RTDE |
| 30002 / 30003 | interfaces secundária / tempo real (usadas pelo ur_rtde) |
| 29999 | Dashboard |
| 6080 / 5900 | VNC do teach pendant virtual |

O IP padrão configurado em `config.py` é **`192.168.56.102`** (VM VirtualBox). Para outro IP: `export UR_IP=192.168.56.101` (Windows PowerShell: `$env:UR_IP="192.168.56.101"`) ou passe `--ip IP` em cada script.

## Preparação do robô no URSim
1. Teach pendant virtual: estado do robô → **ON** → **START** (libera os freios).
2. Deixe o programa do teach pendant **parado**.
3. Installation → TCP = (0,0,0,0,0,0) e payload = 0 kg.

## Como rodar (nesta ordem)
```bash
python teste_cinematica.py                 # valida J (numérico) e FK vs getActualTCPPose (--offline: só o J)
python app1_singularidade.py guard         # depois: dls, naive
python app1_singularidade.py dls
python app1_singularidade.py naive         # mais agressivo; pode gerar protective stop (é resultado)
python app2_torque.py observe              # referência sem proteção (força virtual, robô não empurra nada)
python app2_torque.py guard                # com proteção; use --fz para mudar a força exigida
python validacao_torque.py                 # τ = Jᵀ F vs getTargetMoment com payload de 5 kg
python plot_resultados.py                  # gera figs/*.png
```
Saídas: `logs/*.csv` (dados), `logs/resumo_app1.csv`, `logs/teste_cinematica.txt`, `figs/*.png`.

## Estrutura
```
config.py  ur10_kin.py  teste_cinematica.py  app1_singularidade.py  app2_torque.py
validacao_torque.py  plot_resultados.py  requirements.txt  logs/  figs/
```
`ur10_kin.py`: DH, FK, Jacobiano, métricas (|det J|, σ_min, κ), DLS, `τ = Jᵀ F` e capacidade de força direcional.

## Parâmetros a calibrar
- `app1_singularidade.py`: `S_WARN`, `S_STOP`, `QD_MAX`, ganhos `KP/KR`.
- `app2_torque.py`: `TAU_MAX` (valores de referência por tamanho de junta — **confirme no datasheet**), `FATOR`, `U_WARN`, `U_STOP`, `--fz`.
- Se a FK não bater com o TCP do URSim: confira TCP = 0 e, se x/y vierem com sinal trocado, use `UR_BASE_FLIP=1`.

## Limitações
- Simulador ≠ robô real (sem atrito/folga/sensor F/T real). A força da App 2 é virtual.
- `τ = Jᵀ F` cobre só a parte estática associada à força no TCP (sem gravidade do braço nem dinâmica).
- J mistura unidades (linear/angular): σ_min e det(J) são usados como índices relativos.
