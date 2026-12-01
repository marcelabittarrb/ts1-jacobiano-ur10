
# Relatório Técnico — TS1: Engenharia de Controle e Segurança via Jacobiano no UR10

**Nome:** Marcela Bittar Rodrigues Borges  
**Repositório GitHub:** https://github.com/marcelabittarrb/ts1-jacobiano-ur10  
**Vídeo Demonstrativo:** https://youtu.be/wJIo6ujOZqI
**Disciplina:** Robótica Industrial / Controle de Manipuladores  
**Plataforma:** Universal Robots UR10 (CB3 / PolyScope 3.15) via URSim e interface RTDE em Python  

---

## 1. Introdução

Na operação de manipuladores robóticos industriais de 6 graus de liberdade (6-GDL), como o Universal Robots UR10, o planejamento de trajetórias no espaço cartesiano exige a conversão contínua de velocidades e esforços entre a ferramenta (TCP) e os atuadores das juntas. Essa relação é governada pelo **Jacobiano Geométrico ($J$)**. Quando o manipulador opera próximo a configurações degeneradas (singularidades) ou aplica forças elevadas em posturas geometricamente desfavoráveis, o mau condicionamento de $J$ provoca fenômenos físicos críticos: velocidades articulares que tendem ao infinito — resultando em paradas de proteção (*protective stops*) — ou sobrecarga térmica e mecânica nos redutores e motores.

Este trabalho projeta, implementa e valida em tempo real (125 Hz) duas soluções práticas de controle e segurança integradas ao simulador oficial **URSim** através da biblioteca **RTDE** (*Real-Time Data Exchange*):

1. **Guarda de Singularidade (`app1_singularidade.py`):** Utiliza a Decomposição em Valores Singulares (SVD) do Jacobiano em tempo real para monitorar a proximidade de singularidades ($\sigma_{\min}$ e número de condição $\kappa$), combinando a **Pseudo-Inversa Amortecida (DLS)** com um escalonamento preventivo de velocidade para evitar a explosão de $\dot{q}$ e interromper o movimento com segurança antes do colapso cinemático.
2. **Guarda de Torque por Postura (`app2_torque.py`):** Explora a dualidade estática $\tau = J^T F$ para estimar continuamente os torques exigidos em cada junta diante de uma força de processo no TCP, calculando a capacidade direcional de força da postura e executando frenagem e recuo automático para uma configuração articulada mais favorável antes que o motor atinja seu limite operacional.

---

## 2. Fundamentação Teórica

### 2.1 Cinemática Direta e Parâmetros DH do UR10

O manipulador UR10 é um braço antropomórfico de 6 juntas rotativas ($q = [q_1, q_2, q_3, q_4, q_5, q_6]^T \in \mathbb{R}^6$). Adotando a convenção clássica de Denavit-Hartenberg (DH), cada transformação homogênea entre os referenciais consecutivos $i-1$ e $i$ é dada por:

$$A_i(q_i) = \begin{bmatrix}
\cos q_i & -\sin q_i \cos\alpha_i & \sin q_i \sin\alpha_i & a_i \cos q_i \\
\sin q_i & \cos q_i \cos\alpha_i & -\cos q_i \sin\alpha_i & a_i \sin q_i \\
0 & \sin\alpha_i & \cos\alpha_i & d_i \\
0 & 0 & 0 & 1
\end{bmatrix}$$

A pose da flange da ferramenta em relação à base resulta do produto encadeado $T_0^6(q) = \prod_{i=1}^{6} A_i(q_i)$, utilizando os parâmetros nominais do UR10 CB3 apresentados na Tabela 1.

| Junta ($i$) | $a_i$ ($\text{m}$) | $\alpha_i$ ($\text{rad}$) | $d_i$ ($\text{m}$) | $\theta_i$ ($\text{rad}$) |
| :---: | :---: | :---: | :---: | :---: |
| 1 (Base) | $0,0000$ | $+\pi/2$ | $0,1273$ | $q_1$ |
| 2 (Ombro) | $-0,6120$ | $0,0000$ | $0,0000$ | $q_2$ |
| 3 (Cotovelo) | $-0,5723$ | $0,0000$ | $0,0000$ | $q_3$ |
| 4 (Punho 1) | $0,0000$ | $+\pi/2$ | $0,163941$ | $q_4$ |
| 5 (Punho 2) | $0,0000$ | $-\pi/2$ | $0,1157$ | $q_5$ |
| 6 (Punho 3) | $0,0000$ | $0,0000$ | $0,0922$ | $q_6$ |

*Tabela 1 — Parâmetros Denavit-Hartenberg clássicos do manipulador UR10 (CB3).*

### 2.2 Jacobiano Geométrico e Propriedades Matemáticas

O **Jacobiano Geométrico** $J(q) \in \mathbb{R}^{6 \times 6}$ mapeia o vetor de velocidades articulares $\dot{q}$ no vetor de velocidade generalizada (*twist*) do TCP no referencial da base, $v = [\dot{p}^T, \omega^T]^T$:

$$v = J(q)\dot{q}, \qquad J(q) = \begin{bmatrix} J_v(q) \\ J_\omega(q) \end{bmatrix}$$

Como todas as juntas do UR10 são rotativas, a $i$-ésima coluna de $J(q)$ é construída geometricamente a partir do eixo de rotação $z_{i-1}$ e da origem $o_{i-1}$ do referencial $i-1$ em relação à origem do TCP ($o_6$):

$$J_{v,i} = z_{i-1} \times (o_6 - o_{i-1}), \qquad J_{\omega,i} = z_{i-1}$$

As propriedades algébricas de $J(q)$ possuem interpretação física direta no comportamento do robô:

* **Posto e Determinante ($\det J$):** Quando $\text{posto}(J) < 6$, colunas tornam-se linearmente dependentes e $\det(J) = 0$. Fisicamente, o manipulador perde pelo menos um grau de liberdade instantâneo no espaço cartesiano, tornando-se incapaz de gerar velocidade linear ou angular em uma direção específica.
* **Decomposição em Valores Singulares (SVD), $\sigma_{\min}$ e Número de Condição ($\kappa$):** Fatorando $J = U \Sigma V^T$, os valores singulares $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_6 \ge 0$ representam os semieixos do **elipsoide de manipulabilidade em velocidade** (mapeamento da esfera unitária $\|\dot{q}\| = 1$). O menor valor singular $\sigma_{\min} = \sigma_6$ mede a distância algébrica até a singularidade mais próxima, enquanto o número de condição $\kappa(J) = \sigma_1 / \sigma_6$ quantifica a anisotropia do manipulador e o fator máximo de amplificação de erros numéricos ou comandos cartesianos na inversão $\dot{q} = J^{-1}v$.
* **Singularidades Clássicas do UR10:** Ocorrem em três configurações geométricas: (i) **cotovelo** ($q_3 \in \{0, \pi\}$, braço totalmente esticado ou dobrado sobre si); (ii) **punho** ($q_5 \in \{0, \pi\}$, alinhamento dos eixos das juntas 4 e 6); e (iii) **ombro** (centro do punho sobre o eixo da junta 1).

### 2.3 Pseudo-Inversa Amortecida (DLS)

Na proximidade de uma singularidade ($\sigma_{\min} \to 0$), a inversão exata $\dot{q} = J^{-1}v$ gera normas $\|\dot{q}\| \to \infty$. A formulação de **Mínimos Quadrados Amortecidos** (*Damped Least Squares* — DLS) substitui a inversão pura pela minimização da função objetivo regularizada:

$$\min_{\dot{q}} \left( \|J\dot{q} - v\|_2^2 + \lambda^2 \|\dot{q}\|_2^2 \right) \implies \dot{q}_{\text{DLS}} = J^T \left(J J^T + \lambda^2 I_6\right)^{-1} v$$

Onde $\lambda^2$ é o fator de amortecimento adaptativo ativado apenas quando $\sigma_{\min} < \varepsilon$:

$$\lambda^2(\sigma_{\min}) = \begin{cases} 0, & \text{se } \sigma_{\min} \ge \varepsilon \\ \lambda_{\max}^2 \left(1 - \left(\dfrac{\sigma_{\min}}{\varepsilon}\right)^2\right), & \text{se } \sigma_{\min} < \varepsilon \end{cases}$$

O termo $\lambda^2$ limita o ganho efetivo dos valores singulares para $\frac{\sigma_i}{\sigma_i^2 + \lambda^2} \le \frac{1}{2\lambda}$, trocando pequenos erros de rastreamento na direção degenerada pela estabilidade das velocidades das juntas.

### 2.4 Dualidade Estática ($\tau = J^T F$) e Capacidade Direcional de Força

Pelo princípio dos trabalhos virtuais ($\tau^T \delta q = F^T \delta p$), a transposta do Jacobiano mapeia um vetor de forças e momentos externos $F = [F_x, F_y, F_z, M_x, M_y, M_z]^T$ exercidos pelo TCP sobre o ambiente nos torques estáticos $\tau \in \mathbb{R}^6$ exigidos nos atuadores:

$$\tau = J^T(q) F$$

Geometricamente, o mapeamento da esfera unitária de torques $\|\tau\| = 1$ define o **elipsoide de força**, cujos semieixos são inversamente proporcionais aos valores singulares de velocidade ($1/\sigma_i$) e orientados ortogonalmente aos eixos de velocidade. Dada uma direção unitária de atuação $\hat{u} \in \mathbb{R}^3$ e os limites nominais de torque por junta $\tau_{\max}$, a **força máxima admissível** sem exceder a capacidade de nenhum motor é:

$$F_{\max}(\hat{u}) = \min_{i=1,\dots,6} \frac{\tau_{\max,i}}{\left| \left(J_v(q)^T \hat{u}\right)_i \right|}$$

### 2.5 Discussão sobre Unidades Mistas no Jacobiano $6 \times 6$

Como $J$ concatena três linhas lineares (unidades em $\text{m/rad}$) e três linhas angulares (adimensionais, $\text{rad/rad}$), métricas escalares derivadas diretamente de $J_{6\times 6}$ como $\det(J)$ e $\sigma_{\min}$ dependem da escala de comprimento escolhida (metros vs. milímetros). Neste projeto, os limiares $\sigma_{\text{warn}}$ e $\sigma_{\text{stop}}$ são utilizados como índices relativos calibrados experimentalmente a partir das configurações de referência do UR10 em metros e radianos.

---

## 3. Arquitetura da Solução

O sistema foi estruturado de forma modular em Python, comunicando-se via rede local (adaptador *Host-Only* no VirtualBox, IP `192.168.56.102`) com o controlador virtual do URSim (CB3.15) através das portas TCP `30004` (RTDE) e `30002/30003` (interfaces de controle em tempo real).

```text
+-----------------------+      RTDE (125 Hz, Porta 30004)      +-----------------------+
|   Scripts Python      | <---- getActualQ / TCPPose / Moment -|   URSim (UR10 CB3.15) |
|   (Windows Host)      | ----- speedJ / speedL / setPayload ->|   (VM VirtualBox)     |
+-----------------------+                                      +-----------------------+
           |
           v
+-----------------------+
|   ur10_kin.py         | -> FK, Jacobiano 6x6, SVD (s_min, kappa), DLS, J^T F
+-----------------------+
```

* **Módulo Cinemático (`ur10_kin.py`):** Centraliza a tabela DH, cinemática direta (`fk`), montagem analítica do Jacobiano (`jacobiano_geometrico_ur10`), cálculo de métricas SVD (`metricas`), inversão amortecida (`dls`), estática (`torques_estaticos`) e capacidade direcional (`capacidade_direcional`).
* **Laço de Controle em Tempo Real (125 Hz):** Ambos os scripts de aplicação utilizam `rtde_c.initPeriod()` e `rtde_c.waitPeriod(t0)` para garantir determinismo temporal com período $\Delta t = 8\text{ ms}$, enviando comandos em velocidade articular (`speedJ` na Aplicação 1) ou cartesiana (`speedL` na Aplicação 2).
* **Segurança de Execução:** Todos os scripts encapsulam o laço principal em blocos `try ... finally`, assegurando a execução de `rtde_c.speedStop()`, `rtde_c.stopScript()` e desconexão limpa mesmo em caso de interrupção manual (`Ctrl+C`).

---

## 4. Aplicação 1: Guarda de Singularidade (`app1_singularidade.py`)

### 4.1 Cenário e Parâmetros

O robô parte de uma configuração bem condicionada com o cotovelo dobrado ($q_{\text{ini}} = [0, -\pi/2, 1{,}2, -\pi/2, -\pi/2, 0]^T\text{ rad}$, $\sigma_{\min} \approx 0{,}25$) e recebe um comando cartesiano em linha reta até a posição correspondente ao cotovelo totalmente esticado ($q_3 = 0\text{ rad}$), mantendo a orientação constante ($V_{\max} = 0{,}08\text{ m/s}$, ganhos $K_p = K_r = 1{,}5$).

A lógica de proteção (`guard`) opera em duas camadas simultâneas:
1. **Camada 1 (Amortecimento DLS):** Ativada abaixo de $\varepsilon = 0{,}05$ com $\lambda_{\max} = 0{,}10$.
2. **Camada 2 (Escalonamento Preventivo de Velocidade):** Multiplica o comando cartesiano desejado pelo fator $s = \text{clip}\left(\frac{\sigma_{\min} - \sigma_{\text{stop}}}{\sigma_{\text{warn}} - \sigma_{\text{stop}}}, 0, 1\right)$, com $\sigma_{\text{warn}} = 0{,}08$, $\sigma_{\text{stop}} = 0{,}01$ e saturação articular de segurança em $|\dot{q}|_{\max} = 1{,}0\text{ rad/s}$.

### 4.2 Resultados e Análise Comparativa

O mesmo experimento foi executado nos modos `guard` (Camadas 1 + 2), `dls` (apenas Camada 1) e `naive` (inversão direta $\dot{q} = J^{-1}v$). Os resultados consolidados encontram-se na Tabela 2 e nas Figuras 1 a 4.

| Modo | Motivo de Encerramento | Tempo ($s$) | $\sigma_{\min}$ mínimo | $\kappa$ máximo | $|\dot{q}_{\text{bruto}}|_{\max}$ ($\text{rad/s}$) | Erro Final ($\text{m}$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`guard`** | Parada preventiva (`guard_stop`) | $18{,}85$ | $1{,}14 \times 10^{-2}$ | $179{,}3$ | **$0{,}453$** | $0{,}208$ |
| **`dls`** | Limite de tempo (`timeout`) | $40{,}01$ | $2{,}36 \times 10^{-8}$ | $8{,}59 \times 10^{7}$ | **$0{,}731$** | $0{,}159$ |
| **`naive`** | Limite de tempo (`timeout`) | $40{,}00$ | $7{,}24 \times 10^{-6}$ | $2{,}82 \times 10^{5}$ | **$4472{,}26$** | $0{,}293$ |

*Tabela 2 — Desempenho comparativo dos três algoritmos de inversão cinemática na aproximação da singularidade de cotovelo.*

![Distância à singularidade e número de condição](figs/fig1_sigma_kappa.png)  
*Figura 1 — Evolução temporal do menor valor singular $\sigma_{\min}(J)$ e do número de condição $\kappa(J)$ nos três modos.*

![Velocidades de junta nos três modos](figs/fig2_velocidades_junta.png)  
*Figura 2 — Velocidade articular bruta calculada $|\dot{q}_{\text{bruto}}|$ por junta nos modos `naive`, `dls` e `guard`.*

![Erro de posição e erro de rastreamento](figs/fig3_erros.png)  
*Figura 3 — Erro cartesiano até o alvo (esquerda) e erro de rastreamento $\|J\dot{q} - v\|$ introduzido pela regularização/saturação (direita).*

![Atuação da lógica de escala s e amortecimento](figs/fig4_guard_logica.png)  
*Figura 4 — Atuação dinâmica do fator de escala $s(t)$ e do termo de amortecimento $100\lambda^2(t)$ no modo `guard`.*

* **Análise do modo `naive`:** Até $t \approx 7{,}2\text{ s}$, os três modos apresentam trajetória idêntica. Ao cruzar a região crítica, $\sigma_{\min}$ colapsa para $7{,}24 \times 10^{-6}$ e a inversão exata solicita picos de **$4.472{,}26\text{ rad/s}$** nas juntas do ombro e cotovelo ($q_2, q_3, q_4$). Como o comando enviado é grampeado em $1{,}0\text{ rad/s}$, o manipulador entra em ciclo limite oscilatório (visível nas ondas periódicas da Figura 1 e na Figura 3), falhando em convergir para o alvo.
* **Análise do modo `dls`:** O amortecimento $\lambda^2 = 0{,}0100$ impede a explosão das velocidades (pico de apenas $0{,}731\text{ rad/s}$), permitindo que o braço avance até a fronteira física ($\sigma_{\min} = 2{,}36 \times 10^{-8}$, $\kappa = 8{,}59 \times 10^{7}$), onde o erro de rastreamento $\|J\dot{q} - v\|$ estabiliza em $\sim 0{,}08\text{ m/s}$ sem oscilações.
* **Análise do modo `guard`:** Assim que $\sigma_{\min}$ cruza $\sigma_{\text{warn}} = 0{,}08$ (em $t \approx 6{,}9\text{ s}$, Figura 4), o fator $s(t)$ inicia a desaceleração progressiva enquanto $\lambda^2$ cresce. Em $t = 18{,}85\text{ s}$ ($\sigma_{\min} = 0{,}0114$, $\kappa = 179{,}3$), o controlador conclui a parada preventiva mantendo a velocidade articular máxima em **$0{,}453\text{ rad/s}$** — garantindo integridade mecânica total sem depender da saturação brusca.

---

## 5. Aplicação 2: Guarda de Torque por Postura (`app2_torque.py`)

### 5.1 Cenário e Parâmetros

Simula-se uma tarefa de contato contínuo (como polimento ou lixamento industrial) na qual o TCP deve exercer uma força vertical constante para baixo $F_{\text{req}} = [0, 0, -200\text{ N}, 0, 0, 0]^T$ enquanto se desloca horizontalmente em linha reta para longe da base ($\Delta x = -0{,}35\text{ m}$).

Adotaram-se como parâmetros de referência do modelo de segurança os limites nominais $\tau_{\max} = [330, 330, 150, 54, 54, 54]^T\text{ N}\cdot\text{m}$ com fator de margem de $0{,}80$ ($\tau_{\text{lim}} = 0{,}80\,\tau_{\max}$). A utilização instantânea de cada junta é monitorada por $u_i = |\tau_i| / \tau_{\text{lim},i}$, iniciando a redução de velocidade em $U_{\text{warn}} = 0{,}70$ (70%) e acionando a parada e recuo automático para uma postura mais recolhida ao atingir $U_{\text{stop}} = 0{,}90$ (90%).

### 5.2 Resultados e Análise

![Torques estimados e utilização por junta](figs/fig5_torques_utilizacao.png)  
*Figura 5 — Evolução dos torques estáticos $|\tau_i| = |J^T F|$ (esquerda) e da utilização normalizada $u_i(t)$ (direita) no modo `guard`.*

![Capacidade de força direcional ao longo do trajeto](figs/fig6_capacidade_forca.png)  
*Figura 6 — Comparação da utilização máxima $u_{\max}(t)$ entre os modos `guard` e `observe` (esquerda) e variação da capacidade direcional de força $F_{\max}(-\hat{z})$ (direita).*

* **Identificação da Junta Crítica e Efeito de Alavanca:** Conforme o TCP se afasta da base, o braço de alavanca horizontal sobre o cotovelo (junta 3) e o ombro (junta 2) aumenta. Como a junta 3 possui limite nominal inferior ao ombro ($150\text{ N}\cdot\text{m}$ contra $330\text{ N}\cdot\text{m}$), ela atua como o gargalo do sistema. No modo passivo (`observe`), o torque na junta 3 atinge **$107{,}6\text{ N}\cdot\text{m}$** ($u_{\max} = 0{,}90$), fazendo a capacidade vertical de força $F_{\max}(-\hat{z})$ cair de **$292{,}4\text{ N}$** no início do movimento para **$178{,}4\text{ N}$** ao final — valor inferior aos $200\text{ N}$ exigidos pela tarefa.
* **Atuação Preventiva e Recuperação Postural (`guard`):** No modo protegido, a velocidade é reduzida a partir de $t \approx 1{,}6\text{ s}$ ($u_3 > 0{,}70$). Ao atingir o limiar crítico em $t \approx 21{,}7\text{ s}$, o sistema interrompe o avanço e executa o recuo automático para uma configuração articulada com o cotovelo mais dobrado: ao final do recuo ($t = 25{,}9\text{ s}$), o torque no cotovelo cai para **$80{,}5\text{ N}\cdot\text{m}$** ($u_{\max} = 0{,}67$) e a capacidade direcional de força sobe para **$238{,}4\text{ N}$**, restabelecendo uma margem segura para a operação.

---

## 6. Validação Experimental do Modelo Matemático

Para comprovar o rigor da modelagem antes e durante os experimentos, foram executados dois protocolos independentes de validação:

### 6.1 Validação Cinemática (`teste_cinematica.py`)

A cinemática direta (`fk`) e o Jacobiano analítico foram confrontados em 4 configurações distintas contra (a) diferenciação numérica por diferenças centrais ($\delta q = 10^{-6}\text{ rad}$) e (b) a pose real reportada pelo controlador do URSim (`getActualTCPPose()`):

* **Erro máximo do Jacobiano analítico vs. numérico:** $1{,}05 \times 10^{-10}$ (precisão de ponto flutuante).
* **Erro de posição e orientação (`fk` vs. URSim):** **`0,000 mm`** e **`0,000 deg`** em todas as poses testadas.

### 6.2 Validação da Dualidade Estática com Payload (`validacao_torque.py`)

Com o robô estático em 4 poses diferentes, mediu-se o vetor de momentos internos reportado pelo controlador (`getTargetMoment()`) sem carga ($\tau_0$) e após a aplicação de um *payload* de $m = 5{,}0\text{ kg}$ no TCP ($\tau_1$), isolando o incremento estático $\Delta\tau_{\text{medido}} = \tau_1 - \tau_0$ e comparando-o com a previsão teórica $\Delta\tau_{\text{previsto}} = J^T(q) [0, 0, -m g, 0, 0, 0]^T$ ($g = 9{,}81\text{ m/s}^2$).

| Pose | $q$ ($\text{rad}$) | $\Delta\tau_2$ Prev. / Med. ($\text{N}\cdot\text{m}$) | $\Delta\tau_3$ Prev. / Med. ($\text{N}\cdot\text{m}$) | $\Delta\tau_4$ Prev. / Med. ($\text{N}\cdot\text{m}$) | Erro Máx. ($\text{N}\cdot\text{m}$) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 1 | $[0, -1{,}57, 1{,}57, -1{,}57, -1{,}57, 0]$ | $-33{,}75$ / $-33{,}78$ | $-33{,}75$ / $-33{,}78$ | $-5{,}68$ / $-5{,}68$ | $0{,}030$ |
| 2 | $[0, -1{,}20, 1{,}00, -1{,}37, -1{,}57, 0]$ | $-44{,}06$ / $-44{,}11$ | $-33{,}18$ / $-33{,}22$ | $-5{,}67$ / $-5{,}68$ | **$0{,}045$** |
| 3 | $[0{,}30, -1{,}60, 2{,}00, -1{,}97, -1{,}57, 0]$ | $-30{,}65$ / $-30{,}68$ | $-31{,}53$ / $-31{,}56$ | $-5{,}67$ / $-5{,}68$ | $0{,}030$ |
| 4 | $[-0{,}40, -1{,}40, 1{,}40, -1{,}57, -1{,}57, 0]$ | $-38{,}84$ / $-38{,}88$ | $-33{,}74$ / $-33{,}78$ | $-5{,}67$ / $-5{,}68$ | $0{,}040$ |

*Tabela 3 — Comparação entre os torques estáticos previstos por $J^T F$ e os momentos medidos no URSim para um payload de 5 kg (juntas 1, 5 e 6 apresentam torque nulo devido ao alinhamento com o vetor gravidade).*

![Validação da dualidade estática com payload](figs/fig7_validacao_torque.png)  
*Figura 7 — Correlação entre os torques previstos analiticamente ($J^T F$) e os incrementos medidos ($\Delta\tau$) nas 24 medições (4 poses $\times$ 6 juntas), sobrepostos à reta identidade.*

![Elipsoides de velocidade e de força](figs/fig8_elipses.png)  
*Figura 8 — Projeção no plano $x$-$z$ dos elipsoides de velocidade (eixos $\sigma_i$) e de força (eixos $1/\sigma_i$) em uma pose bem condicionada (esquerda) e próximo à singularidade de cotovelo (direita), ilustrando o achatamento da manipulabilidade e a perda de capacidade vertical.*

---

## 7. Limitações e Trabalhos Futuros

1. **Parcela Estática vs. Dinâmica Completa:** A equação $\tau = J^T F$ modela exclusivamente a parcela estática associada ao esforço externo aplicado no TCP, não contabilizando os torques gravitacionais devidos à massa própria dos elos do UR10 nem os termos inerciais e de Coriolis ($M(q)\ddot{q} + C(q,\dot{q})\dot{q} + g(q)$). Na validação experimental, esse efeito foi rigorosamente isolado pelo método diferencial ($\Delta\tau = \tau_1 - \tau_0$) em regime estático.
2. **Ambiente de Simulação vs. Hardware Real:** O URSim reproduz com fidelidade a cinemática e o modelo de momentos internos do controlador CB3, mas não contempla atrito não linear nos redutores *Harmonic Drive*, folgas mecânicas ou ruído de leitura de um sensor F/T físico montado no flange.
3. **Trabalhos Futuros:** Incorporar o modelo dinâmico inverso completo para compensação gravitacional e inercial em altas acelerações, estender a guarda de singularidade para detecção simultânea de singularidades de punho ($q_5 \to 0$) e ombro, e integrar realimentação direta de um sensor de força/torque real para controle de impedância.

---

## 8. Conclusão e Referências

Os experimentos realizados no URSim comprovaram que a exploração direta das propriedades espectrais e duais do Jacobiano Geométrico permite construir camadas de segurança determinísticas e eficazes a 125 Hz. Na Aplicação 1, a combinação de DLS adaptativo e escalonamento por $\sigma_{\min}$ reduziu o pico de velocidade articular calculada de $4.472{,}26\text{ rad/s}$ para $0{,}453\text{ rad/s}$, evitando oscilações e paradas bruscas. Na Aplicação 2, a dualidade $\tau = J^T F$ previu os esforços internos com erro máximo de $0{,}045\text{ N}\cdot\text{m}$ e permitiu reconfigurar automaticamente a postura do manipulador para recuperar a margem de torque e a capacidade direcional de força.

### Referências Bibliográficas
1. **SICILIANO, B. et al.** *Robotics: Modelling, Planning and Control*. Springer, 2009. (Capítulos 3 e 4: Cinemática Diferencial, Singularidades, Elipsoides de Manipulabilidade e Pseudo-Inversa Amortecida).
2. **NAKAMURA, Y.; HANAFUSA, H.** Inverse Kinematic Solutions With Singularity Robustness for Robot Manipulator Control. *ASME Journal of Dynamic Systems, Measurement, and Control*, v. 108, n. 3, p. 163–171, 1986.
3. **YOSHIKAWA, T.** Manipulability of Robotic Mechanisms. *The International Journal of Robotics Research*, v. 4, n. 2, p. 3–9, 1985.
4. **UNIVERSAL ROBOTS.** *The UR10e / UR10 CB3 User Manual & Real-Time Data Exchange (RTDE) Guide*. Disponível em: https://www.universal-robots.com/articles/ur/interface-communication/real-time-data-exchange-rtde-guide/.
5. **LINDVIG, A. P.** *ur_rtde: C++ and Python Interface for Universal Robots RTDE*. SDU Robotics, 2024.