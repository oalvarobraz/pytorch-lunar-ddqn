# 🚀 PyTorch LunarLander Double DQN: Controle de Pouso Lunar

> **Status:** Concluído ✅  
> **Algoritmo:** Double DQN (DDQN)  
> **Ambiente:** LunarLander-v3 (Gymnasium)  
> **Meta de Convergência:** Média de 200 pontos (últimos 100 episódios)

Este repositório contém a implementação **construída do zero** de um agente de **Deep Reinforcement Learning** utilizando o algoritmo **Double Deep Q-Network (DDQN)**. O objetivo do agente é controlar os propulsores de um módulo lunar para realizar um **pouso suave entre duas bandeiras** no ambiente `LunarLander-v3`, superando as limitações do DQN clássico.

![Python](https://img.shields.io/badge/Python-3.10-blue?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Gymnasium](https://img.shields.io/badge/Gymnasium-LunarLander_v3-lightgrey?style=for-the-badge)
![Physics](https://img.shields.io/badge/Physics_Engine-Box2D-orange?style=for-the-badge)

---

## 🗂️ Estrutura do Projeto

```text
pytorch-lunarlander-ddqn/
│
├── assets/
│   ├── lunar_lander_ddqn.gif    # Demonstração do agente em ação
│   └── curva_aprendizado.png    # Gráfico de convergência
│
├── checkpoints/
│   └── modelo_treinado.pth      # Pesos da rede neural treinada
│
├── src/
│   ├── agent.py                 # Lógica DDQN, Epsilon-greedy e Otimizador
│   └── model.py                 # Arquitetura da Rede Neural (LunarMind)
│
├── train.py                     # Loop de treinamento e geração do gráfico
├── evaluate.py                  # Script para visualização humana do pouso
├── record_gif.py                # Script para gravação (RGB Array)
│
├── requirements.txt             # Dependências do projeto
├── .gitignore                   # Configurações Git
│
└── README.md                    # Este arquivo
```

---

## 🛠️ Tecnologias Utilizadas

### 🔹 Deep Learning & RL

- **PyTorch:** Framework de Deep Learning
- **Gymnasium:** Ambientes de RL (sucessor do OpenAI Gym)
- **Double DQN:** Evolução do DQN com redução de viés

### 🔹 Física & Simulação

- **Box2D:** Engine de física 2D para simulação realista
- **SWIG:** Compilador para bindings C++ (requerido por Box2D)

### 🔹 Processamento & Visualização

- **NumPy:** Operações numéricas
- **Matplotlib:** Visualização de curvas de aprendizado
- **Imageio:** Gravação de GIFs

---

## 🧠 Sobre o Projeto

### 🔹 O Problema: LunarLander-v3

**Objetivo:**
- Pousar módulo lunar suavemente entre duas bandeiras
- Minimizar uso de combustível
- Evitar colisões e tombamento

**Ações Disponíveis (4 discretas):**
- `0`: Nenhum propulsor ativo
- `1`: Propulsor lateral **esquerdo**
- `2`: Propulsor **principal** (para cima)
- `3`: Propulsor lateral **direito**

**Observações (Estado - 8 variáveis contínuas):**
- Posição X e Y
- Velocidade X e Y
- Ângulo e velocidade angular
- Contato perna esquerda (booleano)
- Contato perna direita (booleano)

**Sistema de Recompensa:**
- **Pouso suave:** +100 a +140 pontos
- **Crash:** -100 pontos
- **Uso de combustível:** Penalidade proporcional
- **Cada frame no ar:** -0.3 pontos (incentiva pouso rápido)

**Meta de "Resolvido":**
- **Média de 200 pontos** nos últimos 100 episódios

---

## 🌕 Agente em Ação (Pós-Treinamento)

<p align="center">
  <img src="assets/lunar_lander_ddqn.gif" alt="Agente LunarLander Treinado" width="400">
</p>

*O GIF demonstra o agente utilizando seus **propulsores principal e laterais** para estabilizar a descida e anular a gravidade, operando **puramente através das predições da rede neural local**.*

---

## 📈 Curva de Aprendizado e Convergência

O ambiente é considerado **resolvido** quando o agente atinge uma **média móvel de 200 pontos nos últimos 100 episódios**. O gráfico abaixo ilustra a evolução da pontuação bruta e a média móvel, demonstrando a **estabilidade matemática** alcançada pelo algoritmo DDQN.

<p align="center">
  <img src="assets/curva_aprendizado.png" alt="Curva de Aprendizado LunarLander" width="600">
</p>

---

## 🏗️ Arquitetura: Por que Double DQN?

### 🔹 O Problema do DQN Clássico

O algoritmo **DQN tradicional** sofre de um **viés de superestimativa** (*Overestimation Bias*), o que significa que o agente tende a ser **excessivamente otimista** sobre ações em ambientes complexos. 

**No espaço, otimismo cego resulta em colisões desastrosas.**

**Causa do problema:**
- DQN usa a **mesma rede** para selecionar E avaliar a ação
- Isso leva a superestimação sistemática dos Q-Values
- Agente escolhe ações subótimas com alta confiança

---

### 🔹 A Solução: Double DQN

Para resolver isso, implementamos a arquitetura **Double DQN**, que **separa a seleção da ação da avaliação da ação**. Utilizamos duas redes neurais:

**1. Rede Local (Main Network):**
- Seleciona qual é a **melhor ação** a ser tomada no próximo estado
- Atualizada a cada passo de treinamento

**2. Rede Alvo (Target Network):**
- Avalia qual é o **valor real (Q-Value)** dessa ação específica
- Atualizada periodicamente (soft update)

**Equação de Bellman Ajustada:**

$$Y = R + \gamma Q_{alvo}(S', \arg\max_{a} Q_{local}(S', a))$$

**Onde:**
- `R` = Recompensa imediata
- `γ` (gamma) = Fator de desconto
- `arg max Q_local` = Ação selecionada pela rede local
- `Q_alvo` = Valor avaliado pela rede alvo

**Benefício:**
- Reduz superestimação de Q-Values
- Melhora estabilidade do treinamento
- Convergência mais confiável

---

## 🔧 Técnicas de Engenharia Implementadas

### 🔹 1. Rede Neural Profunda

**Arquitetura Multi-Layer Perceptron (MLP):**
- **3 camadas ocultas:** `256 → 256 → 128` neurônios
- **Ativação:** ReLU em todas as camadas ocultas
- **Input:** 8 variáveis de estado (espaço de observação contínuo)
- **Output:** 4 Q-Values (uma para cada ação)

**Por que essa arquitetura:**
- ✅ Capacidade de lidar com física complexa do Box2D
- ✅ Captura não-linearidades da dinâmica de voo
- ✅ Suficientemente profunda sem overfitting

---

### 🔹 2. Experience Replay

**Buffer circular** para quebrar a correlação temporal das amostras de treinamento:

- Armazena experiências (estado, ação, recompensa, próximo estado)
- Amostragem aleatória para treinamento em batches
- Desacopla sequência temporal dos dados

---

### 🔹 3. Huber Loss (Smooth L1)

**Função de perda robusta** contra *outliers* durante o cálculo do **Erro de Diferença Temporal (TD Error)**:

- Age como **MSE** para erros pequenos
- Age como **MAE** para erros grandes
- Previne explosão de gradientes

---

## ⚙️ Instalação e Requisitos

Este projeto utiliza a **engine de física Box2D**, que exige **compilação C++ nativa** através do SWIG. Recomenda-se o uso do **Conda**.

### 🔹 1. Instalação do ambiente e compilador C++

```bash
conda create -n rl-dev python=3.10 -y
conda activate rl-dev
conda install swig -y
```

### 🔹 2. Instalação das dependências Python

**PyTorch (CPU-Only):**

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

**Gymnasium com Box2D:**

```bash
pip install gymnasium[box2d] numpy matplotlib imageio
```

> **Nota:** O `swig` é **essencial** para compilar os bindings do Box2D. Sem ele, a instalação falhará.

---

## 🚀 Como Usar

### 🔹 1. Treinamento

Inicia o treinamento do zero, salva os pesos e plota o gráfico de convergência:

```bash
python train.py
```

**O que acontece:**
- Treina até atingir média de 200 pontos (últimos 100 episódios)
- Salva checkpoint em `checkpoints/modelo_treinado.pth`
- Gera curva de aprendizado em `assets/curva_aprendizado.png`

---

### 🔹 2. Avaliação

Abre o **renderizador do Gymnasium** para assistir a nave pousar:

```bash
python evaluate.py
```

**O que acontece:**
- Carrega pesos de `checkpoints/modelo_treinado.pth`
- Abre janela gráfica do ambiente
- Agente pousa usando rede neural (sem exploração)
- Você assiste o pouso em tempo real

---

### 🔹 3. Gravação

Gera um novo **GIF** do modelo na pasta `assets/`:

```bash
python record_gif.py
```

**Output:**
- GIF salvo em `assets/lunar_lander_ddqn.gif`
- Gravação em background (RGB Array)
- Útil para demonstrações e portfólio

---

## 🚀 Roadmap: Próximos Passos

### 🔹 1. Algoritmos Avançados

- [ ] Dueling DDQN
- [ ] Prioritized Experience Replay
- [ ] Noisy Networks

### 🔹 2. Ambientes Mais Complexos

- [ ] BipedalWalker
- [ ] CarRacing
- [ ] MuJoCo (controle contínuo)

### 🔹 3. Policy Gradient Methods

- [ ] Actor-Critic (A2C/A3C)
- [ ] Proximal Policy Optimization (PPO)
- [ ] Soft Actor-Critic (SAC)

### 🔹 4. Otimizações

- [ ] Hyperparameter tuning (Optuna)
- [ ] Parallel environment training
- [ ] Tensorboard logging

---

## ✅ Principais Aprendizados

- **Double DQN:** Reduz superestimação de Q-Values
- **MLP Profundo:** Necessário para física complexa (Box2D)
- **Experience Replay:** Crucial para estabilidade
- **Huber Loss:** Robustez contra outliers
- **Soft Update:** Estabiliza target network
- **Box2D:** Simulação física realista para RL

---

## 🎯 Conclusão

O **PyTorch LunarLander Double DQN** demonstra com sucesso a implementação de um agente de **Deep Reinforcement Learning** usando **DDQN**, resolvendo o ambiente LunarLander-v3 com convergência consistente para **média de 200+ pontos**.

**Conquistas:**
- ✅ Implementação completa do zero (sem bibliotecas de alto nível)
- ✅ Convergência estável e reproduzível
- ✅ Superação do viés de superestimação do DQN clássico
- ✅ Arquitetura profunda (256→256→128) para física complexa

**Conceitos Demonstrados:**
- 🧠 Double Q-Learning e separação seleção/avaliação
- 🎯 Aproximação de funções com redes neurais profundas
- 🔄 Estabilização de treinamento em RL
- 📊 Análise de convergência com média móvel

Este projeto serve como **evolução natural** do CartPole DQN e pode ser expandido para ambientes de controle contínuo mais complexos.

---

## 📌 Autor

**Álvaro Braz**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/alvaro-braz-cunha)

Projeto desenvolvido para fins de **estudo, pesquisa e portfólio profissional em Deep Reinforcement Learning**.