# 🚀 PyTorch LunarLander Double DQN: Lunar Landing Control

> **Status:** Completed ✅  
> **Algorithm:** Double DQN (DDQN)  
> **Environment:** LunarLander-v3 (Gymnasium)  
> **Convergence Target:** Average of 200 points (last 100 episodes)

This repository contains a **from-scratch** implementation of a **Deep Reinforcement Learning** agent using the **Double Deep Q-Network (DDQN)** algorithm. The agent's goal is to control the thrusters of a lunar module to perform a **soft landing between two flags** in the `LunarLander-v3` environment, overcoming the limitations of classic DQN.

![Python](https://img.shields.io/badge/Python-3.10-blue?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Gymnasium](https://img.shields.io/badge/Gymnasium-LunarLander_v3-lightgrey?style=for-the-badge)
![Physics](https://img.shields.io/badge/Physics_Engine-Box2D-orange?style=for-the-badge)

---

## 🗂️ Project Structure

```text
pytorch-lunarlander-ddqn/
│
├── assets/
│   ├── lunar_lander_ddqn.gif    # Demo of the agent in action
│   └── curva_aprendizado.png    # Convergence plot
│
├── checkpoints/
│   └── modelo_treinado.pth      # Trained neural network weights
│
├── src/
│   ├── agent.py                 # DDQN logic, Epsilon-greedy and Optimizer
│   └── model.py                 # Neural Network architecture (LunarMind)
│
├── train.py                     # Training loop and plot generation
├── evaluate.py                  # Script for human viewing of the landing
├── record_gif.py                # Recording script (RGB Array)
│
├── requirements.txt             # Project dependencies
├── .gitignore                   # Git settings
│
└── README.md                    # This file
```

---

## 🛠️ Technologies Used

### 🔹 Deep Learning & RL

- **PyTorch:** Deep Learning framework
- **Gymnasium:** RL environments (successor to OpenAI Gym)
- **Double DQN:** An evolution of DQN with reduced bias

### 🔹 Physics & Simulation

- **Box2D:** 2D physics engine for realistic simulation
- **SWIG:** Compiler for C++ bindings (required by Box2D)

### 🔹 Processing & Visualization

- **NumPy:** Numerical operations
- **Matplotlib:** Learning curve visualization
- **Imageio:** GIF recording

---

## 🧠 About the Project

### 🔹 The Problem: LunarLander-v3

**Goal:**
- Land the lunar module softly between two flags
- Minimize fuel usage
- Avoid collisions and tipping over

**Available Actions (4 discrete):**
- `0`: No thruster active
- `1`: **Left** side thruster
- `2`: **Main** thruster (upward)
- `3`: **Right** side thruster

**Observations (State - 8 continuous variables):**
- X and Y position
- X and Y velocity
- Angle and angular velocity
- Left leg contact (boolean)
- Right leg contact (boolean)

**Reward System:**
- **Soft landing:** +100 to +140 points
- **Crash:** -100 points
- **Fuel usage:** Proportional penalty
- **Each frame in the air:** -0.3 points (encourages a fast landing)

**"Solved" Target:**
- **Average of 200 points** over the last 100 episodes

---

## 🌕 Agent in Action (Post-Training)

<p align="center">
  <img src="assets/lunar_lander_ddqn.gif" alt="Trained LunarLander Agent" width="400">
</p>

*The GIF shows the agent using its **main and side thrusters** to stabilize the descent and counteract gravity, operating **purely on the predictions of the local neural network**.*

---

## 📈 Learning Curve and Convergence

The environment is considered **solved** when the agent reaches a **moving average of 200 points over the last 100 episodes**. The plot below shows the evolution of the raw score and the moving average, demonstrating the **mathematical stability** achieved by the DDQN algorithm.

<p align="center">
  <img src="assets/curva_aprendizado.png" alt="LunarLander Learning Curve" width="600">
</p>

---

## 🏗️ Architecture: Why Double DQN?

### 🔹 The Problem with Classic DQN

The **traditional DQN** algorithm suffers from **Overestimation Bias**, which means the agent tends to be **overly optimistic** about actions in complex environments. 

**In space, blind optimism results in disastrous collisions.**

**Cause of the problem:**
- DQN uses the **same network** to select AND evaluate the action
- This leads to systematic overestimation of Q-Values
- The agent picks suboptimal actions with high confidence

---

### 🔹 The Solution: Double DQN

To solve this, we implemented the **Double DQN** architecture, which **decouples action selection from action evaluation**. We use two neural networks:

**1. Local Network (Main Network):**
- Selects the **best action** to take in the next state
- Updated at every training step

**2. Target Network:**
- Evaluates the **true value (Q-Value)** of that specific action
- Updated periodically (soft update)

**Adjusted Bellman Equation:**

$$Y = R + \gamma Q_{target}(S', \arg\max_{a} Q_{local}(S', a))$$

**Where:**
- `R` = Immediate reward
- `γ` (gamma) = Discount factor
- `arg max Q_local` = Action selected by the local network
- `Q_target` = Value evaluated by the target network

**Benefit:**
- Reduces Q-Value overestimation
- Improves training stability
- More reliable convergence

---

## 🔧 Implemented Engineering Techniques

### 🔹 1. Deep Neural Network

**Multi-Layer Perceptron (MLP) Architecture:**
- **3 hidden layers:** `256 → 256 → 128` neurons
- **Activation:** ReLU on all hidden layers
- **Input:** 8 state variables (continuous observation space)
- **Output:** 4 Q-Values (one for each action)

**Why this architecture:**
- ✅ Capacity to handle Box2D's complex physics
- ✅ Captures the non-linearities of flight dynamics
- ✅ Deep enough without overfitting

---

### 🔹 2. Experience Replay

**Circular buffer** to break the temporal correlation of the training samples:

- Stores experiences (state, action, reward, next state)
- Random sampling for batch training
- Decouples the temporal sequence of the data

---

### 🔹 3. Huber Loss (Smooth L1)

**A loss function that is robust** to *outliers* when computing the **Temporal Difference Error (TD Error)**:

- Acts like **MSE** for small errors
- Acts like **MAE** for large errors
- Prevents exploding gradients

---

## ⚙️ Installation and Requirements

This project uses the **Box2D physics engine**, which requires **native C++ compilation** through SWIG. Using **Conda** is recommended.

### 🔹 1. Installing the environment and C++ compiler

```bash
conda create -n rl-dev python=3.10 -y
conda activate rl-dev
conda install swig -y
```

### 🔹 2. Installing the Python dependencies

**PyTorch (CPU-Only):**

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

**Gymnasium with Box2D:**

```bash
pip install gymnasium[box2d] numpy matplotlib imageio
```

> **Note:** `swig` is **essential** to compile the Box2D bindings. Without it, the installation will fail.

---

## 🚀 Usage

### 🔹 1. Training

Starts training from scratch, saves the weights and plots the convergence graph:

```bash
python train.py
```

**What happens:**
- Trains until it reaches an average of 200 points (last 100 episodes)
- Saves a checkpoint to `checkpoints/modelo_treinado.pth`
- Generates the learning curve at `assets/curva_aprendizado.png`

---

### 🔹 2. Evaluation

Opens the **Gymnasium renderer** so you can watch the lander touch down:

```bash
python evaluate.py
```

**What happens:**
- Loads the weights from `checkpoints/modelo_treinado.pth`
- Opens the environment's graphical window
- The agent lands using the neural network (no exploration)
- You watch the landing in real time

---

### 🔹 3. Recording

Generates a new **GIF** of the model in the `assets/` folder:

```bash
python record_gif.py
```

**Output:**
- GIF saved to `assets/lunar_lander_ddqn.gif`
- Background recording (RGB Array)
- Useful for demos and portfolios

---

## 🚀 Roadmap: Next Steps

### 🔹 1. Advanced Algorithms

- [ ] Dueling DDQN
- [ ] Prioritized Experience Replay
- [ ] Noisy Networks

### 🔹 2. More Complex Environments

- [ ] BipedalWalker
- [ ] CarRacing
- [ ] MuJoCo (continuous control)

### 🔹 3. Policy Gradient Methods

- [ ] Actor-Critic (A2C/A3C)
- [ ] Proximal Policy Optimization (PPO)
- [ ] Soft Actor-Critic (SAC)

### 🔹 4. Optimizations

- [ ] Hyperparameter tuning (Optuna)
- [ ] Parallel environment training
- [ ] Tensorboard logging

---

## ✅ Key Takeaways

- **Double DQN:** Reduces Q-Value overestimation
- **Deep MLP:** Necessary for complex physics (Box2D)
- **Experience Replay:** Crucial for stability
- **Huber Loss:** Robustness to outliers
- **Soft Update:** Stabilizes the target network
- **Box2D:** Realistic physics simulation for RL

---

## 🎯 Conclusion

**PyTorch LunarLander Double DQN** successfully demonstrates the implementation of a **Deep Reinforcement Learning** agent using **DDQN**, solving the LunarLander-v3 environment with consistent convergence to an **average of 200+ points**.

**Achievements:**
- ✅ Complete from-scratch implementation (no high-level libraries)
- ✅ Stable and reproducible convergence
- ✅ Overcame the overestimation bias of classic DQN
- ✅ Deep architecture (256→256→128) for complex physics

**Concepts Demonstrated:**
- 🧠 Double Q-Learning and selection/evaluation decoupling
- 🎯 Function approximation with deep neural networks
- 🔄 Training stabilization in RL
- 📊 Convergence analysis with a moving average

This project serves as a **natural evolution** of the CartPole DQN and can be extended to more complex continuous-control environments.

---

## 📌 Author

**Álvaro Braz**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/alvaro-braz-cunha)

Project developed for **study, research and professional portfolio purposes in Deep Reinforcement Learning**.
