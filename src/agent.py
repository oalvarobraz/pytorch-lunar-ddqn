import random
import torch
import torch.nn as nn
import numpy as np

class Agente():
    def __init__(self, tamanho_estado, numero_acoes, carMind, carMind_alvo, memoria, gamma, epsilon, epsilon_min, epsilon_decay, otimizador, funcao_perda):
        self.tamanho_estado = tamanho_estado
        self.numero_acoes = numero_acoes
        self.carMind = carMind
        self.carMind_alvo = carMind_alvo
        self.memoria = memoria
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.otimizador = otimizador
        self.funcao_perda = funcao_perda

    def atualizar_rede_alvo(self):
        self.carMind_alvo.load_state_dict(self.carMind.state_dict())

    def agir(self, estado):
        if random.random() <= self.epsilon:
            return random.randint(0, self.numero_acoes - 1)
        else:
            estado_tensor = torch.tensor(estado, dtype=torch.float32).unsqueeze(0)
            
            with torch.no_grad():
                output = self.carMind(estado_tensor)
            
            return torch.argmax(output).item()
    
    def lembrar(self, estado, acao, recompensa, proximo_estado, done):
        self.memoria.append((estado, acao, recompensa, proximo_estado, done))

    def treinar_lote(self, tamanho_lote):
        if len(self.memoria) < tamanho_lote:
            return
        
        lote = random.sample(self.memoria, tamanho_lote)
        
        estados, acoes, recompensas, proximos_estados, dones = zip(*lote)
        
        estados_t = torch.tensor(np.array(estados), dtype=torch.float32)
        proximos_estados_t = torch.tensor(np.array(proximos_estados), dtype=torch.float32)
        
        acoes_t = torch.tensor(acoes, dtype=torch.int64).unsqueeze(1) 
        recompensas_t = torch.tensor(recompensas, dtype=torch.float32).unsqueeze(1)
        dones_t = torch.tensor(dones, dtype=torch.float32).unsqueeze(1)
        
        q_valores_atuais = self.carMind(estados_t).gather(1, acoes_t)
        
        with torch.no_grad():
            acoes_selecionadas_no_passo_1 = torch.argmax(self.carMind(proximos_estados_t), dim=1).unsqueeze(1)
            q_valores_proximos = self.carMind_alvo(proximos_estados_t).gather(1, acoes_selecionadas_no_passo_1)
            
        q_valores_alvo = recompensas_t + (self.gamma * q_valores_proximos * (1 - dones_t))
        
        loss = self.funcao_perda(q_valores_atuais, q_valores_alvo)
        
        self.otimizador.zero_grad()
        loss.backward()
        self.otimizador.step()
        
    