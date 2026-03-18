import os
import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
from collections import deque

from src.model import LunarMind
from src.agent import Agente

def main():
    print("Iniciando a Missão Apollo (LunarLander-v2)...")
    
    EPISODIOS = 2000
    TAMANHO_LOTE = 64
    MEMORIA_MAXIMA = 100000
    TAXA_APRENDIZADO = 0.0005
    FREQUENCIA_ATUALIZACAO_ALVO = 10 

    env = gym.make('LunarLander-v3')
    tamanho_estado = env.observation_space.shape[0]
    numero_acoes = env.action_space.n

    modelo = LunarMind(input_dim=tamanho_estado, output_dim=numero_acoes)
    modelo_alvo = LunarMind(input_dim=tamanho_estado, output_dim=numero_acoes)
    modelo_alvo.load_state_dict(modelo.state_dict())
    
    otimizador = optim.Adam(modelo.parameters(), lr=TAXA_APRENDIZADO)
    funcao_perda = nn.SmoothL1Loss()
    
    memoria = deque(maxlen=MEMORIA_MAXIMA)

    agente = Agente(
        tamanho_estado=tamanho_estado,
        numero_acoes=numero_acoes,
        carMind=modelo,
        carMind_alvo=modelo_alvo,
        memoria=memoria,
        gamma=0.99,
        epsilon=1.0,
        epsilon_min=0.01,
        epsilon_decay=0.995,
        otimizador=otimizador,
        funcao_perda=funcao_perda
    )

    historico_pontuacoes = []

    for e in range(EPISODIOS):
        estado, info = env.reset()
        pontuacao = 0

        while True:
            acao = agente.agir(estado)
            proximo_estado, recompensa, finalizado, truncado, info = env.step(acao)
            done = finalizado or truncado

            agente.lembrar(estado, acao, recompensa, proximo_estado, float(finalizado))
            
            estado = proximo_estado
            pontuacao += recompensa

            agente.treinar_lote(TAMANHO_LOTE)

            if done:
                historico_pontuacoes.append(pontuacao)
                media_100 = np.mean(historico_pontuacoes[-100:]) if len(historico_pontuacoes) >= 100 else np.mean(historico_pontuacoes)
                print(f"Ep: {e+1}/{EPISODIOS} | Pts: {pontuacao:.1f} | Média(100): {media_100:.1f} | Eps: {agente.epsilon:.3f}")
                break
                
        if agente.epsilon > agente.epsilon_min:
            agente.epsilon *= agente.epsilon_decay

        if e % FREQUENCIA_ATUALIZACAO_ALVO == 0:
            agente.atualizar_rede_alvo()
                
        # Condição de vitória do LunarLander: Média de 200 pontos nos últimos 100 episódios
        if len(historico_pontuacoes) >= 100 and np.mean(historico_pontuacoes[-100:]) >= 200.0:
            print(f"\nPOUSO PERFEITO! Problema resolvido no episódio {e+1}!")
            break

    # Salvando os artefatos da missão
    os.makedirs('checkpoints', exist_ok=True)
    caminho_salvamento = "checkpoints/lunarmind_pesos.pth"
    torch.save(modelo.state_dict(), caminho_salvamento)
    print(f"\nPesos salvos em: {caminho_salvamento}")

    os.makedirs('assets', exist_ok=True)
    plt.figure(figsize=(12, 6))
    plt.plot(historico_pontuacoes, color='blue', alpha=0.5, label='Pontuação Bruta')
    
    # Plotando a média móvel para visualizarmos a tendência
    medias_moveis = [np.mean(historico_pontuacoes[max(0, i-100):(i+1)]) for i in range(len(historico_pontuacoes))]
    plt.plot(medias_moveis, color='red', linewidth=2, label='Média de 100 Episódios')
    
    plt.axhline(y=200, color='green', linestyle='--', alpha=0.8, label='Meta (+200 pts)')
    plt.title('Curva de Aprendizado - DDQN Lunar Lander')
    plt.xlabel('Episódios')
    plt.ylabel('Pontuação')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('assets/curva_aprendizado.png')

    env.close()

if __name__ == "__main__":
    main()