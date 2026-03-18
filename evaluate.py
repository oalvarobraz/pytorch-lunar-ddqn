import gymnasium as gym
import torch
import time
from src.model import LunarMind

def main():
    print("Iniciando a Torre de Controle... Preparando lançamento.")
    
    env = gym.make('LunarLander-v3', render_mode="human")
    
    tamanho_estado = env.observation_space.shape[0]
    numero_acoes = env.action_space.n

    # Instancia o nosso cérebro lunar
    modelo = LunarMind(input_dim=tamanho_estado, output_dim=numero_acoes)
    
    caminho_salvamento = "checkpoints/lunarmind_pesos.pth"
    try:
        modelo.load_state_dict(torch.load(caminho_salvamento))
        modelo.eval()
        print("Piloto Automático carregado com sucesso!\n")
    except FileNotFoundError:
        print("Erro: Cadê os pesos da rede? Treine o modelo primeiro.")
        return

    EPISODIOS_TESTE = 3
    
    for e in range(EPISODIOS_TESTE):
        estado, info = env.reset()
        pontuacao = 0
        done = False

        print(f"Lançamento {e+1} autorizado...")

        while not done:
            env.render()
            time.sleep(0.02) # Para não rodar rápido demais na tela

            estado_tensor = torch.tensor(estado, dtype=torch.float32).unsqueeze(0)
            
            with torch.no_grad():
                output = modelo(estado_tensor)
                acao = torch.argmax(output).item()
            
            estado, recompensa, finalizado, truncado, info = env.step(acao)
            done = finalizado or truncado
            pontuacao += recompensa

        print(f"Desempenho do Pouso {e+1}: {pontuacao:.1f} pontos.")

    print("\nTestes concluídos. Fechando ambiente.")
    env.close()

if __name__ == "__main__":
    main()