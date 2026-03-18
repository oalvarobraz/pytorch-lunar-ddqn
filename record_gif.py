import gymnasium as gym
import torch
import imageio
import os
from src.model import LunarMind

def main():
    print("Iniciando gravação para o GitHub...")
    
    env = gym.make('LunarLander-v3', render_mode="rgb_array")
    
    tamanho_estado = env.observation_space.shape[0]
    numero_acoes = env.action_space.n

    modelo = LunarMind(input_dim=tamanho_estado, output_dim=numero_acoes)
    modelo.load_state_dict(torch.load("checkpoints/lunarmind_pesos.pth"))
    modelo.eval()

    frames = []
    estado, info = env.reset()
    done = False
    pontuacao = 0

    print("Gravando o pouso perfeito...")

    while not done:
        frame = env.render()
        frames.append(frame)

        estado_tensor = torch.tensor(estado, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            acao = torch.argmax(modelo(estado_tensor)).item()
        
        estado, recompensa, finalizado, truncado, info = env.step(acao)
        done = finalizado or truncado
        pontuacao += recompensa

        # Impede que grave por muito tempo (o LunarLander encerra em 1000 steps max)
        if len(frames) > 800:
            break

    env.close()

    os.makedirs('assets', exist_ok=True)
    caminho_gif = 'assets/lunar_lander_ddqn.gif'
    
    print(f"Costurando {len(frames)} frames. Aguarde...")
    imageio.mimsave(caminho_gif, frames, fps=30)
    print(f"Sucesso! GIF salvo em: {caminho_gif}")

if __name__ == "__main__":
    main()