"""
Parte 2 — Otimização Contínua: Script de Experimento Principal.

Para cada uma das 6 funções e 2 algoritmos (AG-Real e PSO):
  - 100 rodadas independentes
  - Calcula estatísticas e moda (arredondamento para 4 casas decimais)
  - Salva tabela em resultados/tabela_otimizacao.csv
  - Gera curvas de convergência e superfícies 3D

Execução: python src/experimento.py
"""

import sys
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import cm
from collections import Counter
from typing import List, Tuple
import warnings
warnings.filterwarnings('ignore')

# Permitir importações locais
sys.path.insert(0, os.path.dirname(__file__))
from funcoes_objetivo import get_todas_funcoes
from ag_real import AGReal
from pso import PSO

# Diretórios de saída
DIR_FIGURAS = os.path.join(os.path.dirname(__file__), '..', 'figuras')
DIR_RESULTADOS = os.path.join(os.path.dirname(__file__), '..', 'resultados')
os.makedirs(DIR_FIGURAS, exist_ok=True)
os.makedirs(DIR_RESULTADOS, exist_ok=True)

R = 100  # número de rodadas


def calcular_moda(valores: List[float], casas: int = 4) -> float:
    """Moda após arredondamento para `casas` casas decimais."""
    arredondados = [round(v, casas) for v in valores]
    contagem = Counter(arredondados)
    return contagem.most_common(1)[0][0]


def calcular_moda_vetor(vetores: List[np.ndarray], casas: int = 4) -> np.ndarray:
    """Moda componente a componente de uma lista de vetores."""
    arr = np.array(vetores)
    modas = []
    for d in range(arr.shape[1]):
        modas.append(calcular_moda(arr[:, d].tolist(), casas))
    return np.array(modas)


def plotar_convergencia(historicos: List[List[float]], nome_funcao: str,
                        nome_algo: str, idx_f: int, sufixo: str) -> None:
    """Plota curva de convergência com média ± std."""
    # Padronizar comprimento
    max_len = max(len(h) for h in historicos)
    arr = np.full((len(historicos), max_len), np.nan)
    for i, h in enumerate(historicos):
        arr[i, :len(h)] = h
        # Propagar último valor
        arr[i, len(h):] = h[-1]

    media = np.nanmean(arr, axis=0)
    std = np.nanstd(arr, axis=0)
    xs = np.arange(max_len)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(xs, media, label='Média', color='blue')
    ax.fill_between(xs, media - std, media + std, alpha=0.3,
                    color='blue', label='± Desvio Padrão')
    ax.set_xlabel('Geração / Iteração')
    ax.set_ylabel('Valor da Função')
    ax.set_title(f'Convergência — {nome_funcao} | {nome_algo}')
    ax.legend()
    ax.grid(True, alpha=0.3)

    caminho = os.path.join(DIR_FIGURAS, f'convergencia_f{idx_f}_{sufixo}.png')
    plt.savefig(caminho, dpi=150, bbox_inches='tight')
    plt.close()


def plotar_superficie(f, bounds, nome_funcao, idx_f, x_best=None) -> None:
    """Surface plot 3D com scatter da melhor solução."""
    n_pts = 80
    x1 = np.linspace(bounds[0][0], bounds[0][1], n_pts)
    x2 = np.linspace(bounds[1][0], bounds[1][1], n_pts)
    X1, X2 = np.meshgrid(x1, x2)
    Z = np.array([[f(np.array([a, b])) for a in x1] for b in x2])

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_surface(X1, X2, Z, cmap=cm.viridis, alpha=0.7)

    if x_best is not None:
        z_best = f(x_best)
        ax.scatter([x_best[0]], [x_best[1]], [z_best],
                   color='red', s=100, zorder=5, label='Melhor solução')
        ax.legend()

    ax.set_xlabel('x₁')
    ax.set_ylabel('x₂')
    ax.set_zlabel('f(x)')
    ax.set_title(f'Superfície — {nome_funcao}')

    caminho = os.path.join(DIR_FIGURAS, f'superficie_f{idx_f}.png')
    plt.savefig(caminho, dpi=150, bbox_inches='tight')
    plt.close()


def executar_experimento() -> pd.DataFrame:
    """Executa todas as rodadas e retorna DataFrame com resultados."""
    funcoes = get_todas_funcoes()
    algoritmos = {
        'AG': lambda seed: AGReal(pop_size=50, max_geracoes=1000, seed=seed),
        'PSO': lambda seed: PSO(n_particulas=30, max_iter=1000, seed=seed),
    }
    sufixos = {'AG': 'ag', 'PSO': 'pso'}

    linhas = []

    for i, (f, bounds, tipo, nome) in enumerate(funcoes, 1):
        print(f"\n--- Função {i}: {nome} ({tipo}imização) ---")
        melhor_x_global = None
        melhor_f_global = None

        for nome_algo, criar_algo in algoritmos.items():
            print(f"  [{nome_algo}] Rodando {R} execuções...", end='', flush=True)

            x_bests = []
            f_bests = []
            historicos = []
            iters_conv = []

            for r in range(R):
                algo = criar_algo(seed=r)
                x_b, f_b, hist, it_c = algo.otimizar(f, bounds, tipo)
                x_bests.append(x_b)
                f_bests.append(f_b)
                historicos.append(hist)
                iters_conv.append(it_c)

            # Estatísticas
            f_arr = np.array(f_bests)
            if tipo == 'min':
                f_media = f_arr.mean()
                f_std = f_arr.std()
                f_min = f_arr.min()
                f_max = f_arr.max()
                idx_melhor = np.argmin(f_arr)
            else:
                f_media = f_arr.mean()
                f_std = f_arr.std()
                f_min = f_arr.min()
                f_max = f_arr.max()
                idx_melhor = np.argmax(f_arr)

            x_moda = calcular_moda_vetor(x_bests)
            f_moda = calcular_moda(f_bests)
            iter_media = np.mean(iters_conv)

            # Guardar melhor para superfície
            x_candidato = x_bests[idx_melhor]
            f_candidato = f_bests[idx_melhor]
            if melhor_x_global is None:
                melhor_x_global = x_candidato
                melhor_f_global = f_candidato
            else:
                if tipo == 'min' and f_candidato < melhor_f_global:
                    melhor_x_global = x_candidato
                    melhor_f_global = f_candidato
                elif tipo == 'max' and f_candidato > melhor_f_global:
                    melhor_x_global = x_candidato
                    melhor_f_global = f_candidato

            x_moda_str = f"[{x_moda[0]:.4f}, {x_moda[1]:.4f}]"

            linhas.append({
                'Função': f'f{i}',
                'Nome': nome,
                'Algoritmo': nome_algo,
                'x_moda': x_moda_str,
                'f_moda': round(f_moda, 4),
                'f_média': round(f_media, 4),
                'f_std': round(f_std, 4),
                'f_min': round(f_min, 4),
                'f_max': round(f_max, 4),
                'iter_média_convergência': round(iter_media, 1),
            })

            # Curva de convergência
            plotar_convergencia(historicos, nome, nome_algo, i, sufixos[nome_algo])

            print(f" OK | f* moda={f_moda:.4f}, média={f_media:.4f}±{f_std:.4f}")

        # Superfície (uma por função, com melhor solução global)
        plotar_superficie(f, bounds, nome, i, melhor_x_global)

    df = pd.DataFrame(linhas)
    return df


if __name__ == "__main__":
    print("=" * 60)
    print("EXPERIMENTO — PARTE 2: OTIMIZAÇÃO CONTÍNUA")
    print("=" * 60)

    df = executar_experimento()

    # Salvar CSV
    caminho_csv = os.path.join(DIR_RESULTADOS, 'tabela_otimizacao.csv')
    df.to_csv(caminho_csv, index=False, encoding='utf-8-sig')

    # Imprimir no terminal
    print("\n\n=== TABELA DE RESULTADOS ===\n")
    try:
        print(df.to_markdown(index=False))
    except Exception:
        print(df.to_string(index=False))

    print(f"\nTabela salva em: {caminho_csv}")

    # Copiar figuras para relatório
    import shutil
    dir_rel = os.path.join(os.path.dirname(__file__), '..', '..', 'relatorio', 'figuras')
    os.makedirs(dir_rel, exist_ok=True)
    for arq in os.listdir(DIR_FIGURAS):
        if arq.endswith('.png'):
            shutil.copy2(os.path.join(DIR_FIGURAS, arq),
                         os.path.join(dir_rel, arq))

    print("\n=== RESUMO EXECUTIVO — PARTE 2 ===")
    print(f"  Total de experimentos: 6 funções × 2 algoritmos × {R} rodadas = {6*2*R}")
    for _, row in df.iterrows():
        print(f"  {row['Função']} ({row['Algoritmo']}): f_moda={row['f_moda']}, "
              f"média±std={row['f_média']}±{row['f_std']}")
