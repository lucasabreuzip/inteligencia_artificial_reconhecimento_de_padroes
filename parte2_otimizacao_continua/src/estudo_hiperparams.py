"""
Parte 2 — Otimização Contínua: Estudo de Hiperparâmetros (opcional).

Varia hiperparâmetros do AG e PSO na função 4 (Rastrigin — multimodal).
Salva heatmaps em figuras/.

Execução: python src/estudo_hiperparams.py
"""

import sys
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(__file__))
from funcoes_objetivo import funcao_4
from ag_real import AGReal
from pso import PSO

DIR_FIGURAS = os.path.join(os.path.dirname(__file__), '..', 'figuras')
os.makedirs(DIR_FIGURAS, exist_ok=True)

R = 30  # rodadas por combinação


def estudar_ag(f, bounds, tipo):
    """Varia pop_size e taxa_mutacao para o AG."""
    pop_sizes = [20, 50, 100]
    taxas_mut = [0.05, 0.10, 0.20]
    resultados = np.zeros((len(pop_sizes), len(taxas_mut)))

    print("\n[AG] Estudo de hiperparâmetros na f4 (Rastrigin)...")
    for i, pop in enumerate(pop_sizes):
        for j, taxa in enumerate(taxas_mut):
            f_bests = []
            for r in range(R):
                ag = AGReal(pop_size=pop, taxa_mutacao=taxa,
                            max_geracoes=500, seed=r)
                _, f_b, _, _ = ag.otimizar(f, bounds, tipo)
                f_bests.append(f_b)
            media = np.mean(f_bests)
            resultados[i, j] = round(media, 4)
            print(f"  pop={pop}, mut={taxa}: f_média={media:.4f}")

    # Heatmap
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(resultados, annot=True, fmt='.4f', cmap='viridis_r',
                xticklabels=[str(t) for t in taxas_mut],
                yticklabels=[str(p) for p in pop_sizes], ax=ax)
    ax.set_xlabel('Taxa de Mutação')
    ax.set_ylabel('Tamanho da População')
    ax.set_title('AG — f4 Rastrigin: Média de f* (30 rodadas)')
    plt.tight_layout()
    caminho = os.path.join(DIR_FIGURAS, 'heatmap_hiperparams_ag.png')
    plt.savefig(caminho, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Heatmap AG salvo em {caminho}")
    return resultados


def estudar_pso(f, bounds, tipo):
    """Varia n_particulas e w (inércia) para o PSO."""
    n_parts = [20, 30, 50]
    ws = [0.4, 0.7, 0.9]
    resultados = np.zeros((len(n_parts), len(ws)))

    print("\n[PSO] Estudo de hiperparâmetros na f4 (Rastrigin)...")
    for i, n in enumerate(n_parts):
        for j, w in enumerate(ws):
            f_bests = []
            for r in range(R):
                pso = PSO(n_particulas=n, w=w, max_iter=500, seed=r)
                _, f_b, _, _ = pso.otimizar(f, bounds, tipo)
                f_bests.append(f_b)
            media = np.mean(f_bests)
            resultados[i, j] = round(media, 4)
            print(f"  n={n}, w={w}: f_média={media:.4f}")

    # Heatmap
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(resultados, annot=True, fmt='.4f', cmap='viridis_r',
                xticklabels=[str(w) for w in ws],
                yticklabels=[str(n) for n in n_parts], ax=ax)
    ax.set_xlabel('Inércia (w)')
    ax.set_ylabel('Número de Partículas')
    ax.set_title('PSO — f4 Rastrigin: Média de f* (30 rodadas)')
    plt.tight_layout()
    caminho = os.path.join(DIR_FIGURAS, 'heatmap_hiperparams_pso.png')
    plt.savefig(caminho, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Heatmap PSO salvo em {caminho}")
    return resultados


if __name__ == "__main__":
    print("=" * 55)
    print("ESTUDO DE HIPERPARÂMETROS — FUNÇÃO 4 (RASTRIGIN)")
    print("=" * 55)

    f, bounds, tipo, nome = funcao_4()
    print(f"Função: {nome}, tipo={tipo}imização")

    res_ag = estudar_ag(f, bounds, tipo)
    res_pso = estudar_pso(f, bounds, tipo)

    print("\n=== RESUMO ===")
    print(f"  AG  — menor média: {res_ag.min():.4f}")
    print(f"  PSO — menor média: {res_pso.min():.4f}")
    print("Heatmaps salvos em figuras/")
