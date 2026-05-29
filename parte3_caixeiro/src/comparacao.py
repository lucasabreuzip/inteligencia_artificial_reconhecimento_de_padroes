"""
Parte 3 — Caixeiro-Viajante 3D: Comparação AG vs ACO (30 execuções cada).

Gera:
  - resultados/tabela_comparacao_tsp.csv
  - figuras/convergencia_ag_vs_aco.png
  - figuras/rota_ag_3d.png
  - figuras/rota_aco_3d.png
  - figuras/boxplot_custos_tsp.png

Execução: python src/comparacao.py
"""

import sys
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(__file__))
from ag_tsp import AGTSP, carregar_pontos, calcular_matriz_distancias, calcular_custo
from aco_tsp import ACOTSP

DIR_FIGURAS = os.path.join(os.path.dirname(__file__), '..', 'figuras')
DIR_RESULTADOS = os.path.join(os.path.dirname(__file__), '..', 'resultados')
os.makedirs(DIR_FIGURAS, exist_ok=True)
os.makedirs(DIR_RESULTADOS, exist_ok=True)

R = 30  # execuções por algoritmo

# Cores por grupo para visualização
CORES_GRUPO = {0: 'black', 1: 'red', 2: 'blue', 3: 'green', 4: 'orange'}


def plotar_rota_3d(coords: np.ndarray, grupos: np.ndarray,
                   rota: np.ndarray, custo: float,
                   nome_algo: str, caminho_saida: str) -> None:
    """Plota melhor rota em 3D com scatter colorido por grupo."""
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')

    # Scatter por grupo
    for grp in np.unique(grupos):
        mask = grupos == grp
        cor = CORES_GRUPO.get(int(grp), 'gray')
        tamanho = 80 if grp == 0 else 20
        label = f'Grupo {int(grp)}' if grp > 0 else 'Origem'
        ax.scatter(coords[mask, 0], coords[mask, 1], coords[mask, 2],
                   c=cor, s=tamanho, label=label, zorder=3)

    # Desenhar rota
    rota_completa = np.concatenate([[0], rota, [0]])
    xs = coords[rota_completa, 0]
    ys = coords[rota_completa, 1]
    zs = coords[rota_completa, 2]
    ax.plot(xs, ys, zs, 'gray', alpha=0.4, linewidth=0.8)

    # Destaque na origem
    ax.scatter([coords[0, 0]], [coords[0, 1]], [coords[0, 2]],
               c='black', s=200, marker='*', zorder=5, label='Origem (★)')

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(f'Melhor Rota — {nome_algo}\nCusto = {custo:.2f}')
    ax.legend(loc='upper left', fontsize=8)
    plt.tight_layout()
    plt.savefig(caminho_saida, dpi=150, bbox_inches='tight')
    plt.close()


def plotar_convergencia_comparacao(hist_ag_lista, hist_aco_lista) -> None:
    """Curva média ± std de convergência para AG e ACO."""
    def padronizar(lista_hist):
        max_len = max(len(h) for h in lista_hist)
        arr = np.full((len(lista_hist), max_len), np.nan)
        for i, h in enumerate(lista_hist):
            arr[i, :len(h)] = h
            arr[i, len(h):] = h[-1]
        return arr

    arr_ag = padronizar(hist_ag_lista)
    arr_aco = padronizar(hist_aco_lista)

    fig, ax = plt.subplots(figsize=(10, 6))
    for arr, cor, label in [(arr_ag, 'blue', 'AG'), (arr_aco, 'red', 'ACO')]:
        media = np.nanmean(arr, axis=0)
        std = np.nanstd(arr, axis=0)
        xs = np.arange(len(media))
        ax.plot(xs, media, color=cor, label=label)
        ax.fill_between(xs, media - std, media + std, alpha=0.25, color=cor)

    ax.set_xlabel('Geração / Iteração')
    ax.set_ylabel('Melhor Custo da Rota')
    ax.set_title(f'Convergência AG vs ACO — TSP 3D ({R} execuções)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    caminho = os.path.join(DIR_FIGURAS, 'convergencia_ag_vs_aco.png')
    plt.savefig(caminho, dpi=150, bbox_inches='tight')
    plt.close()


def plotar_boxplot_custos(custos_ag, custos_aco) -> None:
    """Boxplot comparativo dos custos das 30 execuções."""
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.boxplot([custos_ag, custos_aco], labels=['AG', 'ACO'],
               patch_artist=True,
               boxprops=dict(facecolor='lightblue'),
               medianprops=dict(color='red', linewidth=2))
    ax.set_ylabel('Custo da Rota')
    ax.set_title(f'Distribuição de Custos — TSP 3D ({R} execuções)')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    caminho = os.path.join(DIR_FIGURAS, 'boxplot_custos_tsp.png')
    plt.savefig(caminho, dpi=150, bbox_inches='tight')
    plt.close()


def calcular_moda_geracoes(valores: list) -> float:
    arredondados = [round(v) for v in valores]
    return Counter(arredondados).most_common(1)[0][0]


if __name__ == "__main__":
    print("=" * 60)
    print("COMPARAÇÃO AG vs ACO — PROBLEMA DO CAIXEIRO-VIAJANTE 3D")
    print("=" * 60)

    caminho_csv = os.path.join(os.path.dirname(__file__), '..', 'data',
                               'ProblemaCaixeiroViajante.csv')
    coords, grupos = carregar_pontos(caminho_csv)
    n_pontos = len(coords)
    print(f"\nPontos: {n_pontos} | Grupos: {np.unique(grupos)}")

    print("Calculando matriz de distâncias 3D...")
    dist = calcular_matriz_distancias(coords)

    # ---- AG ----
    print(f"\n[AG] Executando {R} rodadas...")
    custos_ag, geracoes_ag, hist_ag_lista = [], [], []
    rota_ag_best, custo_ag_best = None, np.inf

    for r in range(R):
        ag = AGTSP(n_pop=100, max_geracoes=500, seed=r)
        rota, custo, hist, gen_conv = ag.otimizar(dist)
        custos_ag.append(custo)
        geracoes_ag.append(gen_conv)
        hist_ag_lista.append(hist)
        if custo < custo_ag_best:
            custo_ag_best = custo
            rota_ag_best = rota.copy()
        print(f"  r={r+1:02d}/{R} | custo={custo:.2f} | gen_conv={gen_conv}",
              end='\r')
    print(f"\n  Melhor AG: {custo_ag_best:.2f}")

    # ---- ACO ----
    print(f"\n[ACO] Executando {R} rodadas...")
    custos_aco, iters_aco, hist_aco_lista = [], [], []
    rota_aco_best, custo_aco_best = None, np.inf

    for r in range(R):
        aco = ACOTSP(n_formigas=30, max_iter=200, seed=r)
        rota, custo, hist, it_conv = aco.otimizar(dist)
        custos_aco.append(custo)
        iters_aco.append(it_conv)
        hist_aco_lista.append(hist)
        if custo < custo_aco_best:
            custo_aco_best = custo
            rota_aco_best = rota.copy()
        print(f"  r={r+1:02d}/{R} | custo={custo:.2f} | it_conv={it_conv}",
              end='\r')
    print(f"\n  Melhor ACO: {custo_aco_best:.2f}")

    # ---- Gráficos ----
    print("\nGerando gráficos...")

    plotar_convergencia_comparacao(hist_ag_lista, hist_aco_lista)
    print("  convergencia_ag_vs_aco.png")

    plotar_rota_3d(coords, grupos, rota_ag_best, custo_ag_best,
                   'AG-TSP', os.path.join(DIR_FIGURAS, 'rota_ag_3d.png'))
    print("  rota_ag_3d.png")

    plotar_rota_3d(coords, grupos, rota_aco_best, custo_aco_best,
                   'ACO-TSP', os.path.join(DIR_FIGURAS, 'rota_aco_3d.png'))
    print("  rota_aco_3d.png")

    plotar_boxplot_custos(custos_ag, custos_aco)
    print("  boxplot_custos_tsp.png")

    # ---- Tabela ----
    linhas = []
    for nome, custos, iters in [('AG', custos_ag, geracoes_ag),
                                 ('ACO', custos_aco, iters_aco)]:
        arr = np.array(custos)
        linhas.append({
            'Algoritmo': nome,
            'Melhor custo (min)': round(arr.min(), 2),
            'Custo médio': round(arr.mean(), 2),
            'Std': round(arr.std(), 2),
            'Moda de gerações': calcular_moda_geracoes(iters),
        })

    df = pd.DataFrame(linhas)
    caminho_csv_out = os.path.join(DIR_RESULTADOS, 'tabela_comparacao_tsp.csv')
    df.to_csv(caminho_csv_out, index=False, encoding='utf-8-sig')

    print("\n=== TABELA COMPARATIVA TSP ===\n")
    try:
        print(df.to_markdown(index=False))
    except Exception:
        print(df.to_string(index=False))

    print(f"\nTabela salva em: {caminho_csv_out}")

    # Copiar figuras para relatório
    import shutil
    dir_rel = os.path.join(os.path.dirname(__file__), '..', '..', 'relatorio', 'figuras')
    os.makedirs(dir_rel, exist_ok=True)
    for arq in os.listdir(DIR_FIGURAS):
        if arq.endswith('.png'):
            shutil.copy2(os.path.join(DIR_FIGURAS, arq),
                         os.path.join(dir_rel, arq))

    print("\n=== RESUMO EXECUTIVO — PARTE 3 ===")
    print(f"  Pontos no TSP: {n_pontos} (1 origem + 160 cidades)")
    print(f"  AG  — melhor={custo_ag_best:.2f}, média={np.mean(custos_ag):.2f}±{np.std(custos_ag):.2f}")
    print(f"  ACO — melhor={custo_aco_best:.2f}, média={np.mean(custos_aco):.2f}±{np.std(custos_aco):.2f}")
    vencedor = "AG" if custo_ag_best < custo_aco_best else "ACO"
    print(f"  Melhor solução absoluta: {vencedor}")
