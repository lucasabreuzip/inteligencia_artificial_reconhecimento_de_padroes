"""
Parte 1 — Classificação: Avaliação Monte Carlo (R=500 rodadas).

Para cada rodada: split 80/20 estratificado (random_state=r).
Treina e avalia os 6 classificadores: MQO + 5 gaussianos (Friedman com λ ideal).
Gera tabela CSV, boxplot e histograma.

Execução: python src/05_montecarlo.py
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(__file__))
from classificadores_modulo import (
    ClassificadorMQO,
    ClassificadorGaussianoTradicional,
    ClassificadorGaussianoCovIguais,
    ClassificadorGaussianoMatrizAgregada,
    ClassificadorGaussianoFriedman,
    ClassificadorBayesIngenuo,
)

DIR_FIGURAS = os.path.join(os.path.dirname(__file__), '..', 'figuras')
DIR_RESULTADOS = os.path.join(os.path.dirname(__file__), '..', 'resultados')
os.makedirs(DIR_FIGURAS, exist_ok=True)
os.makedirs(DIR_RESULTADOS, exist_ok=True)

R = 500  # número de rodadas Monte Carlo


def carregar_lambda_ideal() -> float:
    caminho = os.path.join(DIR_RESULTADOS, 'lambda_ideal.txt')
    if os.path.exists(caminho):
        with open(caminho) as f:
            lam = float(f.read().strip())
        print(f"λ ideal carregado: {lam}")
        return lam
    else:
        print("AVISO: lambda_ideal.txt não encontrado. Usando λ=0.1 como padrão.")
        print("Execute 04_kfold_lambda.py primeiro para obter o λ ideal.")
        return 0.1


def carregar_dados():
    caminho_npz = os.path.join(DIR_RESULTADOS, 'dados_brutos.npz')
    if not os.path.exists(caminho_npz):
        import subprocess
        subprocess.run([sys.executable,
                        os.path.join(os.path.dirname(__file__), '01_exploracao.py')],
                       check=True)
    data = np.load(caminho_npz, allow_pickle=True)
    return data['X'].T, data['y_int']


def plotar_boxplot(accs_dict: dict, nomes: list) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    dados = [accs_dict[n] for n in nomes]
    bp = ax.boxplot(dados, labels=[n.replace(' ', '\n') for n in nomes],
                    patch_artist=True,
                    medianprops=dict(color='red', linewidth=2))

    cores = ['#1abc9c', '#3498db', '#2ecc71', '#e74c3c', '#9b59b6', '#f39c12']
    for patch, cor in zip(bp['boxes'], cores):
        patch.set_facecolor(cor)
        patch.set_alpha(0.7)

    ax.set_ylabel('Acurácia')
    ax.set_title(f'Distribuição de Acurácias — Monte Carlo ({R} rodadas)')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(DIR_FIGURAS, 'boxplot_modelos.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("  boxplot_modelos.png salvo")


def plotar_histogramas(accs_dict: dict, nomes: list) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    cores = ['#1abc9c', '#3498db', '#2ecc71', '#e74c3c', '#9b59b6', '#f39c12']

    for nome, cor in zip(nomes, cores):
        ax.hist(accs_dict[nome], bins=25, alpha=0.5, color=cor,
                label=nome, edgecolor='white', linewidth=0.5)

    ax.set_xlabel('Acurácia')
    ax.set_ylabel('Frequência')
    ax.set_title(f'Histogramas de Acurácia — Monte Carlo ({R} rodadas)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(DIR_FIGURAS, 'histograma_modelos.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("  histograma_modelos.png salvo")


if __name__ == "__main__":
    print("=" * 60)
    print("PARTE 1 — MONTE CARLO: 500 RODADAS")
    print("=" * 60)

    lambda_ideal = carregar_lambda_ideal()
    X, y = carregar_dados()

    nomes_modelos = [
        'MQO Tradicional',
        'Gaussiano Tradicional',
        'Gaussiano Cov. Iguais',
        'Gaussiano Mat. Agregada',
        f'Friedman (λ={lambda_ideal})',
        'Bayes Ingênuo',
    ]

    def criar_classificadores(lam):
        return [
            ClassificadorMQO(),
            ClassificadorGaussianoTradicional(),
            ClassificadorGaussianoCovIguais(),
            ClassificadorGaussianoMatrizAgregada(),
            ClassificadorGaussianoFriedman(lam=lam),
            ClassificadorBayesIngenuo(),
        ]

    accs_dict = {n: [] for n in nomes_modelos}

    print(f"\nExecutando {R} rodadas (split 80/20 estratificado)...")
    for r in range(R):
        if (r + 1) % 100 == 0:
            print(f"  Rodada {r+1}/{R}...", flush=True)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=r, stratify=y
        )

        for nome, clf in zip(nomes_modelos, criar_classificadores(lambda_ideal)):
            clf.fit(X_train, y_train)
            acc = clf.score(X_test, y_test)
            accs_dict[nome].append(acc)

    print("Concluído!\n")

    # Tabela de resultados
    linhas = []
    for nome in nomes_modelos:
        arr = np.array(accs_dict[nome])
        linhas.append({
            'Modelo': nome,
            'Média': round(arr.mean(), 4),
            'DesvioPadrão': round(arr.std(), 4),
            'MaiorValor': round(arr.max(), 4),
            'MenorValor': round(arr.min(), 4),
        })

    df = pd.DataFrame(linhas)

    # Salvar CSV
    caminho_csv = os.path.join(DIR_RESULTADOS, 'tabela_montecarlo.csv')
    df.to_csv(caminho_csv, index=False, encoding='utf-8-sig')

    # Imprimir no terminal
    print("=== TABELA MONTE CARLO ===\n")
    try:
        print(df.to_markdown(index=False))
    except Exception:
        print(df.to_string(index=False))

    print(f"\nTabela salva em: {caminho_csv}")

    # Gráficos
    print("\nGerando gráficos...")
    plotar_boxplot(accs_dict, nomes_modelos)
    plotar_histogramas(accs_dict, nomes_modelos)

    # Copiar figuras para relatório
    import shutil
    dir_rel = os.path.join(os.path.dirname(__file__), '..', '..', 'relatorio', 'figuras')
    os.makedirs(dir_rel, exist_ok=True)
    for arq in os.listdir(DIR_FIGURAS):
        if arq.endswith('.png'):
            shutil.copy2(os.path.join(DIR_FIGURAS, arq),
                         os.path.join(dir_rel, arq))

    # Resumo executivo
    melhor = df.loc[df['Média'].idxmax()]
    print(f"\n=== RESUMO EXECUTIVO — PARTE 1 ===")
    print(f"  Melhor classificador: {melhor['Modelo']}")
    print(f"  Acurácia média: {melhor['Média']:.4f} ± {melhor['DesvioPadrão']:.4f}")
    print(f"  λ ideal (Friedman): {lambda_ideal}")
    print(f"  Total de avaliações: {R} rodadas × 6 modelos = {R*6}")
